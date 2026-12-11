"""Verify receipts and rebuild Phase 7A tables and figures offline."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from legion_power import ROOT, read, save
from phase7a import DATA, digest
from phase7a_manifest import DISCOVERY, KINDS

# cublasLtMatmulTile_t, public rows x columns in the library's D descriptor.
TILES = dict(enumerate([
    None, (8,8), (8,16), (16,8), (8,32), (16,16), (32,8), (8,64), (16,32), (32,16),
    (64,8), (32,32), (32,64), (64,32), (32,128), (64,64), (128,32), (64,128),
    (128,64), (64,256), (128,128), (256,64), (64,512), (128,256), (256,128),
    (512,64), (64,96), (96,64), (96,128), (128,160), (160,128), (192,128),
    (128,192), (128,96), (32,256), (256,32)
]))


def features(s, cfg, device):
    m, n, k = (s[a] for a in "mnk")
    x, w, y = 2*m*k, 2*n*k, 2*m*n
    l2 = device["l2_bytes"]
    result = dict(flops=2*m*n*k, ideal_bytes=x+w+y, intensity_flop_byte=2*m*n*k/(x+w+y),
                  x_l2=x/l2, w_l2=w/l2, operands_l2=(x+w)/l2, rotated_operands_l2=(x+2*w)/l2)
    tile = TILES.get(cfg["tile"])
    geometry = ["logical_tile_m", "logical_tile_n", "output_tiles", "tile_utilization",
                "wave_efficiency_1cta", "x_tile_reuse", "w_tile_reuse"]
    if tile is None:
        return dict(result, **dict.fromkeys(geometry))
    tn, tm = tile  # D is N x M, the transpose of logical Y.
    gm, gn = math.ceil(m/tm), math.ceil(n/tn)
    partitions = gm * gn * max(1, cfg["split"])
    sms = device["sm_count"]
    return dict(result, logical_tile_m=tm, logical_tile_n=tn, output_tiles=gm*gn,
                tile_utilization=m*n/(gm*tm*gn*tn), wave_efficiency_1cta=partitions/(math.ceil(partitions/sms)*sms),
                x_tile_reuse=n/gn, w_tile_reuse=m/gm)


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    return dict(min=min(values), median=median(values), p90=float(np.percentile(values, 90)), max=max(values))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_case(raw, s, kind, session, design, plan_hash, telemetry):
    key = s["shape_id"] + "-" + kind
    require((raw["shape_id"], raw["split"], raw["dtype"], raw["plan_id"]) ==
            (s["shape_id"], s["split"], kind, plan_hash), key)
    require(session["plan_id"] == plan_hash and session["switched"] and raw["session_id"] == session["session_id"], key)
    require(raw["free_bytes_before"] >= s["estimated_device_bytes"] + 512*1024**2, key)
    expected = dict(current_w=105, requested_w=105)
    require(raw["load_probe"]["full"] == raw["end_limits"] == expected, key)
    d = raw["descriptor"]
    require(d["dtype"] == d["output"] == kind and d["accumulation"] == d["scale"] == "fp32", key)
    m, n, k = (s[a] for a in "mnk")
    for buf, dims in [(d["x"], [m,k]), (d["y"], [m,n]), *((w,[n,k]) for w in d["weights"])]:
        require(buf["shape"] == dims and buf["stride_elements"] == [dims[1],1] and
                buf["pointer_alignment_bytes"] >= 256, key)
    require((d["a_ld"],d["b_ld"],d["cd_ld"],d["op_a"],d["op_b"]) == (k,k,n,"T","N"), key)
    tags = {t for t, r in raw["candidates"].items() if r["status"] == "measured"}
    default = raw["default"]
    if default is not None:
        require(raw["candidates"][default].get("native_default"), key)
    rows = raw["samples"]
    require(len(rows) == len(tags)*design["rounds"], key)
    by_tag = defaultdict(list)
    observations = [*raw["load_probe"]["telemetry"], raw["load_probe"]["end"]]
    for pause in raw["cooling_pauses"]:
        observations.extend(pause["telemetry"])
    for trial in range(design["rounds"]):
        group = [r for r in rows if r["trial"] == trial]
        require({r["tag"] for r in group} == tags and sorted(r["position"] for r in group) == list(range(len(tags))), key)
        for r in group:
            observations.extend([r["before"], r["after"]])
            require(len(r["eager_us"]) == design["eager_calls"] and len(r["graph_us"]) == design["graph_replays"], key)
            require(all(v > 0 and math.isfinite(v) for v in r["eager_us"] + r["graph_us"]), key)
            by_tag[r["tag"]].append(r)
    for o in observations:
        require(o["limit_mw"] == 105000 and o["state"]["ac"] == 1 and o["state"]["saver"] == 0 and
                o["temperature_c"] < 80 and not (o["reasons"] & 0xe0), key)
        telemetry.append((o["temperature_c"], o["power_mw"], o["sm_mhz"], o["mem_mhz"], o["reasons"]))
    for tag in tags:
        r = raw["candidates"][tag]
        require(tag == ".".join(str(r["config"][f]) for f in
                ("id","tile","split","reduction","swizzle","custom","stages","inner","cluster")), key)
        require(0 <= r["relative_l2"] <= raw["tolerance"] and math.isfinite(r["max_abs"]) and
                0 <= r["workspace"] <= design["workspace_bytes"], key)
    return by_tag


def candidate_rows(raw, shape, by_tag, design, contract):
    outcome = []
    d = raw["descriptor"]
    layout = dict(accumulation=d["accumulation"], output_dtype=d["output"], api_order=d["api_order"],
                  op_a=d["op_a"], op_b=d["op_b"], a_ld=d["a_ld"], b_ld=d["b_ld"], cd_ld=d["cd_ld"],
                  x_align=d["x"]["pointer_alignment_bytes"], w0_align=d["weights"][0]["pointer_alignment_bytes"],
                  w1_align=d["weights"][1]["pointer_alignment_bytes"], y_align=d["y"]["pointer_alignment_bytes"])
    for tag, groups in by_tag.items():
        r = raw["candidates"][tag]
        cfg = r["config"]
        g = [median(v["graph_us"])/design["graph_nodes"] for v in groups]
        e = [median(v["eager_us"]) for v in groups]
        latency = median(g)
        time_s = sum((v["after"]["time_ns"] - v["before"]["time_ns"])/1e9 for v in groups)
        outcome.append(dict(shape_id=shape["shape_id"], dtype=raw["dtype"], split=shape["split"],
                            category=shape["category"], m=shape["m"], n=shape["n"], k=shape["k"],
                            tag=tag, **{k:v for k,v in cfg.items() if k != "split"}, split_k=cfg["split"],
                            workspace=r["workspace"], api_waves=r["api_waves"],
                            strict=cfg["split"] <= 1 or cfg["reduction"] == 2, cohort=r["cohort"],
                            default=tag == raw["default"], sources="|".join(r["sources"]),
                            max_abs=r["max_abs"], relative_l2=r["relative_l2"], graph_us=latency,
                            select_us=median(g[:3]), retime_us=median(g[3:]), eager_us=median(e),
                            round_mad_pct=100*median(abs(v-latency) for v in g)/latency,
                            round_min_us=min(g), round_max_us=max(g), sampled_block_s=time_s,
                            **layout, **features(shape, cfg, contract)))
    return sorted(outcome, key=lambda r:r["tag"])


def coverage(raw, candidates):
    records = raw["candidates"]
    row = dict(shape_id=raw["shape_id"], dtype=raw["dtype"], split=raw["split"],
               proposals=len(records), measured=len(candidates),
               limited=sum(r["cohort"] == "limited" for r in candidates),
               strict=sum(r["strict"] for r in candidates), native_default=raw["default"],
               default_measured=any(r["default"] for r in candidates),
               default_strict=any(r["default"] and r["strict"] for r in candidates), **raw["costs_s"])
    for source in ("peer", "phase6"):
        proposed = [r for r in records.values() if any(t.startswith(source + ":") for t in r["sources"])]
        row[source+"_proposed"] = len(proposed)
        row[source+"_api_valid"] = sum(r["status"] in ("checked", "measured", "rejected") for r in proposed)
        row[source+"_measured"] = sum(r["status"] == "measured" for r in proposed)
    return row


def budget(shape, rows):
    valid = [r for r in rows if r["strict"]]
    limited = [r for r in valid if r["cohort"] == "limited"]
    l_oracle = min(limited, key=lambda r:r["graph_us"])
    b_oracle = min(valid, key=lambda r:r["graph_us"])
    lp = min(limited, key=lambda r:r["select_us"])
    bp = min(valid, key=lambda r:r["select_us"])
    return dict(shape_id=shape["shape_id"], dtype=lp["dtype"], category=shape["category"],
                limited_n=len(limited), broad_n=len(valid), limited_oracle_us=l_oracle["graph_us"],
                broad_oracle_us=b_oracle["graph_us"], observed_gap_pct=100*(l_oracle["graph_us"]/b_oracle["graph_us"]-1),
                limited_pick=lp["tag"], broad_pick=bp["tag"], limited_retime_us=lp["retime_us"],
                broad_retime_us=bp["retime_us"], retimed_gap_pct=100*(lp["retime_us"]/bp["retime_us"]-1),
                limited_block_s=sum(r["sampled_block_s"] for r in rows if r["cohort"] == "limited"),
                broad_block_s=sum(r["sampled_block_s"] for r in rows))


def transfer(train_groups):
    result = []
    for (sid, kind), rows in train_groups.items():
        other = KINDS[1-KINDS.index(kind)]
        source = train_groups[sid, other]
        pick = min((r for r in source if r["strict"] and r["cohort"] == "limited"), key=lambda r:r["select_us"])
        target = [r for r in rows if r["strict"] and r["cohort"] == "limited"]
        match = next((r for r in target if r["tag"] == pick["tag"]), None)
        target_pick = min(target, key=lambda r:r["select_us"])
        result.append(dict(shape_id=sid, source_dtype=other, target_dtype=kind, source_pick=pick["tag"],
                           shared_measured=bool(match), target_pick=target_pick["tag"],
                           source_pick_on_target_us=match["retime_us"] if match else None,
                           target_pick_us=target_pick["retime_us"],
                           transfer_gap_pct=100*(match["retime_us"]/target_pick["retime_us"]-1) if match else None))
    return result


def plots(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"fp16":"#176b78", "bf16":"#b34326"}
    figs, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, kind in zip(axes, KINDS):
        for field, label, color in (("default", "Vendor top-1", "#767879"), ("winner", "Best strict candidate", colors[kind])):
            sample = [r for r in rows if r["dtype"] == kind and r[field]]
            ax.scatter([r["flops"] for r in sample], [r["graph_us"] for r in sample], label=label,
                       alpha=.8, s=28, facecolors="none" if field=="default" else color, edgecolors=color)
        ax.set(xscale="log", yscale="log", xlabel="Logical GEMM FLOPs", title=kind.upper())
        ax.grid(which="major", alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Graph time per GEMM (µs)")
    figs.suptitle("Training shapes at 105 W · limited candidate set")
    figs.savefig(output/"latency.png", dpi=170)
    plt.close(figs)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
    for axs, field, xlabel in zip(axes, ("id","tile"), ("cuBLASLt algorithm ID","cuBLASLt tile ID (0 = unspecified)")):
        for ax, kind in zip(axs, KINDS):
            sample = [r for r in rows if r["dtype"] == kind and r["strict"]]
            observed = Counter(r[field] for r in sample)
            winners = Counter(r[field] for r in sample if r["winner"])
            keys = sorted(observed)
            x = np.arange(len(keys))
            ax.bar(x-.2, [100*observed[k]/len(sample) for k in keys], width=.4, color="#b3bdbf", label="Measured")
            ax.bar(x+.2, [100*winners[k]/sum(winners.values()) for k in keys], width=.4,
                   color=colors[kind], label="Fastest")
            ax.set(xticks=x, xticklabels=keys, xlabel=xlabel, title=kind.upper())
            ax.tick_params(axis="x", labelsize=8)
            ax.legend(frameon=False)
        axs[0].set_ylabel("Share within group (%)")
    fig.suptitle("Configuration distribution · strict FP32 reductions · limited training set")
    fig.savefig(output/"configurations.png", dpi=170)
    plt.close(fig)


def analyze(root, output):
    shapes = read(root/"manifest.json")
    progress, design, contract = (read(root/(f+".json")) for f in ("progress","design","contract"))
    plan_hash = digest(root/"design.json")
    require(progress["status"] == "complete" and digest(root/"manifest.json") == design["manifest_sha256"], "Incomplete pilot")
    require(len(shapes) == len({tuple(s[a] for a in "mnk") for s in shapes}) == len({s["shape_id"] for s in shapes}) == 60,
            "Shape manifest duplicates")
    require(Counter(s["category"] for s in shapes) == {"real":24,"systematic":18,"random":18} and
            Counter(s["split"] for s in shapes) == {"train":36,"validation":12,"test":12}, "Design counts changed")
    require(all(tuple(s[a] for a in "mnk") not in DISCOVERY for s in shapes if s["split"] == "test"), "Phase 6 contamination")
    require(all(s["split"]=="train" for s in shapes if s["broad"]) and sum(s["broad"] for s in shapes)==6, "Broad subset")
    require(len(progress["receipts"]) == 120, "Incomplete paired precisions")
    sessions = {p.stem:read(p) for p in (root/"sessions").glob("*.json")}
    require(any(s.get("original") == s.get("restored") and "restored" in s for s in sessions.values()), "Restoration missing")
    for session in sessions.values():
        if "switched" in session:
            require(all(x["current_w"] == x["requested_w"] == 105 for x in session["switched"][-3:]), "Power switch")
    table, workloads, budgets, telemetry, train_groups, plot_rows = [], [], [], [], {}, []
    statuses = Counter()
    rounds = 0
    for s in shapes:
        for kind in KINDS:
            key = s["shape_id"]+"-"+kind
            path = root/"cases"/(key+".json")
            require(digest(path) == progress["receipts"][key], key)
            raw = read(path)
            grouped = audit_case(raw, s, kind, sessions[raw["session_id"]], design, plan_hash, telemetry)
            rows = candidate_rows(raw, s, grouped, design, contract)
            table.extend(rows)
            workloads.append(coverage(raw, rows))
            statuses.update(r["status"] for r in raw["candidates"].values())
            rounds += len(raw["samples"])
            if s["split"] != "train":
                continue
            train_groups[s["shape_id"], kind] = rows
            limited = [r for r in rows if r["cohort"] == "limited"]
            best = min((r for r in limited if r["strict"]), key=lambda r:r["graph_us"])
            plot_rows.extend(dict(r, winner=r["tag"]==best["tag"]) for r in limited)
            if s["broad"]:
                budgets.append(budget(s, rows))
    output.mkdir(parents=True, exist_ok=True)
    transfers = transfer(train_groups)
    manifest_table = []
    for s in shapes:
        row = {key:s.get(key) for key in ("shape_id","m","n","k","category","stratum","split",
                                          "broad","center","delta","estimated_device_bytes")}
        row.update({key:s.get("provenance", {}).get(key) for key in
                    ("model","layer","batch","tokens","hidden","intermediate","config")})
        manifest_table.append(row)
    for name, rows in (("manifest", manifest_table), ("candidates", table), ("coverage", workloads),
                       ("budget", budgets), ("transfer", transfers)):
        write_table(output/(name+".csv"), rows)
    plots(output, plot_rows)
    summary = dict(workloads=len(workloads), measured=len(table), candidate_statuses=statuses, timed_blocks=rounds,
                   individual_eager=rounds*design["eager_calls"], graph_intervals=rounds*design["graph_replays"],
                   measured_graph_gemms=rounds*design["graph_replays"]*design["graph_nodes"],
                   sessions=len(sessions), wall_workload_s=sum(w["workload"] for w in workloads),
                   default_measured=sum(w["default_measured"] for w in workloads),
                   default_strict=sum(w["default_strict"] for w in workloads),
                   usable_tile_features=sum(r["output_tiles"] is not None for r in table),
                   variability_mad_pct=stats([r["round_mad_pct"] for r in table]),
                   train_budget_gap_pct=stats([r["observed_gap_pct"] for r in budgets]),
                   train_retimed_gap_pct=stats([r["retimed_gap_pct"] for r in budgets]),
                   telemetry_n=len(telemetry), temperature_c=stats([v[0] for v in telemetry]),
                   power_mw=stats([v[1] for v in telemetry]), sm_mhz=stats([v[2] for v in telemetry]),
                   mem_mhz=stats([v[3] for v in telemetry]), sw_power_cap=sum(bool(v[4]&4) for v in telemetry))
    save(output/"summary.json", summary)
    print(f"Verified {len(workloads)} workloads, {len(table)} configurations and {rounds} randomized timing blocks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT/"phase7a-results")
    args = parser.parse_args()
    analyze(args.raw, args.output)
