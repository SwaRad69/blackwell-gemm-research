"""Validate the complete LLT pilot, then score the prespecified holdout visits."""
import argparse
import hashlib
import itertools
import math
import os
import statistics as st
import tempfile
from collections import defaultdict
from pathlib import Path

from legion_power import read, save
from llt_pilot import DATA
from power_analysis import analyze, interval, paired, plots, write_csv


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tag(blob):
    return hashlib.sha256(bytes.fromhex(blob)).hexdigest()[:16]


def lock_selections(root):
    """Use only the two selection blocks. Pin input receipts and tie order."""
    plan = read(root / "design.json")
    powers = read(root / "operating-contract.json")["presets"]["reported_w"]
    result = {"receipts":{}, "picks":{}}
    for name in plan["work"]:
        costs = defaultdict(list)
        common = None
        for block in (1,2):
            for action in powers:
                path = root / f"block-{block}" / action / (name + ".json")
                c = read(path)
                result["receipts"][path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                times = defaultdict(list)
                for s in c["samples"]:
                    times[s["tag"]].append(s["us"])
                require(all(len(v) == plan["rounds"] for v in times.values()), "Incomplete selection rounds")
                common = set(times) if common is None else common & times.keys()
                costs[action].append({k:st.median(v) for k,v in times.items()})
        tags = [t for t in c["locked"] if t in common] + sorted(common - set(c["locked"]))
        for contract in ("validated","full_reduction"):
            eligible = []
            for t in tags:
                cfg = c["candidates"][t]["config"]
                if contract == "validated" or cfg["split"] <= 1 or cfg["reduction"] == 2:
                    eligible.append(t)
            means = {a:{t:st.mean(x[t] for x in v) for t in eligible} for a,v in costs.items()}
            fixed = min(eligible, key=lambda t:st.mean(v[t] for v in means.values()))
            specific = {a:min(eligible, key=values.get) for a,values in means.items()}
            result["picks"].setdefault(name,{})[contract] = dict(fixed=fixed, specific=specific)
    path = root / "selection.json"
    if path.exists():
        require(read(path) == result, "Selection receipts or locked picks changed")
    else:
        save(path, result)
    return result["picks"]


def load_pilot(root):
    plan = read(root / "design.json")
    contract = read(root / "operating-contract.json")
    powers = contract["presets"]["reported_w"]
    work = plan["work"]
    configs = {n:read(root / "configs" / (n + ".json")) for n in work}
    require(len(plan["order"]) == 5 and len(powers) == 5, "Incomplete block design")
    data = defaultdict(lambda:defaultdict(list))
    queries, audits = [], []
    probe_samples = defaultdict(list)
    for block, order in enumerate(plan["order"], 1):
        require(sorted(order) == sorted(powers), "Incomplete power block")
        for action in order:
            w = powers[action]
            directory = root / f"block-{block}" / action
            visit = read(directory / "complete.json")
            require(visit["block"] == block and visit["action"] == action and
                    visit["software"] == contract["software"] and visit["scheme"] == contract["scheme"]
                    and visit["original"] == visit["restored"] == contract["original"],
                    f"{directory} visit contract")
            expected = dict(current_w=w, requested_w=w)
            require(all({k:s[k] for k in expected} == expected for s in visit["switched"][-3:])
                    and len(visit["switched"]) >= 3, f"{directory} stabilization")
            for name, (_, _, _, kind) in work.items():
                loc = f"{directory}/{name}"
                case = read(directory / (name + ".json"))
                frozen = configs[name]
                require(case["action"] == action and case["block"] == block and case["case"] == name
                        and case["contract"] == contract["digest"] and case["input_sha256"] == frozen["input_sha256"]
                        and case["locked"] == list(map(tag, frozen["blobs"]))
                        and frozen["software"] == visit["software"], loc + " input/config contract")
                require(case["end_limits"] == case["load_probe"]["full"] == expected, loc + " full power query")
                probe_samples[w].extend(case["load_probe"]["telemetry"])
                by_trial = defaultdict(list)
                times = defaultdict(dict)
                sensors = case["load_probe"]["telemetry"] + [case["load_probe"]["end"]]
                calls = 0
                eligible = set()
                for key, info in case["candidates"].items():
                    require(key == tag(info["blob"]), loc + " kernel blob mismatch")
                    if "rejected" not in info:
                        require(0 <= info["relative_l2"] <= frozen["tolerance"] and
                                0 <= info["workspace"] <= 8 * 1024**2 and math.isfinite(info["max_abs"]),
                                loc + " output/workspace validation")
                        eligible.add(key)
                for sample in case["samples"]:
                    trial, key, values = sample["trial"], sample["tag"], sample["calls_us"]
                    require(len(values) == plan["calls"] and all(math.isfinite(x) and x > 0 for x in values)
                            and sample["us"] == st.median(values) and key not in times[trial], loc + " sample")
                    times[trial][key] = sample["us"]
                    by_trial[trial].append(sample["position"])
                    calls += len(values)
                    sensors.extend((sample["before"],sample["after"]))
                require(set(times) == set(range(plan["rounds"])) and all(set(t) == eligible for t in times.values())
                        and all(sorted(v) == list(range(len(eligible))) for v in by_trial.values()),
                        loc + " randomized rounds")
                require(all(s["limit_mw"] == w*1000 and s["state"]["ac"] == 1 and s["state"]["saver"] == 0
                            and s["temperature_c"] < 80 and not (s["reasons"] & 0xe0) for s in sensors),
                        loc + " telemetry guard")
                require(set(case["queries"].values()) <= eligible, loc + " missing comparator")
                q = case["queries"]
                queries.append(dict(block=block, action=action, limit_w=w, case=name, **q))
                audits.append(dict(block=block, action=action, limit_w=w, case=name, launches=calls,
                                   samples=len(sensors), temp_min_c=min(s["temperature_c"] for s in sensors),
                                   temp_max_c=max(s["temperature_c"] for s in sensors),
                                   sm_min_mhz=min(s["sm_mhz"] for s in sensors), sm_max_mhz=max(s["sm_mhz"] for s in sensors),
                                   mem_min_mhz=min(s["mem_mhz"] for s in sensors), mem_max_mhz=max(s["mem_mhz"] for s in sensors),
                                   draw_mean_w=st.mean(s["power_mw"] for s in sensors)/1000,
                                   draw_max_w=max(s["power_mw"] for s in sensors)/1000,
                                   cap_samples=sum(bool(s["reasons"] & 4) for s in sensors)))
                values = {t:[times[i][t] for i in range(plan["rounds"])] for t in eligible}
                # Adapt to the existing Phase 6 reducer. The cached comparator
                # here is the live post-transition, cache-enabled query.
                case.update(compute_enum=68, precision=dict(output=kind), fresh=q["fresh"], cached_baseline=q["cached"])
                data[name][w,action].append(dict(rep=block, times=values, median={k:st.median(v) for k,v in values.items()},
                                                 case=case))
    for name, groups in data.items():
        pools = {frozenset(r["times"]) for visits in groups.values() for r in visits}
        require(len(pools) == 1, f"{name} needs measurements for a shared validated candidate set")
    environment = []
    for w, snapshots in sorted(probe_samples.items()):
        environment.append(dict(limit_w=w, probe_samples=len(snapshots),
                                median_draw_w=st.median(s["power_mw"] for s in snapshots)/1000,
                                max_draw_w=max(s["power_mw"] for s in snapshots)/1000,
                                median_sm_mhz=st.median(s["sm_mhz"] for s in snapshots),
                                median_mem_mhz=st.median(s["mem_mhz"] for s in snapshots),
                                max_temp_c=max(s["temperature_c"] for s in snapshots),
                                power_cap_pct=100*st.mean(bool(s["reasons"] & 4) for s in snapshots)))
    return data, queries, audits, environment


def compare(data, rankings, policies):
    labels = {(r["case"],r["kernel"]): r["tag"] for r in rankings}
    lookup = {(r["case"],r["limit_w"],r["tag"]):r for r in rankings}
    deltas = []
    for name, groups in data.items():
        for (w, action), visits in groups.items():
            rows = sorted((r for r in rankings if (r["case"],r["limit_w"]) == (name,w)), key=lambda r:r["kernel"])
            for a,b in itertools.combinations(rows, 2):
                v = [paired(run,b["tag"],a["tag"]) for run in visits[2:]]
                mean,lo,hi = interval(v)
                deltas.append(dict(case=name,action=action,limit_w=w,a=a["kernel"],b=b["kernel"],
                                   block3_us=v[0],block4_us=v[1],block5_us=v[2],b_minus_a_us=mean,
                                   ci_low_us=lo,ci_high_us=hi,threshold_us=max(1.,.02*min(a["holdout_us"],b["holdout_us"]))))
    for row in policies:
        name,w = row["case"],row["limit_w"]
        visits = data[name][w,row["profile"]][2:]
        cached = [r["case"]["queries"]["cached"] for r in visits]
        best = min(r["holdout_us"] for r in rankings if (r["case"],r["limit_w"]) == (name,w))
        tag_specific = labels[name,row["specific"]]
        row["cached"] = "|".join(lookup[name,w,t]["kernel"] for t in cached)
        # All four regrets below share the fastest measured, tolerance-valid denominator.
        for policy, tags in (("cached",cached),("fresh",[r["case"]["fresh"] for r in visits]),
                             ("specific",[tag_specific]*3),("fixed",[labels[name,row["fixed"]]]*3)):
            value = st.mean(r["median"][t] for r,t in zip(visits,tags))
            row[policy + "_all_valid_regret_pct"] = 100*(value/best-1)
    return deltas


def summarize_workloads(data, rankings, policies):
    rows = []
    for name, groups in data.items():
        cond = sorted(groups)
        ranks = [r for r in rankings if r["case"] == name]
        valid = [r for r in policies if r["case"] == name and r["contract"] == "validated"]
        best = {r["limit_w"]:r for r in ranks if r["rank"] == 1}
        fixed = valid[0]["fixed"]
        fixed_tag = next(r["tag"] for r in ranks if r["kernel"] == fixed)
        gains = [st.mean(paired(groups[key][i], groups[key][i]["case"]["fresh"], fixed_tag) for key in cond)
                 for i in (2,3,4)]
        delta,lo,hi = interval(gains)
        rows.append(dict(case=name, fixed=fixed, kernels=len(ranks)//len(cond),
                         power_specific_picks=" ".join(v["specific"] for v in sorted(valid,key=lambda r:r["limit_w"])),
                         heldout_fastest=" ".join(best[w]["kernel"] for w,_ in cond),
                         fastest_low_us=best[cond[0][0]]["holdout_us"], fastest_high_us=best[cond[-1][0]]["holdout_us"],
                         fixed_mean_regret_pct=st.mean(v["fixed_all_valid_regret_pct"] for v in valid),
                         specific_mean_regret_pct=st.mean(v["specific_all_valid_regret_pct"] for v in valid),
                         fresh_mean_regret_pct=st.mean(v["fresh_all_valid_regret_pct"] for v in valid),
                         cached_mean_regret_pct=st.mean(v["cached_all_valid_regret_pct"] for v in valid),
                         fresh_minus_fixed_us=delta, ci_low_us=lo, ci_high_us=hi))
    return rows


def run(root, out):
    data, queries, audits, environment = load_pilot(root)
    locked = lock_selections(root)
    evidence = {path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(root.rglob("*.json"))}
    checksum_file = out / "raw-sha256.json"
    if checksum_file.exists():
        require(evidence == read(checksum_file), "Raw evidence differs from the saved analysis hashes")
    ranks, policies, interactions, totals, oracles, pairs = analyze(data)
    labels = {(r["case"],r["kernel"]):r["tag"] for r in ranks}
    for row in policies:
        name, action = row["case"], row["profile"]
        picks = locked[name][row["contract"]]
        require(picks["fixed"] == labels[name,row["fixed"]] and
                picks["specific"][action] == labels[name,row["specific"]], "Holdout mapping differed from locked picks")
    deltas = compare(data, ranks, policies)
    workloads = summarize_workloads(data, ranks, policies)
    by_pair = {(r["case"],r["limit_w"],r["a"],r["b"]):r for r in deltas}
    for row in pairs:
        def side(w):
            return by_pair[row["case"],w,row["a"],row["b"]]
        left,right = side(row["low_w"]),side(row["high_w"])
        row["practical_both_pointwise"] = ((left["ci_low_us"] > left["threshold_us"] and right["ci_high_us"] < -right["threshold_us"])
                                           or (right["ci_low_us"] > right["threshold_us"] and left["ci_high_us"] < -left["threshold_us"]))
        row["familywise_interaction"] = row["simult_low_us"] > 0 or row["simult_high_us"] < 0
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("rankings",ranks),("policies",policies),("workloads",workloads),("power_interactions",pairs),
                       ("paired_latency",deltas),("selected_interactions",interactions),("equal_power_savings",totals),
                       ("hindsight",oracles),("heuristics",queries),("telemetry",audits),("load_telemetry",environment)):
        write_csv(out / (name + ".csv"), rows)
    titles = {"decode32":"Decode projection (M=32) · FP16", "decode32_bf16":"Decode projection (M=32) · BF16",
              "mid128_fp16":"Intermediate projection (M=128) · FP16", "mid128_bf16":"Intermediate projection (M=128) · BF16",
              "square_fp16":"Square GEMM (1536³) · FP16", "square_bf16":"Square GEMM (1536³) · BF16"}
    with tempfile.TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        plots([dict(r,case=titles[r["case"]]) for r in ranks], out)
    summary = dict(visits=len(audits)//len(data), workload_visits=len(audits), launches=sum(r["launches"] for r in audits),
                   temp_range_c=[min(r["temp_min_c"] for r in audits),max(r["temp_max_c"] for r in audits)],
                   sensors=sum(r["samples"] for r in audits),power_cap_samples=sum(r["cap_samples"] for r in audits),
                   cache_changed=sum(r["cached"] != r["initial"] for r in queries),
                   fresh_differs_from_cached=sum(r["fresh"] != r["cached"] for r in queries),
                   pair_power_comparisons=len(pairs), repeated_flips=sum(r["repeated_flip"] for r in pairs),
                   practical_pointwise_flips=sum(r["practical_both_pointwise"] for r in pairs),
                   practical_familywise_flips=sum(r["repeated_flip"] and r["practical_both_pointwise"] and
                                                  r["familywise_interaction"] for r in pairs))
    save(out / "summary.json", summary)
    if not checksum_file.exists():
        save(checksum_file, evidence)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=DATA.parent.parent / "llt-results")
    p.add_argument("--lock", action="store_true", help="Freeze selections using only the first two blocks")
    args = p.parse_args()
    if args.lock:
        lock_selections(args.raw)
    else:
        run(args.raw, args.output)
