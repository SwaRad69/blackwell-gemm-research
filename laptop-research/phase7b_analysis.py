"""Verify Phase 7B offline. Keep final-reference performance out of development exports."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from legion_power import ROOT, STATE, read, save
from phase7a import DATA, digest
from phase7a_analysis import audit_case, budget, candidate_rows, coverage, require, stats, write_table
from phase7a_manifest import DISCOVERY, KINDS
from phase7b import RAW, STOP, cohort_path
from phase7b_manifest import cohorts, dimensions


OUTPUT = ROOT / "phase7b-results"


def verify_manifest():
    manifest = read(RAW / "phase7b-manifest.json")
    archived = read(DATA / "manifest.json")
    require(manifest[:len(archived)] == archived, "An archived entry changed")
    require(len(manifest) == len({dimensions(s) for s in manifest}) == 200, "Shape count or duplicate")
    require(len({s["shape_id"] for s in manifest}) == 200, "Duplicate shape identifier")
    require(Counter(s["split"] for s in manifest) == {"train":120, "validation":40, "test":40},
            "Split distribution")
    require(Counter(s["category"] for s in manifest) == {"real":69, "systematic":63, "random":68},
            "Sampling distribution")
    require(not any(dimensions(s) in DISCOVERY for s in manifest if s["split"] == "test"),
            "A Phase 6 discovery shape entered final test")
    return manifest


def checked_receipts(root, rows, *, sealed=False, allow_partial=False):
    design, contract, progress = (read(root / f"{name}.json") for name in ("design", "contract", "progress"))
    plan_hash = digest(root / "design.json")
    require(digest(root / "manifest.json") == design["manifest_sha256"], f"{root.name} manifest integrity")
    require(contract == read(DATA / "contract.json"), f"{root.name} operating contract")
    interrupted = progress["status"] == "interrupted"
    require(progress["status"] == "complete" or (interrupted and allow_partial and not sealed),
            f"{root.name} collection incomplete")
    expected = {f"{s['shape_id']}-{kind}" for s in rows for kind in KINDS}
    indexed = set(progress["receipts"])
    require(indexed <= expected if interrupted else indexed == expected, f"{root.name} receipt index coverage")
    require({p.stem for p in (root / "cases").glob("*.json")} == indexed, f"{root.name} raw coverage")
    sessions = {path.stem: read(path) for path in (root / "sessions").glob("*.json")}
    used_sessions = set()
    shape_records, workloads, budget_rows, observations = {}, [], [], []
    statuses, bind_rejections = Counter(), Counter()
    sealed_sizes = []
    for shape in rows:
        for kind in KINDS:
            key = f"{shape['shape_id']}-{kind}"
            if key not in indexed:
                continue
            path = root / "cases" / f"{key}.json"
            require(digest(path) == progress["receipts"][key], f"{key} hash")
            raw = read(path)
            session = sessions[raw["session_id"]]
            require(session.get("restored") == session.get("original") and "restored" in session
                    and session.get("end_ns", 0) >= session["start_ns"], f"{key} restoration")
            require(len(session["switched"]) >= 3 and all(
                row["current_w"] == row["requested_w"] == 105 for row in session["switched"][-3:]),
                f"{key} switch not verified")
            grouped = audit_case(raw, shape, kind, session, design, plan_hash, observations)
            require(raw["default"] in grouped, f"{key} native default timing missing")
            require(any(raw["candidates"][tag]["config"]["split"] <= 1
                        or raw["candidates"][tag]["config"]["reduction"] == 2 for tag in grouped),
                    f"{key} has no strict candidate")
            if "requested_candidate_budget" in raw:
                target = design["broad_budget"] if shape["broad"] else design["limited_budget"]
                planned = [r for r in raw["candidates"].values() if "attempt_position" in r]
                require(raw["requested_candidate_budget"] == target
                        and len(grouped) <= target
                        and [r["attempt_position"] for r in sorted(planned, key=lambda r:r["attempt_position"])]
                            == list(range(len(planned))), f"{key} validation order")
                require(len(grouped) == target or len(planned) == raw["ordered_proposals"],
                        f"{key} incomplete eligible search")
                ranked = sorted((r for r in planned if r["status"] == "measured"),
                                key=lambda r:r["attempt_position"])
                for i, candidate in enumerate(ranked):
                    require(candidate["cohort"] == ("limited" if i < design["limited_budget"] else "broad_extra"),
                            f"{key} candidate budget prefix")
            used_sessions.add(raw["session_id"])
            if sealed:
                sealed_sizes.append(len(grouped))
                continue
            measured = candidate_rows(raw, shape, grouped, design, contract)
            identity = {key:raw[key] for key in ("session_id", "split", "seed", "input_sha256")}
            identity["timing_seed"] = raw.get("timing_seed", raw["seed"])
            shape_records[shape["shape_id"], kind] = (identity, measured)
            item = coverage(raw, measured)
            item["default_public_byte_exact"] = raw["candidates"][raw["default"]]["byte_exact_default"]
            workloads.append(item)
            statuses.update(r["status"] for r in raw["candidates"].values())
            bind_rejections.update(r["rejected"] for r in raw["candidates"].values() if r["status"] == "rejected")
            if shape["broad"] and shape["split"] == "train":
                budget_rows.append(budget(shape, measured))
    receipt = dict(workloads=len(indexed), sessions=len(used_sessions), integrity_verified=True,
                   correct_output_and_operating_contract_verified=True, restoration_verified=True)
    if sealed:
        receipt.update(configured_candidate_cap=design["broad_budget"],
                       candidate_counts=stats(sealed_sizes), candidate_receipts=sum(sealed_sizes),
                       workloads_above_limited=sum(n > design["limited_budget"] for n in sealed_sizes),
                       workloads_at_cap=sum(n == design["broad_budget"] for n in sealed_sizes))
        return receipt, {}, [], []
    measured = [candidate for _, candidates in shape_records.values() for candidate in candidates]
    split_shapes = Counter(shape["split"] for shape in rows
                           if all((shape["shape_id"], kind) in shape_records for kind in KINDS))
    blocks = design["rounds"] * len(measured)
    pool_seconds = [row["pool"] for row in workloads]
    receipt.update(
        planned_workloads=len(expected), collection_status=progress["status"], complete_shapes_by_split=split_shapes,
        unpaired_workloads=len(indexed) - len(KINDS) * sum(split_shapes.values()),
        candidate_statuses=statuses, bind_rejections_by_reason=bind_rejections,
        numerical_rejections=bind_rejections["relative L2"] + bind_rejections["nonfinite"],
        candidate_pool_s_p50=median(pool_seconds), candidate_pool_s_p95=float(np.percentile(pool_seconds, 95)),
        measured=len(measured), timed_blocks=blocks,
        eager_observations=blocks*design["eager_calls"], graph_replays=blocks*design["graph_replays"],
        strict_candidates=sum(row["strict"] for row in measured),
        default_strict=sum(row["default_strict"] for row in workloads),
        default_public_byte_exact=sum(row["default_public_byte_exact"] for row in workloads),
        workloads_with_20=sum(row["limited"] == 20 for row in workloads),
        limited_candidate_count=stats([row["limited"] for row in workloads]),
        measured_candidate_count=stats([row["measured"] for row in workloads]),
        usable_tile_geometry=sum(row["output_tiles"] is not None for row in measured),
        variability_mad_pct=stats([row["round_mad_pct"] for row in measured]),
        telemetry_observations=len(observations), temperature_c=stats([row[0] for row in observations]),
        session_original_states={sid:sessions[sid]["original"] for sid in sorted(used_sessions)},
        session_wall_s={sid:(sessions[sid]["end_ns"]-sessions[sid]["start_ns"])/1e9
                        for sid in sorted(used_sessions)},
        wall_workload_s=sum(row["workload"] for row in workloads),
    )
    if budget_rows:
        receipt["budget"] = dict(
            audited_workloads=len(budget_rows),
            stricter_pool_count=stats([row["broad_n"] for row in budget_rows]),
            different_picks=sum(row["limited_pick"] != row["broad_pick"] for row in budget_rows),
            observed_gap_pct=stats([row["observed_gap_pct"] for row in budget_rows]),
            retimed_gap_pct=stats([row["retimed_gap_pct"] for row in budget_rows]),
            retimed_gap_above_5pct=sum(row["retimed_gap_pct"] > 5 for row in budget_rows),
            block_time_ratio=(sum(row["broad_block_s"] for row in budget_rows)
                              / sum(row["limited_block_s"] for row in budget_rows)),
        )
    return receipt, shape_records, workloads, budget_rows


def verify_repeats(primary, repeat):
    rows = []
    for (shape_id, kind), (second, second_candidates) in repeat.items():
        first, first_candidates = primary[shape_id, kind]
        require(first["session_id"] != second["session_id"], f"{shape_id} repeat shares original session")
        require(first["seed"] == second["seed"] and first["timing_seed"] != second["timing_seed"]
                and first["input_sha256"] == second["input_sha256"], f"{shape_id} repeat controls")
        a = {r["tag"]:r for r in first_candidates if r["cohort"] == "limited"}
        b = {r["tag"]:r for r in second_candidates if r["cohort"] == "limited"}
        matched = a.keys() & b.keys()
        require(matched, f"{shape_id} repeat has no matching candidates")
        strict_a = [r for r in a.values() if r["strict"]]
        strict_b = [r for r in b.values() if r["strict"]]
        pick_a = min(strict_a, key=lambda r:r["select_us"])["tag"]
        pick_b = min(strict_b, key=lambda r:r["select_us"])["tag"]
        ratios = [b[t]["graph_us"] / a[t]["graph_us"] for t in sorted(matched)]
        selected_abs_pct = (100 * abs(b[pick_a]["retime_us"] / a[pick_a]["retime_us"] - 1)
                            if pick_a in b else None)
        transfer_pct = (100 * (b[pick_a]["retime_us"] / b[pick_b]["retime_us"] - 1)
                        if pick_a in b else None)
        rows.append(dict(
            shape_id=shape_id, dtype=kind, split=first["split"], original_session=first["session_id"],
            repeat_session=second["session_id"], primary_candidate_count=len(a), repeat_candidate_count=len(b),
            matched=len(matched), matched_jaccard=len(matched)/len(a.keys() | b.keys()),
            primary_pick=pick_a, repeat_pick=pick_b, same_pick=pick_a == pick_b,
            median_signed_latency_change_pct=100*median(ratio - 1 for ratio in ratios),
            median_abs_latency_change_pct=100*median(abs(ratio - 1) for ratio in ratios),
            primary_pick_abs_change_pct=selected_abs_pct, primary_pick_repeat_penalty_pct=transfer_pct,
        ))
    return rows


def analyze(cohort, output, allow_partial=False):
    manifest = verify_manifest()
    rows = cohorts()
    if allow_partial:
        require(cohort == "development" and output.resolve() != OUTPUT.resolve(),
                "Partial verification needs the development cohort and a separate output")
        stop = read(STOP)
        require(stop["cohort"] == cohort and not stop["recovery_pending"], "Missing verified development safety stop")
    if cohort in ("development", "repeat", "all"):
        output.mkdir(parents=True, exist_ok=True)
        require(read(cohort_path("development") / "manifest.json") == rows["development"],
                "Development cohort mismatch")
        receipt, primary, coverage_rows, budget_rows = checked_receipts(
            cohort_path("development"), rows["development"], allow_partial=allow_partial)
        if allow_partial:
            require(receipt["collection_status"] == "interrupted" and stop["session_id"] in receipt["session_original_states"],
                    "Safety stop receipt does not match the verified session")
            receipt["safety_stop"] = stop
        save(output / "development-verification.json", receipt)
        write_table(output / "coverage.csv", coverage_rows)
        write_table(output / "budget.csv", budget_rows)
        write_table(output / "manifest.csv", [
            dict(shape_id=s["shape_id"], m=s["m"], n=s["n"], k=s["k"], phase="7a" if i < 60 else "7b",
                 category=s["category"], stratum=s["stratum"], split=s["split"], broad=s["broad"])
            for i, s in enumerate(manifest)])
        print(f"Verified {receipt['workloads']} new development workloads.")
    if cohort in ("repeat", "all"):
        require(read(cohort_path("repeat") / "manifest.json") == rows["repeat"], "Repeat cohort mismatch")
        receipt, repeat, _, _ = checked_receipts(cohort_path("repeat"), rows["repeat"])
        comparisons = verify_repeats(primary, repeat)
        matched_penalties = [row["primary_pick_repeat_penalty_pct"] for row in comparisons
                             if row["primary_pick_repeat_penalty_pct"] is not None]
        receipt.update(
            same_pick=sum(row["same_pick"] for row in comparisons),
            matched_pool_jaccard=stats([row["matched_jaccard"] for row in comparisons]),
            workload_median_abs_latency_change_pct=stats([row["median_abs_latency_change_pct"]
                                                           for row in comparisons]),
            primary_pick_matched_count=len(matched_penalties),
            primary_pick_repeat_penalty_pct=stats(matched_penalties) if matched_penalties else None,
        )
        write_table(output / "repeat.csv", comparisons)
        save(output / "repeat-verification.json", receipt)
        print(f"Verified {receipt['workloads']} independently repeated workloads.")
    if cohort in ("final", "all"):
        root = cohort_path("final")
        require(read(root / "manifest.json") == rows["final"], "Final cohort mismatch")
        receipt, _, _, _ = checked_receipts(root, rows["final"], sealed=True)
        save(root / "verification.json", receipt)
        print(f"Verified integrity and operating contract for {receipt['workloads']} reserved final references.")
    require(not (STATE / "restore.json").exists(), "A shared power-restoration journal remains pending")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("all", "development", "repeat", "final"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--allow-partial", action="store_true", help="Verify an interrupted, restored development run.")
    args = parser.parse_args()
    analyze(args.cohort, args.output, args.allow_partial)


if __name__ == "__main__":
    main()
