"""Export CPU-only Phase 8A audit evidence from the reviewed replacement collection."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from phase8a import D_MODEL, DISTRIBUTIONS, H, LEGACY_STOP, LOCK, RAW, ROOT, STATE, digest, save, verify_lock
from phase8a_analysis import case_positions, effective_rows, require, summarize, verified_session, write_table
from phase8a_session_a_replacement import FAILED_RECEIPT_SHA, READINESS_SHA, REPLACEMENT, STARTUP_LATCH_SHA

A_SHA = "2232c77ead094d3a2d28c13ae793f49be687b709bb11e0b78373c61194c23e2e"
GENERATION_STAGES = (
    "target_layout_us", "peer_layout_us", "native_query_us", "peer_query_us",
    "descriptor_read_us", "descriptor_read_and_dedup_us", "target_check_us", "target_reconstruct_check_us",
)
ORDERING_STAGES = ("feature_us", "scorer_us", "sort_us")


def generation_rows(label, cases):
    for shape, case in cases.items():
        for arm, preparation in case["preparation"].items():
            times = preparation["prep_us"]
            yield dict(session=label, shape_id=shape, arm=arm, preparation_position=case["prepare_order"].index(arm)+1,
                       public_tuples=len(preparation["outcomes"]), available_ids=len(case["api_order"][arm]),
                       generation_us=sum(times.get(stage, 0.) for stage in GENERATION_STAGES),
                       preparation_us=sum(times.values()),
                       **{stage: times.get(stage) for stage in (*GENERATION_STAGES, *ORDERING_STAGES)})


def numerical_rows(label, cases):
    for name, seed in DISTRIBUTIONS.items():
        checks = [check for case in cases.values() for row in case["measurements"].values()
                  for check in row["validation"][name]]
        evidence = [check for check in checks if check.get("relative_l2") is not None and check.get("max_abs") is not None]
        yield dict(session=label, distribution=name, seed=seed, checks=len(checks),
                   passed=sum(check["status"] == "passed" for check in checks),
                   maximum_relative_l2=max((check["relative_l2"] for check in evidence), default=None),
                   maximum_absolute_error=max((check["max_abs"] for check in evidence), default=None))


def crossover(offset, slope):
    """Describe strictly lower cost for positive integer reuse counts."""
    if slope < 0 and offset+slope >= 0:
        return "from", math.floor(offset/-slope)+1
    if slope > 0 and offset+slope < 0:
        return "through", math.ceil(-offset/slope)-1
    return ("always" if offset+slope < 0 else "never"), None


def break_even_rows(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["session"], row["shape_id"]][row["arm"], row["k"]] = row
    for (label, shape), policies in grouped.items():
        for (arm, k), row in policies.items():
            baselines = [("vendor", None), ("union_full", None)]
            if arm == "union_D":
                baselines.extend([("union_native", k), ("union_prior", k)])
            for base_arm, base_k in baselines:
                if (arm, k) == (base_arm, base_k) or arm == "vendor":
                    continue
                base = policies[base_arm, base_k]
                for model, field in (("cached_wall", "dispatch_wall_us_per_call"), ("kernel", "retimed_us")):
                    offset = row["tuning_us"] - base["tuning_us"]
                    slope, direction, repeats, wins = None, "missing_selection", None, None
                    if row[field] is not None and base[field] is not None:
                        slope = row[field] - base[field]
                        direction, repeats = crossover(offset, slope)
                        wins = offset + 10000*slope < 0
                    yield dict(session=label, shape_id=shape, arm=arm, k=k, comparator=base_arm,
                               comparator_k=base_k, cost_model=model, tuning_delta_us=offset,
                               per_call_delta_us=slope, result=direction, repeat_boundary=repeats, cheaper_at_10000=wins)


def selection_rows(by_session):
    by_id = {(row["session"], row["shape_id"], row["arm"], row["k"]): row
             for rows in by_session.values() for row in rows}
    for a in by_session["A"]:
        b = by_id["B", a["shape_id"], a["arm"], a["k"]]
        yield dict(shape_id=a["shape_id"], arm=a["arm"], k=a["k"], selected_a=a["selected"], selected_b=b["selected"],
                   tag_a=a["tag"], tag_b=b["tag"], same_blob=bool(a["selected"] and a["selected"] == b["selected"]),
                   same_tag=bool(a["tag"] and a["tag"] == b["tag"]), both_unselected=not a["selected"] and not b["selected"],
                   retimed_us_a=a["retimed_us"], retimed_us_b=b["retimed_us"],
                   within5_a=a["within5"], within5_b=b["within5"],
                   prep_us_a=a["independent_prep_us"], prep_us_b=b["independent_prep_us"],
                   tuning_us_a=a["tuning_us"], tuning_us_b=b["tuning_us"],
                   projected_10000_us_a=a["total_10000_us"], projected_10000_us_b=b["total_10000_us"])


def candidate_stability(cases_a, cases_b):
    for shape, a in cases_a.items():
        b = cases_b[shape]
        for arm, order_a in a["api_order"].items():
            order_b = b["api_order"][arm]
            only_a = set(order_a) - set(order_b)
            only_b = set(order_b) - set(order_a)
            yield dict(shape_id=shape, arm=arm, candidates_a=len(order_a), candidates_b=len(order_b),
                       opaque_set_same=not only_a and not only_b, opaque_order_same=order_a == order_b,
                       only_a=" ".join(sorted(only_a)), only_b=" ".join(sorted(only_b)))


def session_evidence(collection, label, session, cases):
    preflight = session["preflight"]
    active = preflight["telemetry"] + [sample for case in cases.values() for sample in case["telemetry"]]
    cooling = preflight["cooling"] + [pause for case in cases.values() for pause in case["passive_cooling"]]
    return dict(session_id=session["session_id"], process_id=session["process_id"], seed=session["seed"],
                receipt_sha256=digest(collection / label / "session.json"), checkpoints_sha256=session["case_hashes"],
                approval_sha256=session["approval_sha256"], model_sha256=session["loaded_model_sha256"],
                start_time_ns=session["start_time_ns"], end_time_ns=session["end_time_ns"],
                preflight={key: value for key, value in preflight.items() if key != "telemetry"},
                active_samples=len(active), peak_temperature_c=max(row["temperature_c"] for row in active),
                power_enforced_mw=sorted({row["limit_mw"] for row in active}),
                workload_boundary_pairs_verified=2*len(cases), cooling_pauses=len(cooling),
                cooling_seconds=sum(row["elapsed_s"] for row in cooling), original=session["original"],
                restored=session["restored"], recovery_pending=session["recovery_pending"],
                execution_ids=sum(len(case["measurements"]) for case in cases.values()),
                physical_workload_wall_us=sum(case["workload_wall_us"] for case in cases.values()),
                physical_held_out_us=sum(sum(row["round_wall_us"][3:]) for case in cases.values()
                                         for row in case["measurements"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, default=REPLACEMENT, help="Root containing the reviewed A and B folders")
    parser.add_argument("--output", type=Path, required=True, help="New audit directory outside the archive")
    parser.add_argument("--session-a-only", action="store_true", help="Export verified A without evaluating two-session gates")
    args = parser.parse_args()
    collection, output = args.collection.resolve(), args.output.resolve()
    require(not any(output.is_relative_to(path) for path in (RAW, H, D_MODEL.parent, collection)),
            "Write outputs outside existing archives")
    require(not output.exists(), f"Choose a new output directory: {output}")
    stopped = (collection / "safety-stop.json").exists()
    require(args.session_a_only or not stopped, "A replacement safety stop blocks acceptance")

    checksums = {LOCK: READINESS_SHA, RAW / "phase8a/A/session.json": FAILED_RECEIPT_SHA,
                 RAW / "phase8a/safety-stop.json": STARTUP_LATCH_SHA, collection / "A/session.json": A_SHA}
    for path, expected in checksums.items():
        require(digest(path) == expected, f"Reviewed replacement provenance differs: {path}")
    lock = verify_lock()
    labels = ("A",) if args.session_a_only else ("A", "B")
    for label in labels:
        require((collection / label / "session.json").is_file(), f"Missing Session {label} receipt in {collection}")
    verified = {label: verified_session(collection / label, label, lock, READINESS_SHA) for label in labels}
    rows = {label: effective_rows(label, cases) for label, (_, cases) in verified.items()}
    policy = [row for label in labels for row in rows[label]]
    if args.session_a_only:
        output.mkdir(parents=True)
        write_table(output / "policy-results.csv", policy)
        a, _ = verified["A"]
        write_table(output / "phase7h-positions.csv", case_positions(collection / "A", "A", lock, READINESS_SHA, a))
    else:
        summarize(collection, lock, READINESS_SHA, output)
        write_table(output / "candidate-stability.csv", list(candidate_stability(verified["A"][1], verified["B"][1])))
        write_table(output / "selection-stability.csv", list(selection_rows(rows)))

    write_table(output / "candidate-generation.csv",
                [row for label, (_, cases) in verified.items() for row in generation_rows(label, cases)])
    write_table(output / "numerical-summary.csv",
                [row for label, (_, cases) in verified.items() for row in numerical_rows(label, cases)])
    write_table(output / "break-even.csv", list(break_even_rows(policy)))
    save(output / "verification.json", dict(
        scope="session_a_only" if args.session_a_only else "frozen_two_session",
        collection=str(collection.relative_to(ROOT)) if collection.is_relative_to(ROOT) else str(collection),
        readiness_lock_sha256=READINESS_SHA, original_lock_sha256=lock["original_lock_sha256"],
        protocol_sha256=lock["protocol_sha256"], legacy_stop_sha256=digest(LEGACY_STOP),
        historical_failed_receipt_sha256=FAILED_RECEIPT_SHA, historical_startup_latch_sha256=STARTUP_LATCH_SHA,
        reproducer_sha256=digest(Path(__file__)), replacement_stop_latch_present=stopped,
        session_b_receipt_present=(collection / "B/session.json").is_file(),
        restoration_journal_present=(STATE / "restore.json").exists(),
        temporary_restoration_journal_present=(STATE / "restore.json.tmp").exists(),
        sessions={label: session_evidence(collection, label, session, cases)
                  for label, (session, cases) in verified.items()},
        outputs_sha256={path.name: digest(path) for path in sorted(output.iterdir())}))
    print(f"Wrote {', '.join(labels)} audit evidence to {output}")


if __name__ == "__main__":
    main()
