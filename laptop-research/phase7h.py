"""Replay restricted Phase 7 proposals against the frozen development archive."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from phase7g import (FROZEN_HASHES, ROOT, development_data, digest, evaluate_prefix,
                     frozen_files, native_order, prior_order, proposals, rank_predictions,
                     read_json, write_csv, write_json)
from phase7g_audit import COMPATIBLE, checker_counts, origin, strict
from phase7g_profile import load_model
from phase7ml import prior_table
from phase7ml_data import PRECISIONS

import numpy as np


G = ROOT / "phase7g-results"
PROTOCOL = ROOT / "PHASE7H_PROTOCOL.md"
G_RECEIPT_SHA = "42ae334ca21b6fd26d1d257cf0d1306cd6de97165e023a88df95bb40b022834a"
G_RUN_SHA = "fe751ae7de2580fae9c7c7553c711b86ebd0eed2acd8214b8623820faf1c6c9a"
SOURCES = {
    "native": ("native",),
    "peer": ("peer",),
    "native+peer": ("native", "peer"),
    "native+peer+historical": ("native", "peer", "historical"),
    "all": ("native", "peer", "historical", "enumeration"),
}
BUDGETS = (1, 3, 5)
THRESHOLD = .05


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_inputs():
    protected = frozen_files()
    if any(protected[n] != sha for n, sha in FROZEN_HASHES.items()):
        raise ValueError("Frozen Phase 7 inputs differ")
    if digest(G / "reproduction-verification.json") != G_RECEIPT_SHA or digest(G / "run.json") != G_RUN_SHA:
        raise ValueError("Frozen Phase 7G receipts differ")
    receipt = read_json(G / "reproduction-verification.json")
    run = read_json(G / "run.json")
    artifacts = receipt["independently_verified_artifact_sha256"]
    if not receipt["independent_replay_completed"] or len(artifacts) != 20 or protected != run["frozen_inputs"]:
        raise ValueError("Phase 7G verification is incomplete or stale")
    if receipt["protocol_sha256"] != digest(ROOT / "PHASE7G_PROTOCOL.md"):
        raise ValueError("Frozen Phase 7G protocol differs")
    for name, sha in receipt["final_scripts_sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Frozen Phase 7G source changed: {name}")
    for name, sha in artifacts.items():
        if digest(G / name) != sha:
            raise ValueError(f"Phase 7G artifact differs: {name}")
    if artifacts["ranker-D.ubj"] != run["ranker_sha256"]["D"]:
        raise ValueError("Inconsistent frozen D booster hash")
    if digest(G / "scorer-cost-inputs.json") != receipt["timing_cost_input_sha256"]:
        raise ValueError("Phase 7G profile timing inputs differ")
    return protected, run, artifacts


def membership(record):
    return tuple(dict.fromkeys(origin(label) for label in record["sources"]))


def operation_rows(item, raw, memberships):
    records = raw["candidates"]
    baseline = checker_counts(records, raw["catalog"])
    for source, members in SOURCES.items():
        keep = set(members)
        retained = {tag: record for tag, record in records.items() if keep.intersection(memberships[tag])}
        counts = checker_counts(retained, raw["catalog"] if source == "all" else ())
        heuristic_calls = 3 * sum(label in keep for label in ("native", "peer"))
        vendor_checks = counts["vendor_blob_algo_check"] if "native" in keep else 0
        generation_checks = counts["reconstruction_algo_check"] + vendor_checks
        source_counts = Counter(memberships[tag][0] for tag in retained)
        all_origins = Counter(label for tag in retained for label in memberships[tag])
        individual = Counter(memberships[tag][0] for tag in retained if len(memberships[tag]) == 1)
        exclusive = sum(set(memberships[tag]) <= keep for tag in retained)
        compatible = [r for r in retained.values() if r["status"] in COMPATIBLE]
        strict_compatible = [r for r in compatible if strict(r["config"])]
        enum_tag_count = all_origins["enumeration"] if source == "all" else 0
        # Every label is evidence of at least one visit. The archive lacks duplicate visits.
        enum_upper = 3072 if source == "all" else 0
        yield dict(
            shape_id=item.shape_id, precision=item.kind, split=item.split, source=source,
            proposals=len(retained), proposals_avoided=len(records)-len(retained),
            exclusive_to_source_union=exclusive, api_compatible=len(compatible),
            api_compatible_strict=len(strict_compatible),
            strict_unmeasured=sum(r["status"] == "checked" for r in strict_compatible),
            strict_rejected=sum(r["status"] == "rejected" for r in strict_compatible),
            strict_numeric_failures=sum(r.get("rejected") in ("nonfinite", "relative L2") for r in strict_compatible),
            strict_measured=sum(r["status"] == "measured" for r in strict_compatible),
            heuristic_calls=heuristic_calls, heuristic_calls_avoided=6-heuristic_calls,
            algo_id_queries=int(source == "all"),
            algo_id_queries_avoided=int(source != "all"),
            enumeration_algo_init=counts["enumeration_algo_init"],
            enumeration_algo_init_avoided=baseline["enumeration_algo_init"]-counts["enumeration_algo_init"],
            capability_queries_lower=counts["capability_queries_lower"],
            capability_queries_upper=counts["capability_queries_upper"],
            capability_queries_avoided_lower=baseline["capability_queries_lower"] if source != "all" else 0,
            capability_queries_avoided_upper=baseline["capability_queries_upper"] if source != "all" else 0,
            enumerated_visits_lower=enum_tag_count, enumerated_visits_upper=enum_upper,
            enumeration_visits_avoided_lower=0 if source == "all" else sum("enumeration" in m for m in memberships.values()),
            enumeration_visits_avoided_upper=0 if source == "all" else 3072,
            reconstruction_algo_init=counts["reconstruction_algo_init"],
            reconstruction_algo_init_avoided=baseline["reconstruction_algo_init"]-counts["reconstruction_algo_init"],
            reconstruction_config_set_calls=counts["reconstruction_config_set_calls"],
            reconstruction_config_set_avoided=baseline["reconstruction_config_set_calls"]-counts["reconstruction_config_set_calls"],
            reconstruction_config_read_calls=(counts["reconstruction_algo_check"] + counts.get("status_readback_mismatch", 0))*9,
            reconstruction_algo_check=counts["reconstruction_algo_check"],
            reconstruction_algo_check_avoided=baseline["reconstruction_algo_check"]-counts["reconstruction_algo_check"],
            vendor_direct_check=vendor_checks, generation_algo_check=generation_checks,
            generation_algo_check_avoided=baseline["reconstruction_algo_check"]+baseline["vendor_blob_algo_check"]-generation_checks,
            archived_binds_on_retained=counts["bind_algo_check"],
            archive_full_generation_us=raw["costs_s"]["pool"]*1e6,
            **{f"first_origin_{label}": source_counts[label] for label in SOURCES["all"]},
            **{f"associated_{label}": all_origins[label] for label in SOURCES["all"]},
            **{f"exclusive_origin_{label}": individual[label] for label in SOURCES["all"]},
            **{f"reconstruction_{status}": counts.get(f"status_{status}", 0) for status in
               ("AlgoInit", "ConfigSet", "readback_mismatch", "AlgoCheck", "workspace", "checked", "measured", "rejected")})


def prefixes(orderings):
    for order, tags in orderings.items():
        for k in (None,) if order == "full" else BUDGETS:
            yield order, k, tags if k is None else tags[:k]


def measured_choice(prefix, early, retimed, reference, restricted_ref):
    if not prefix:
        return dict(selected=None, early_us=None, retimed_us=None, regret_original=None,
                    regret_restricted=None, best_in_prefix_us=None, within5_original=False,
                    within5_restricted=False, prefix_near_original=False)
    tag, selected, contained = evaluate_prefix(prefix, early, retimed)
    primary, restricted = selected / reference - 1, selected / restricted_ref - 1
    return dict(selected=tag, early_us=early[tag], retimed_us=selected, regret_original=primary,
                regret_restricted=restricted, best_in_prefix_us=contained,
                within5_original=primary <= THRESHOLD, within5_restricted=restricted <= THRESHOLD,
                prefix_near_original=contained/reference-1 <= THRESHOLD)


def describe_api_prefix(tags, records, retimed, reference):
    known = [retimed[t] for t in tags if t in retimed]
    unknown = [t for t in tags if records[t]["status"] == "checked"]
    rejected = [t for t in tags if records[t]["status"] == "rejected"]
    if len(known) + len(unknown) + len(rejected) != len(tags):
        raise ValueError("Unexpected API-prefix outcome")
    lower = any(t/reference - 1 <= THRESHOLD for t in known)
    return dict(known_n=len(known), unknown_n=len(unknown), rejected_n=len(rejected),
                numeric_failures=sum(records[t].get("rejected") in ("nonfinite", "relative L2") for t in rejected),
                completely_measured=bool(tags) and len(known) == len(tags),
                needs_prospective_measurement=bool(unknown), unknown_tags="|".join(unknown),
                rejected_outcomes="|".join(f"{t}={records[t].get('rejected','bind failure')}" for t in rejected),
                lower_hit=lower, upper_hit=lower or bool(unknown),
                timed_positions_us="|".join(str(retimed[t]) if t in retimed else "" for t in tags))


def evaluate_workload(item, raw, memberships, model, prior):
    records = raw["candidates"]
    indices = tuple(i for i, c in enumerate(item.candidates) if c.strict)
    items = proposals(item, indices)
    tags = tuple(p.tag for p in items)
    scores = model.inplace_predict(item.descriptors[list(indices)])
    orders = {"native": native_order(items), "prior": prior_order(items, item.kind, *prior),
              "D": rank_predictions(scores), "full": range(len(tags))}
    limited = {item.candidates[i].tag for i in item.limited}
    early = {c.tag: c.select_us for c in item.candidates if c.tag in limited}
    retimed = {c.tag: c.retime_us for c in item.candidates if c.strict and c.status == "measured"}
    reference = min(retimed[t] for t in limited)
    if not set(limited) <= set(tags) or set(tags) != {t for t, c in records.items()
                                                     if strict(c["config"]) and c["status"] in COMPATIBLE}:
        raise ValueError("Archived strict pools differ")
    measured, api = [], []
    identity = dict(shape_id=item.shape_id, precision=item.kind, category=item.category)
    for source, members in SOURCES.items():
        source_set = set(members)
        permitted = {tag for tag in records if source_set.intersection(memberships[tag])}
        api_orders = {o: tuple(tags[i] for i in order if tags[i] in permitted) for o, order in orders.items()}
        measured_orders = {o: tuple(t for t in order if t in limited) for o, order in api_orders.items()}
        restricted_ref = min((retimed[t] for t in measured_orders["full"]), default=None)
        source_loss = restricted_ref/reference - 1 if restricted_ref is not None else None
        for ordering, k, prefix in prefixes(measured_orders):
            measured.append(dict(**identity, source=source, ordering=ordering, requested_k=k, realized_k=len(prefix),
                                 restricted_n=len(measured_orders["full"]), original_n=len(limited),
                                 original_ref_us=reference, restricted_ref_us=restricted_ref,
                                 source_removal_regret=source_loss, empty_pool=restricted_ref is None,
                                 prefix="|".join(prefix), unranked_native_n=sum(
                                     not any(s.startswith("native:") for s in records[t]["sources"]) for t in prefix)
                                 if ordering == "native" else None,
                                 **measured_choice(prefix, early, retimed, reference, restricted_ref)))
        for ordering, k, prefix in prefixes(api_orders):
            api.append(dict(**identity, source=source, ordering=ordering, requested_k=k, realized_k=len(prefix),
                            total_proposals=len(permitted), compatible_strict_n=len(api_orders["full"]),
                            original_ref_us=reference, empty_pool=not api_orders["full"], prefix="|".join(prefix),
                            prefix_statuses="|".join(records[t]["status"] for t in prefix),
                            **describe_api_prefix(prefix, records, retimed, reference)))
    return measured, api


def groups(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        for precision in (row["precision"], "pooled"):
            key = (precision, *(row[n] for n in fields))
            grouped[key].append(row)
    for key, values in grouped.items():
        yield dict(zip(("precision", *fields), key)), values


def summary(selections, api, operations):
    measured_metrics, api_metrics, op_metrics = [], [], []
    fields = ("source", "ordering", "requested_k")
    for key, rows in groups(selections, fields):
        observed = [r for r in rows if r["retimed_us"] is not None]
        row = dict(**key, workloads=len(rows), selected_n=len(observed), empty_pools=len(rows)-len(observed),
                   realized_total=sum(r["realized_k"] for r in rows),
                   realized_mean=sum(r["realized_k"] for r in rows)/len(rows),
                   realized_min=min(r["realized_k"] for r in rows), realized_max=max(r["realized_k"] for r in rows),
                   pool_total=sum(r["restricted_n"] for r in rows), original_pool_total=sum(r["original_n"] for r in rows),
                   prefix_near_original_n=sum(r["prefix_near_original"] for r in rows),
                   unranked_native_n=sum(r["unranked_native_n"] or 0 for r in rows))
        for field in ("regret_original", "regret_restricted", "source_removal_regret"):
            values = [r[field] for r in observed]
            for quantile, name in ((50, "median"), (95, "p95"), (100, "max")):
                row[f"{field}_{name}"] = float(np.percentile(values, quantile)) if values else None
            row[f"{field}_mean"] = float(np.mean(values)) if values else None
            for cutoff in (1, 5, 10):
                row[f"{field}_within{cutoff}_n"] = sum(v <= cutoff/100 for v in values)
                row[f"{field}_within{cutoff}_rate"] = row[f"{field}_within{cutoff}_n"]/len(rows)
        measured_metrics.append(row)
    for key, rows in groups(api, fields):
        totals = ("total_proposals", "compatible_strict_n", "realized_k", "known_n", "unknown_n",
                  "rejected_n", "numeric_failures", "completely_measured", "empty_pool",
                  "needs_prospective_measurement", "lower_hit", "upper_hit")
        api_metrics.append(dict(**key, workloads=len(rows), **{n: sum(r[n] for r in rows) for n in totals}))
    for key, rows in groups(operations, ("split", "source")):
        totals = {name: sum(r[name] for r in rows) for name in rows[0]
                  if name not in ("shape_id", "precision", "split", "source", "archive_full_generation_us")}
        op_metrics.append(dict(**key, workloads=len(rows), **totals,
                               full_generation_median_us=float(np.median([r["archive_full_generation_us"] for r in rows]))))
    return measured_metrics, api_metrics, op_metrics


def paired(selections):
    by_arm = defaultdict(dict)
    for row in selections:
        by_arm[row["source"], row["ordering"], row["requested_k"]][row["shape_id"], row["precision"]] = row
    shapes = sorted({r["shape_id"] for r in selections})
    rng = np.random.default_rng(2797)
    draws = rng.integers(len(shapes), size=(10000, len(shapes)))
    indices = np.vstack((np.arange(len(shapes)), draws))
    delta_rows, regression_rows = [], []
    for k in (3, 5):
        left = by_arm["native+peer", "D", k]
        comparators = [("native+peer", "native", k), ("native+peer", "prior", k),
                       ("native", "native", k), ("all", "D", k), ("native+peer+historical", "D", k)]
        if k == 5:
            comparators.append(("native+peer", "full", None))
        for comparator in [None, *comparators]:
            right = by_arm[comparator] if comparator else None
            if right:
                for identity, a in left.items():
                    b = right[identity]
                    ratio = a["retimed_us"]/b["retimed_us"]-1 if a["retimed_us"] and b["retimed_us"] else None
                    if (ratio is not None and ratio > 0) or a["selected"] is None:
                        regression_rows.append(dict(shape_id=identity[0], precision=identity[1], k=k,
                                                    comparator_source=comparator[0], comparator_ordering=comparator[1],
                                                    comparator_k=comparator[2], selected=a["selected"],
                                                    comparator_selected=b["selected"], relative_slowdown=ratio,
                                                    selected_us=a["retimed_us"], comparator_us=b["retimed_us"]))
            for precision in ("pooled", *PRECISIONS):
                kinds = PRECISIONS if precision == "pooled" else (precision,)
                a = [[left[shape, dtype] for dtype in kinds] for shape in shapes]
                b = [[right[shape, dtype] for dtype in kinds] for shape in shapes] if right else None
                values = np.asarray([[float(r["within5_original"]) for r in pair] for pair in a])
                if b is not None:
                    values -= np.asarray([[float(r["within5_original"]) for r in pair] for pair in b])
                measures = {"within5_rate": values}
                if b is not None:
                    compare = lambda fn: np.asarray([[fn(x, y) if x["retimed_us"] and y["retimed_us"] else np.nan
                                                      for x, y in zip(ar, br)] for ar, br in zip(a, b)])
                    measures["mean_regret_change"] = compare(lambda x, y: x["regret_original"]-y["regret_original"])
                    measures["kernel_speedup"] = compare(lambda x, y: np.log(y["retimed_us"]/x["retimed_us"]))
                for metric, values in measures.items():
                    sampled = values[indices].reshape(len(indices), -1)
                    n = np.isfinite(sampled).sum(axis=1)
                    samples = np.divide(np.nansum(sampled, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
                    if metric == "kernel_speedup":
                        samples = np.exp(samples)
                    lo, hi = np.nanpercentile(samples[1:], [2.5, 97.5]) if np.any(n[1:]) else (np.nan, np.nan)
                    delta_rows.append(dict(precision=precision, k=k, metric=metric,
                                           comparator_source=comparator[0] if comparator else None,
                                           comparator_ordering=comparator[1] if comparator else None,
                                           comparator_k=comparator[2] if comparator else None,
                                           estimate=samples[0], ci_low=lo, ci_high=hi, observed_workloads=n[0],
                                           bootstrap_shape_draws=len(draws), finite_draws=int(np.sum(n[1:] > 0))))
    return delta_rows, regression_rows


def verify_all_source(selections, api):
    measured = {(r["shape_id"], r["precision"], r["ordering"], r["requested_k"]): r
                for r in selections if r["source"] == "all"}
    checks = 0
    for row in csv_rows(G / "topk-selections.csv"):
        k = int(row["requested_k"]) if row["requested_k"] else None
        key = row["shape_id"], row["precision"], row["policy"], k
        if key not in measured:
            continue
        now = measured[key]
        if now["selected"] != row["selected_tag"] or now["retimed_us"] != float(row["selected_retimed_us"]):
            raise ValueError(f"All-source Phase 7G reference differs for {key}")
        checks += 1
    api_by_key = {(r["shape_id"], r["precision"], r["ordering"], r["requested_k"]): r
                  for r in api if r["source"] == "all"}
    api_checks = 0
    for row in csv_rows(G / "api-pool-prefixes.csv"):
        key = row["shape_id"], row["precision"], row["policy"], int(row["requested_k"])
        if key in api_by_key:
            if api_by_key[key]["prefix"] != row["prefix_tags"]:
                raise ValueError(f"Archived API prefix differs for {key}")
            api_checks += 1
    if checks != len(measured) or api_checks != 2 * len(BUDGETS) * 46:
        raise ValueError("Missing all-source archival matches")
    return checks, api_checks


def main():
    from phase7h_costs import amortization
    from phase7h_reuse import build_fixture, profile_inputs, synthetic_reuse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "phase7h-results")
    parser.add_argument("--verify-against", type=Path)
    options = parser.parse_args()
    check = options.verify_against.resolve() if options.verify_against else None
    out = options.output.resolve()
    if out.is_relative_to(ROOT / "raw") or out.is_relative_to(G) or out == check:
        raise ValueError("Use a new output directory outside archives")
    if not PROTOCOL.is_file() or "torch" in sys.modules:
        raise ValueError("Missing Phase 7H protocol or non-CPU process state")
    protected, previous, g_artifacts = verify_inputs()
    train, validation, inputs, paths, manifest = development_data()
    if inputs != previous["development_inputs"]:
        raise ValueError("Phase 7H development input cohort differs from Phase 7G")
    out.mkdir(parents=True)
    print("Verified archived Phase 7G replay and the 79/23 development cohorts.", flush=True)
    model = load_model(G, "D")
    prior = prior_table(train)
    operations, membership_rows, selections, api, fixtures = [], [], [], [], []
    for item in (*train, *validation):
        raw = read_json(paths[item.id])
        memberships = {tag: membership(value) for tag, value in raw["candidates"].items()}
        operations.extend(operation_rows(item, raw, memberships))
        if item.split != "validation":
            continue
        for tag, value in raw["candidates"].items():
            membership_rows.append(dict(shape_id=item.shape_id, precision=item.kind, tag=tag,
                                        first_origin=memberships[tag][0], associated_origins="|".join(memberships[tag]),
                                        source_labels="|".join(value["sources"]), status=value["status"],
                                        strict=strict(value["config"]), cohort=value.get("cohort"),
                                        rejection=value.get("rejected")))
        measured_rows, api_rows = evaluate_workload(item, raw, memberships, model, prior)
        selections.extend(measured_rows)
        api.extend(api_rows)
        if item.kind == "bf16":
            chosen = next(r["selected"] for r in measured_rows if (r["source"], r["ordering"], r["requested_k"]) ==
                          ("native+peer", "D", 5))
            if chosen is None:
                first = native_order(proposals(item, item.limited))[0]
                chosen = item.candidates[item.limited[first]].tag
            fixtures.append(build_fixture(manifest[item.shape_id], raw, paths[item.id], chosen,
                                          g_artifacts["ranker-D.ubj"]))
    matches, api_matches = verify_all_source(selections, api)
    metrics, bounds, operation_metrics = summary(selections, api, operations)
    paired_intervals, regressions = paired(selections)
    unknowns = []
    for row in api:
        if row["requested_k"] != 5 or not row["unknown_n"]:
            continue
        for position, (tag, status) in enumerate(zip(row["prefix"].split("|"), row["prefix_statuses"].split("|")), 1):
            if status == "checked":
                unknowns.append({**{n: row[n] for n in ("shape_id", "precision", "source", "ordering")},
                                 "position": position, "tag": tag})
    for name, rows in (
        ("restricted-selections", selections), ("restricted-metrics", metrics), ("paired-bootstrap", paired_intervals),
        ("paired-regressions", regressions), ("api-prefixes", api), ("api-coverage", bounds),
        ("prospective-unknowns-k5", unknowns), ("proposal-operations", operations),
        ("proposal-operation-summary", operation_metrics), ("validation-proposal-membership", membership_rows),
    ):
        write_csv(out / f"{name}.csv", rows)
    write_json(out / "cache-fixtures.json", fixtures)
    synthetic_reuse(out, fixtures)
    print("Restricted selections, operation audit and synthetic reuse complete.", flush=True)
    timing = profile_inputs(out, check)
    amortization(out, selections, timing)
    if protected != frozen_files() or "torch" in sys.modules or digest(G / "ranker-D.ubj") != g_artifacts["ranker-D.ubj"]:
        raise ValueError("Frozen state changed or GPU framework imported")
    excluded = {"cache-timing.csv", "cache-timing-summary.csv", "cache-timing-inputs.json", "run.json"}
    deterministic = {p.name: digest(p) for p in sorted(out.iterdir()) if p.name not in excluded}
    if check:
        prior_run = read_json(check / "run.json")
        if deterministic != prior_run["deterministic_outputs"] or any(digest(check / n) != h for n, h in deterministic.items()):
            raise ValueError("Independent CPU replay differs")
    write_json(out / "run.json", dict(protocol_sha256=digest(PROTOCOL), phase7g_receipt_sha256=G_RECEIPT_SHA,
                                     frozen_inputs=protected, phase7g_artifacts=g_artifacts,
                                     development_inputs=inputs, phase7g_measured_selection_matches=matches,
                                     phase7g_api_prefix_matches=api_matches, deterministic_outputs=deterministic,
                                     timing_inputs_sha256=digest(out / "cache-timing-inputs.json"),
                                     independent_replay_verified=bool(check), model_retrained=False,
                                     sources={name: digest(ROOT / name) for name in ("phase7h.py", "phase7h_cache.py",
                                              "phase7h_reuse.py", "phase7h_costs.py", "test_phase7h.py")}))
    print(f"{len(deterministic)} deterministic artifacts verified at {out}", flush=True)


if __name__ == "__main__":
    main()
