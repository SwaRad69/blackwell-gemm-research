"""Audit the archived generator and estimate cached deployment costs."""

import math
from collections import Counter, defaultdict

from phase7g import (BUDGETS, ROOT, WIDTH, geomean, native_order, proposals, rank_predictions,
                     read_json, write_csv)
from phase7g_cache import CacheKey, Configuration, ConfigurationCache, CONFIG_FIELDS
from phase7ml_data import PILOT

import numpy as np


SOURCES = ("native", "historical", "peer", "enumeration")
SOURCE_COMBINATIONS = (
    ("native",), ("historical",), ("peer",), ("enumeration",),
    ("native", "historical"), ("native", "peer"), ("native", "historical", "peer"), SOURCES,
)
RECONSTRUCTION_CHECKS = {"AlgoCheck", "workspace", "checked", "measured", "rejected"}
COMPATIBLE = {"checked", "measured", "rejected"}
REPETITIONS = (1, 10, 100, 1000, 10000, 100000)


def origin(label):
    return {"capabilities": "enumeration", "phase6": "historical",
            "native": "native", "peer": "peer"}[label.split(":", 1)[0]]


def strict(config):
    return config["split"] <= 1 or config["reduction"] == 2


def checker_counts(records, catalog):
    stages = Counter(r.get("reconstructed_status", r["status"]) for r in records.values())
    if set(stages) - (RECONSTRUCTION_CHECKS | {"AlgoInit", "ConfigSet", "readback_mismatch"}):
        raise ValueError("Unknown reconstruction stage")
    initialized = sum(r["init_rc"] == 0 for r in catalog)
    attempted_binds = sum("attempt_position" in r for r in records.values())
    reconstruction_checks = sum(stages[s] for s in RECONSTRUCTION_CHECKS)
    vendor_checks = sum(r.get("native_default", False) for r in records.values())
    config_sets = 0
    for record in records.values():
        stage = record.get("reconstructed_status", record["status"])
        if stage == "ConfigSet":
            config_sets += CONFIG_FIELDS.index(record["field"])
        elif stage != "AlgoInit":
            config_sets += len(CONFIG_FIELDS) - 1
    return dict(heuristic_calls=6, algo_id_queries=1, enumeration_algo_init=len(catalog),
                capability_queries_lower=6 * initialized, capability_queries_upper=8 * initialized,
                reconstruction_algo_init=len(records), reconstruction_config_set_calls=config_sets,
                reconstruction_algo_check=reconstruction_checks, vendor_blob_algo_check=vendor_checks,
                bind_algo_check=attempted_binds,
                all_algo_check=reconstruction_checks + vendor_checks + attempted_binds,
                **{f"status_{key}": stages[key] for key in sorted(stages)})


def cache_fields(shape, raw, contract, design):
    return dict(dimensions={d: shape[d] for d in ("m", "n", "k")},
                operation={**raw["descriptor"], "scalar_pointer_mode": "host",
                           "workspace_alignment_requirement_bytes": 256,
                           "weight_rotation": "two buffers with identical values"},
                workspace_bytes=design["workspace_bytes"],
                device=dict(uuid=contract["software"]["uuid"], model=contract["software"]["gpu"],
                            compute_capability=contract["compute_capability"], sm_count=contract["sm_count"],
                            l2_bytes=contract["l2_bytes"], device_bytes=contract["device_bytes"]),
                software={**contract["software"], "windows": contract["windows"]},
                operating=dict(ac=1, saver=0, mode="godmode", preset="GPU100", power_w=design["watts"],
                               windows_scheme=contract["scheme"], preset_digest=contract["digest"],
                               max_sample_temperature_exclusive_c=80, timing_contract=raw["plan_id"]),
                validation=dict(tolerance=raw["tolerance"], input_sha256=raw["input_sha256"],
                                reference="quantized operands, CPU FP64, full output",
                                strict_split_reduction="split<=1 or reduction=2"),
                policy="exact_vendor")


def cost_rows(raw, design, workload):
    rows = defaultdict(lambda: dict(benchmark_wall_us=0., benchmark_gpu_proxy_us=0., early_rounds=0))
    for block in raw["samples"]:
        if block["trial"] >= 3:
            continue
        row = rows[block["tag"]]
        row["benchmark_wall_us"] += (block["after"]["time_ns"] - block["before"]["time_ns"]) / 1000
        # Timed events plus estimated warmup durations, excluding host work.
        row["benchmark_gpu_proxy_us"] += (sum(block["eager_us"]) *
                                        (1 + design["warmup_eager"] / design["eager_calls"]) +
                                        sum(block["graph_us"]) * (1 + 1 / design["graph_replays"]))
        row["early_rounds"] += 1
    counts = checker_counts(raw["candidates"], raw["catalog"])
    cost = raw["costs_s"]
    for tag, row in rows.items():
        if row["early_rounds"] != 3 or row["benchmark_wall_us"] <= 0:
            raise ValueError(f"Bad archived early wall cost for {workload.id}, {tag}")
        row.update(shape_id=workload.shape_id, precision=workload.kind, tag=tag,
                   graph_setup_allocated_us=cost["graph_setup"] * 1e6 / len(rows),
                   validation_allocated_us=cost["validation"] * 1e6 / counts["bind_algo_check"],
                   generation_us=cost["pool"] * 1e6, problem_setup_us=cost["problem_setup"] * 1e6)
    return dict(rows)


def audit(out, train, validation, paths, manifest, models):
    designs = {path: read_json(path / "design.json") for path in {p.parent.parent for p in paths.values()}}
    contract = read_json(PILOT / "contract.json")
    workload_rows, source_rows, prospective, costs, fixtures = [], [], [], {}, []
    example = ConfigurationCache()
    for workload in (*train, *validation):
        path = paths[workload.id]
        raw = read_json(path)
        records = raw["candidates"]
        design = designs[path.parent.parent]
        info = dict(shape_id=workload.shape_id, precision=workload.kind, split=workload.split,
                    category=workload.category, source_archive=path.parent.parent.name)
        tags = {workload.candidates[i].tag for i in workload.limited}
        measured = {r.tag: r.retime_us for r in workload.candidates if r.strict and r.status == "measured"}
        reference = min(measured[tag] for tag in tags)
        near = {tag for tag in tags if measured[tag] / reference - 1 <= .05}
        all_reference = min(measured.values())
        near_all = {tag for tag, latency in measured.items() if latency / all_reference - 1 <= .05}
        memberships = {tag: tuple(dict.fromkeys(origin(src) for src in r["sources"]))
                       for tag, r in records.items()}
        eligible = {tag for tag, r in records.items() if strict(r["config"]) and r["status"] in COMPATIBLE}
        if eligible != {r.tag for r in workload.candidates if r.strict}:
            raise ValueError(f"Reconstructed API pool differs from locked loader for {workload.id}")
        unknown = {tag for tag in eligible if records[tag]["status"] == "checked"}
        rejected = {tag for tag in eligible if records[tag]["status"] == "rejected"}
        archived_counts = checker_counts(records, raw["catalog"])
        workload_rows.append(dict(
            **info, proposals=len(records), api_eligible_strict=len(eligible),
            api_eligible_unmeasured=len(unknown), bind_rejected_strict=len(rejected),
            strict_measured_all=len(measured), strict_measured_limited=len(tags),
            strict_measured_fraction=len(measured) / len(eligible), limited_fraction=len(tags) / len(eligible),
            vendor_strict=strict(records[raw["default"]]["config"]), candidate_pool_wall_us=raw["costs_s"]["pool"] * 1e6,
            **archived_counts))
        for combination in SOURCE_COMBINATIONS:
            source_set = set(combination)
            retained = {tag for tag, members in memberships.items() if source_set.intersection(members)}
            exclusive = {tag for tag, members in memberships.items() if set(members) <= source_set}
            source_rows.append(dict(
                **info, sources="+".join(combination), overlapping_proposals=len(retained),
                first_origin_proposals=sum(memberships[tag][0] in source_set for tag in retained),
                exclusive_proposals=len(exclusive), api_eligible_strict=len(retained & eligible),
                api_unmeasured=len(retained & unknown), bind_rejected=len(retained & rejected),
                strict_measured_all=len(retained & measured.keys()), strict_measured_limited=len(retained & tags),
                within5_limited=len(retained & near), within5_limited_total=len(near),
                within5_limited_exclusive=len(exclusive & near),
                within5_all_measured=len(retained & near_all),
                within5_all_measured_total=len(near_all),
                contains_within5_limited=bool(retained & near),
                contains_within5_all_measured=bool(retained & near_all),
                best_observed_limited_us=min((measured[t] for t in retained & tags), default=None)))
        if workload.split != "validation":
            continue
        indices = tuple(i for i, candidate in enumerate(workload.candidates) if candidate.strict)
        items = proposals(workload, indices)
        api_tags = [p.tag for p in items]
        native = native_order(items)
        descriptors = workload.descriptors[list(indices)]
        d_order = rank_predictions(models["D"].inplace_predict(descriptors[:, :WIDTH["D"]]))
        for policy, order in (("native", native), ("D", d_order)):
            for k in BUDGETS:
                prefix = [api_tags[i] for i in order[:k]]
                present = [tag for tag in prefix if tag in measured]
                n_unknown = sum(tag in unknown for tag in prefix)
                n_rejected = sum(tag in rejected for tag in prefix)
                best_known_us = min((measured[tag] for tag in present), default=None)
                observed_hit = any(measured[tag] / reference - 1 <= .05 for tag in present)
                prospective.append(dict(
                    **info, policy=policy, requested_k=k, realized_k=len(prefix), api_pool_n=len(indices),
                    prefix_tags="|".join(prefix), statuses="|".join(records[tag]["status"] for tag in prefix),
                    known_timings_us="|".join(str(measured[tag]) if tag in measured else "" for tag in prefix),
                    archive_measured=len(present), archive_unknown=n_unknown, bind_rejected=n_rejected,
                    prefix_fully_measured=len(present) == len(prefix), near_hit_observed=observed_hit,
                    near_hit_possible=observed_hit or n_unknown > 0,
                    known_best_retimed_us=best_known_us, limited_reference_us=reference))
        costs[workload.id] = cost_rows(raw, design, workload)
        fields = cache_fields(manifest[workload.shape_id], raw, contract, design)
        vendor = raw["candidates"][raw["default"]]
        cfg = Configuration(tuple(vendor["config"][k] for k in CONFIG_FIELDS), vendor["workspace"], vendor["blob"])
        example.put(CacheKey.build(**fields), cfg)
        limited = [i for i, tag in enumerate(api_tags) if tag in tags]
        fixtures.append(dict(shape_id=workload.shape_id, precision=workload.kind, cache_fields=fields,
                             cache_config=dict(public_tuple=cfg.public_tuple, workspace_bytes=cfg.workspace_bytes,
                                               blob=cfg.blob),
                             native_items=[(p.tag, p.native_rank, p.key) for p in items],
                             configs=[records[tag]["config"] for tag in api_tags],
                             matrix=[[float(v) if np.isfinite(v) else None for v in row] for row in descriptors],
                             limited=limited, sm_count=contract["sm_count"], l2_bytes=contract["l2_bytes"]))
    cache_path = out / "cache-example.json"
    example.save(cache_path)
    restored = ConfigurationCache.load(cache_path)
    if restored.entries != example.entries:
        raise ValueError("Archive configuration cache did not round-trip")
    write_csv(out / "proposal-workloads.csv", workload_rows)
    write_csv(out / "proposal-sources.csv", source_rows)
    write_csv(out / "api-pool-prefixes.csv", prospective)
    write_csv(out / "archived-costs.csv", [r for group in costs.values() for r in group.values()])
    source_summary = []
    for split in ("train", "validation"):
        for precision in ("pooled", "fp16", "bf16"):
            for combination in SOURCE_COMBINATIONS:
                label = "+".join(combination)
                rows = [r for r in source_rows if r["split"] == split and r["sources"] == label
                        and (r["precision"] == precision or precision == "pooled")]
                sums = {field: sum(r[field] for r in rows) for field in
                        ("overlapping_proposals", "first_origin_proposals", "exclusive_proposals",
                         "api_eligible_strict", "api_unmeasured", "bind_rejected", "strict_measured_all",
                         "strict_measured_limited", "within5_limited", "within5_limited_total",
                         "within5_limited_exclusive", "within5_all_measured", "within5_all_measured_total",
                         "contains_within5_limited", "contains_within5_all_measured")}
                source_summary.append(dict(split=split, precision=precision, sources=label,
                                           workloads=len(rows), **sums))
    write_csv(out / "source-coverage.csv", source_summary)
    api_summary = []
    for precision in ("pooled", "fp16", "bf16"):
        for policy in ("native", "D"):
            for k in BUDGETS:
                rows = [r for r in prospective if r["policy"] == policy and r["requested_k"] == k
                        and (r["precision"] == precision or precision == "pooled")]
                fields = ("realized_k", "archive_measured", "archive_unknown", "bind_rejected",
                          "prefix_fully_measured", "near_hit_observed", "near_hit_possible")
                api_summary.append(dict(precision=precision, policy=policy, requested_k=k, workloads=len(rows),
                                        **{field: sum(r[field] for r in rows) for field in fields}))
    write_csv(out / "api-pool-summary.csv", api_summary)
    return costs, fixtures


def crossover(left_fixed, left_per_call, right_fixed, right_per_call):
    """Return first integer at which the eventual winner is strictly cheaper."""
    fixed = left_fixed - right_fixed
    slope = left_per_call - right_per_call
    if slope == 0:
        return (("tie", None) if fixed == 0 else ("left" if fixed < 0 else "right", 1))
    eventual = "left" if slope < 0 else "right"
    parity = -fixed / slope
    return eventual, max(1, math.floor(parity) + 1)


def scenarios(out, selections, costs, profile, fixtures):
    # Keep measured NumPy scalars and the JSON round trip on the same summation path.
    profile = {key: float(value) for key, value in profile.items()}
    labels = {"exact_vendor": "A_vendor", "full": "B_conventional", "D": "C_ML_top5", "native": "native_top5"}
    model_rows, break_even = [], []
    for fixture in fixtures:
        identity = fixture["shape_id"], fixture["precision"]
        matched = {labels[r["policy"]]: r for r in selections
                   if (r["shape_id"], r["precision"]) == identity and r["policy"] in labels
                   and (r["requested_k"] is None or r["requested_k"] == 5)}
        if len(matched) != len(labels):
            raise ValueError("Missing scenario policy")
        archive = costs[identity]
        for name, vendor_query in (("low_event_proxy", 10), ("base_archive_blocks", 100),
                                   ("high_archive_setup", 1000)):
            high = name == "high_archive_setup"
            low = name == "low_event_proxy"
            components = {}
            for policy, row in matched.items():
                vendor = policy == "A_vendor"
                selected_cost = archive[row["selected_tag"]]
                prefix = [] if vendor else row["prefix_tags"].split("|")
                benchmark = sum(archive[t]["benchmark_gpu_proxy_us"] if low else
                                archive[t]["benchmark_wall_us"] + archive[t]["graph_setup_allocated_us"]
                                for t in prefix)
                validation = sum(archive[t]["validation_allocated_us"] for t in prefix)
                if vendor and high:
                    validation = selected_cost["validation_allocated_us"]
                lookup = profile["cache_hit_us"]
                key_build = profile["cache_key_build_us"]
                feature = profile["features_api_us"] if policy == "C_ML_top5" else 0
                scorer = (profile["cold_scorer_us"] if high else profile["scorer_api_us"]) if policy == "C_ML_top5" else 0
                # Native ordering through the cached library recommendation already supplies the order.
                # Our full-generator native fallback ordering on a miss incurs this measured host cost.
                if policy == "native_top5":
                    scorer = profile["native_api_sort_us"]
                model_load = profile["cold_model_load_us"] if policy == "C_ML_top5" and high else 0
                values = dict(candidate_generation_us=vendor_query if vendor else selected_cost["generation_us"],
                              benchmark_us=benchmark, numerical_validation_us=validation,
                              setup_us=selected_cost["problem_setup_us"] if high else 0,
                              feature_us=feature, scorer_us=scorer, cold_model_load_us=model_load,
                              cache_miss_extra_us=key_build + profile["cache_miss_us"] - lookup)
                fixed = sum(values.values())
                per_call = lookup + row["selected_retimed_us"]
                components[policy] = fixed, per_call
                for count in REPETITIONS:
                    model_rows.append(dict(shape_id=identity[0], precision=identity[1], scenario=name,
                                           policy=policy, repetitions=count, **values,
                                           cache_lookup_per_call_us=lookup, kernel_per_call_us=row["selected_retimed_us"],
                                           benchmarked_candidates=row["realized_k"], one_time_us=fixed,
                                           total_us=fixed + count * per_call))
            for left, right in (("C_ML_top5", "B_conventional"), ("C_ML_top5", "A_vendor"),
                                ("B_conventional", "A_vendor"), ("C_ML_top5", "native_top5"),
                                ("native_top5", "A_vendor"), ("native_top5", "B_conventional")):
                a, b = components[left], components[right]
                eventual, count = crossover(*a, *b)
                first_delta = sum(a) - sum(b)
                break_even.append(dict(shape_id=identity[0], precision=identity[1], scenario=name,
                                       left=left, right=right, left_minus_right_startup_us=a[0] - b[0],
                                       left_minus_right_per_call_us=a[1] - b[1],
                                       cheaper_at_one=left if first_delta < 0 else right if first_delta > 0 else "tie",
                                       eventual_cheaper={"left": left, "right": right, "tie": "tie"}[eventual],
                                       eventual_winner_first_strict_repetition=count))
    write_csv(out / "amortization-workloads.csv", model_rows)
    write_csv(out / "break-even.csv", break_even)
    groups = defaultdict(list)
    for row in model_rows:
        for precision in ("pooled", row["precision"]):
            groups[row["scenario"], precision, row["repetitions"]].append(row)
    summary = []
    for (name, precision, repetitions), group in groups.items():
        by_shape = defaultdict(dict)
        for row in group:
            by_shape[row["shape_id"], row["precision"]][row["policy"]] = row["total_us"]
        for policy in labels.values():
            current = [r for r in group if r["policy"] == policy]
            summary.append(dict(
                scenario=name, precision=precision, repetitions=repetitions, policy=policy,
                workloads=len(current), geomean_total_us=geomean([r["total_us"] for r in current]),
                median_total_us=float(np.median([r["total_us"] for r in current])),
                cheapest_or_tied=sum(v[policy] == min(v.values()) for v in by_shape.values()),
                **{f"wins_vs_{peer}": sum(v[policy] < v[peer] for v in by_shape.values())
                   for peer in labels.values() if peer != policy}))
    write_csv(out / "amortization-summary.csv", summary)
