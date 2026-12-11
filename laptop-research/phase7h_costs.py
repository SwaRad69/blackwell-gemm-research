"""Archived-cost sensitivity and maximum affordable restricted generation."""

import statistics
from collections import defaultdict

from phase7g import geomean
from phase7h import G, csv_rows, groups, read_json, write_csv, write_json


POLICIES = {
    "vendor": None,
    "native_only_top5": ("native", "native", 5),
    "full_empirical": ("all", "full", None),
    "all_D_top5": ("all", "D", 5),
    "restricted_D_top5": ("native+peer", "D", 5),
    "restricted_native_top5": ("native+peer", "native", 5),
    "all_native_top5": ("all", "native", 5),
}
REPETITIONS = (1, 10, 100, 1000, 10000, 100000)
FRACTIONS = (.01, .10, .50)
# Post-first structural misses, novel inputs among structural hits, validation multiplier, setup option.
SCENARIOS = {
    "optimistic_no_validation": (0, 0, 0, False),
    "base_reuse": (0, 0, 1, False),
    "imperfect_reuse": (1, 10, 1, False),
    "stress_reuse": (10, 100, 4, False),
    "archived_setup": (0, 0, 1, True),
}


def access_counts(repetitions, miss_percent, novel_percent):
    misses = 1 + ((repetitions-1)*miss_percent + 99)//100
    hits = repetitions-misses
    novel = (hits*novel_percent + 99)//100
    return misses, hits-novel, novel


def affordable_generation(comparator_us, restricted_zero_us, misses):
    return (comparator_us-restricted_zero_us)/misses


def startup(policy, picked, costs, g_timing):
    tag, retimed_us, prefix = picked
    empirical = policy != "vendor"
    selected = costs[tag]
    candidates = [costs[c] for c in prefix]
    return dict(has_selection=True, selected_tag=tag, benchmarked_candidates=len(prefix), kernel_us=retimed_us,
                archive_full_generation_us=selected["generation_us"],
                feature_per_miss_us=g_timing["features_api_us"] if "_D_" in policy else 0.,
                scorer_per_miss_us=g_timing["scorer_api_us"] if "_D_" in policy else
                g_timing["native_api_sort_us"] if empirical and "native" in policy else 0.,
                benchmark_per_miss_us=sum(c["benchmark_wall_us"]+c["graph_setup_allocated_us"] for c in candidates),
                validation_per_miss_base_us=(sum(c["validation_allocated_us"] for c in candidates) if empirical else
                                             selected["validation_allocated_us"]),
                validation_per_novel_base_us=selected["validation_allocated_us"],
                setup_reference_us=selected["problem_setup_us"])


def generation(policy, base, fraction):
    if policy == "vendor":
        return 100.
    if policy in ("restricted_D_top5", "restricted_native_top5", "native_only_top5"):
        return fraction * base["archive_full_generation_us"]
    return base["archive_full_generation_us"]


def cost_at(base, policy, fraction, scenario, repetitions, timing):
    miss_percent, novel_percent, validation_multiplier, include_setup = SCENARIOS[scenario]
    misses, validated, novel = access_counts(repetitions, miss_percent, novel_percent)
    validate = validation_multiplier * (misses*base["validation_per_miss_base_us"] +
                                         novel*base["validation_per_novel_base_us"])
    components = dict(
        generation_us=misses*generation(policy, base, fraction),
        feature_us=misses*base["feature_per_miss_us"], scorer_us=misses*base["scorer_per_miss_us"],
        validation_us=validate, benchmark_us=misses*base["benchmark_per_miss_us"],
        setup_reference_us=(misses+novel)*base["setup_reference_us"] if include_setup else 0.,
        key_build_us=misses*timing["H_key_build"],
        lookup_us=(misses*timing["H_prepared_miss"] + validated*timing["H_prepared_exact"] +
                   novel*timing["H_prepared_unverified"]),
        gemm_us=repetitions*base["kernel_us"])
    return dict(**components, total_us=sum(components.values()), structural_misses=misses,
                validated_hits=validated, unverified_hits=novel)


def marginal(base, policy, fraction, scenario):
    misses_pct, novel_pct, scale, setup = SCENARIOS[scenario]
    misses, novel = misses_pct/100, (1-misses_pct/100)*novel_pct/100
    return (base["kernel_us"] + misses * (
        generation(policy, base, fraction) + base["feature_per_miss_us"] + base["scorer_per_miss_us"] +
        base["benchmark_per_miss_us"] + scale*base["validation_per_miss_base_us"]) +
        novel*scale*base["validation_per_novel_base_us"] +
        ((misses+novel)*base["setup_reference_us"] if setup else 0))


def amortization(out, selections, timing):
    selected = {(r["shape_id"], r["precision"], r["source"], r["ordering"], r["requested_k"]): r
                for r in selections}
    archived = defaultdict(dict)
    for row in csv_rows(G / "archived-costs.csv"):
        identity = row.pop("shape_id"), row.pop("precision")
        tag = row.pop("tag")
        archived[identity][tag] = {k: float(v) for k, v in row.items()}
    vendor = {(r["shape_id"], r["precision"]): (r["selected_tag"], float(r["selected_retimed_us"]), ())
              for r in csv_rows(G / "topk-selections.csv") if r["policy"] == "exact_vendor"}
    g_timing = read_json(G / "scorer-cost-inputs.json")
    rows, bounds, startup_rows = [], [], []
    for identity, costs in sorted(archived.items()):
        common = dict(shape_id=identity[0], precision=identity[1])
        bases = {}
        for policy, arm in POLICIES.items():
            if arm is None:
                picked = vendor[identity]
            else:
                row = selected[*identity, *arm]
                picked = (row["selected"], row["retimed_us"], row["prefix"].split("|")) if row["selected"] else None
            bases[policy] = startup(policy, picked, costs, g_timing) if picked is not None else dict(has_selection=False)
            startup_rows.append(dict(**common, policy=policy, **bases[policy]))
        for scenario in SCENARIOS:
            for fraction in FRACTIONS:
                for repetitions in REPETITIONS:
                    condition = dict(scenario=scenario, generation_fraction=fraction, repetitions=repetitions)
                    by_policy = {}
                    for policy, base in bases.items():
                        if not base["has_selection"]:
                            rows.append(dict(**common, **condition, policy=policy, has_selection=False))
                            continue
                        costs_now = cost_at(base, policy, fraction, scenario, repetitions, timing)
                        by_policy[policy] = costs_now
                        rows.append(dict(**common, **condition, policy=policy, has_selection=True,
                                         kernel_per_call_us=base["kernel_us"], **costs_now))
                    restricted = "restricted_D_top5"
                    for comparator in (p for p in POLICIES if p != restricted):
                        keys = dict(**common, **condition, comparator=comparator)
                        if restricted not in by_policy or comparator not in by_policy:
                            bounds.append(dict(**keys, available=False))
                            continue
                        own, peer = by_policy[restricted], by_policy[comparator]
                        delta_kernel = bases[restricted]["kernel_us"] - bases[comparator]["kernel_us"]
                        zero = own["total_us"] - own["generation_us"]
                        shared = comparator == "restricted_native_top5"
                        headroom = (peer["total_us"] - peer["generation_us"] - zero) if shared else peer["total_us"] - zero
                        cap = None if shared else affordable_generation(peer["total_us"], zero, own["structural_misses"])
                        bounds.append(dict(
                            **keys, available=True, shared_generator=shared, structural_misses=own["structural_misses"],
                            max_affordable_generation_us=cap, non_generation_headroom_us=headroom,
                            zero_generation_feasible=headroom >= 0, restricted_kernel_slower=delta_kernel > 0,
                            delta_kernel_us=delta_kernel,
                            long_run_delta_us_per_call=(marginal(bases[restricted], restricted, fraction, scenario)
                                                        - marginal(bases[comparator], comparator, fraction, scenario)),
                            actual_assumed_generation_us=own["generation_us"]/own["structural_misses"],
                            restricted_wins=own["total_us"] < peer["total_us"],
                            total_cost_difference_us=own["total_us"]-peer["total_us"]))
    write_csv(out / "cost-components.csv", startup_rows)
    write_csv(out / "amortization-workloads.csv", rows)
    write_csv(out / "affordable-generation.csv", bounds)
    totals, bound_summary = [], []
    for keys, group in groups(rows, ("scenario", "generation_fraction", "repetitions", "policy")):
        present = [r["total_us"] for r in group if r["has_selection"]]
        totals.append(dict(**keys, workloads=len(group), modeled=len(present),
                           geomean_total_us=geomean(present) if present else None,
                           median_total_us=statistics.median(present) if present else None))
    for keys, group in groups(bounds, ("scenario", "generation_fraction", "repetitions", "comparator")):
        present = [r for r in group if r["available"]]
        limits = [r["max_affordable_generation_us"] for r in present if r["max_affordable_generation_us"] is not None]
        feasible = [v for v in limits if v >= 0]
        bound_summary.append(dict(
            **keys, workloads=len(group), modeled=len(present),
            feasible_zero_generation=sum(r["zero_generation_feasible"] for r in present),
            slower_kernel=sum(r["restricted_kernel_slower"] for r in present),
            restricted_wins=sum(r["restricted_wins"] for r in present),
            unfavorable_long_run_marginal=sum(r["long_run_delta_us_per_call"] > 0 for r in present),
            median_signed_limit_us=statistics.median(limits) if limits else None,
            median_nonnegative_limit_us=statistics.median(feasible) if feasible else None,
            min_signed_limit_us=min(limits, default=None), max_signed_limit_us=max(limits, default=None)))
    write_csv(out / "amortization-summary.csv", totals)
    write_csv(out / "affordable-generation-summary.csv", bound_summary)
    write_json(out / "cost-assumptions.json", dict(
        repetitions=REPETITIONS, restricted_generation_fractions=FRACTIONS, validation_and_reuse=SCENARIOS,
        reused_phase7g_cpu_us=g_timing, phase7h_cache_us=timing,
        vendor_query_us=100., costs_apply_to_measured_shortlist_only=True))
