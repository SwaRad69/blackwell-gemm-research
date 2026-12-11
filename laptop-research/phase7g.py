"""Reproduce the locked A/D rankers and simulate CPU-only Phase 7G autotuning."""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from phase7ml import FREEZE_FILE, ROOT, digest, fit, prior_table, protocol, write_csv
from phase7ml_data import DEVELOPMENT, PILOT, PRECISIONS, WIDTH, load, splits

import numpy as np


BUDGETS = (1, 2, 3, 5, 10, 20)
RANDOM_SEEDS = tuple(range(2797, 2861))
THRESHOLDS = (1, 5, 10)
NO_NATIVE = 2**31 - 1
POLICIES = ("random", "native", "prior", "A", "D")
ARCHIVE = ROOT / "phase7ml-partial-results"
PROTOCOL = ROOT / "PHASE7G_PROTOCOL.md"
FROZEN_HASHES = {
    "raw/phase7b-manifest.json": "2d0434eb4ceb5dc67d51902e1ca8eef52ca5ec43be69613e6920fc68e1926270",
    "raw/phase7b-safety-stop.json": "bd18e1a751d6b4c2fef6cdac47e5fbe51a2fd53a60767387c9b145409bc17a06",
    "raw/phase7b-final/design.json": "7c53e22088066f2c450901ae558eec9775b8de285ff6b814491ad2ffdbd3782d",
    "phase7ml-lock.json": "4d1f52cc695e13a221ea424612713bfb7e2d20c3a8c57c1471cf7e0ba9afc251",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def frozen_files():
    paths = [*FROZEN_HASHES, "raw/phase7b-final/manifest.json", "raw/phase7b-repeat/design.json",
             "raw/phase7b-repeat/manifest.json", "raw/phase7a-pilot/contract.json",
             "raw/phase7b-development/contract.json", "raw/phase7a-pilot/progress.json",
             "raw/phase7b-development/progress.json", "phase7ml-partial-results/run.json",
             "phase7ml-partial-results/7c-baseline-selections.csv",
             "phase7ml-partial-results/7d-ablation-selections.csv"]
    return {name: digest(ROOT / name) for name in paths}


def development_data():
    frozen, archived = read_json(FREEZE_FILE), read_json(ARCHIVE / "run.json")
    if frozen != json.loads(json.dumps(protocol())) or any(archived[k] != v for k, v in frozen.items()):
        raise ValueError("Phase 7 ML protocol or runtime differs from the frozen run")
    if archived["protocol_lock_sha256"] != digest(FREEZE_FILE):
        raise ValueError("Archived run points to a different ML lock")
    manifest = {row["shape_id"]: row for row in read_json(ROOT / "raw/phase7b-manifest.json")}
    final = ROOT / "raw/phase7b-final"
    final_design = read_json(final / "design.json")
    if (digest(final / "manifest.json") != final_design["manifest_sha256"]
            or final_design["complete_manifest_sha256"] != FROZEN_HASHES["raw/phase7b-manifest.json"]):
        raise ValueError("Reserved metadata differs")
    records, inputs, case_paths = [], [], {}
    for root, previous in zip((PILOT, DEVELOPMENT), archived["datasets"], strict=True):
        shapes = read_json(root / "manifest.json")
        if any(s != manifest[s["shape_id"]] for s in shapes):
            raise ValueError("Development split or shape metadata changed")
        design = read_json(root / "design.json")
        if any(digest(ROOT / name) != sha for name, sha in design["sources"].items()):
            raise ValueError("Frozen collector source or discovery input changed")
        rows, metadata = load(root, allow_partial=root == DEVELOPMENT)
        comparable = {k: v for k, v in metadata.items() if k != "root"}
        if json.loads(json.dumps(comparable)) != {k: v for k, v in previous.items() if k != "root"}:
            raise ValueError(f"Development receipt set differs for {root.name}")
        for item in rows:
            if manifest[item.shape_id]["split"] not in ("train", "validation"):
                raise ValueError("Development shape allowlist violation")
            case_paths[item.id] = root / "cases" / ("-".join(item.id) + ".json")
        records.extend(rows)
        inputs.append({**metadata, "root": root.relative_to(ROOT).as_posix()})
    if read_json(PILOT / "contract.json") != read_json(DEVELOPMENT / "contract.json"):
        raise ValueError("Operating contracts differ")
    grouped = splits(records)
    for name, count in (("train", 79), ("validation", 23)):
        ids = sorted({w.shape_id for w in grouped[name]})
        if len(ids) != count or ids != archived[f"{name}_shape_ids"]:
            raise ValueError(f"Unexpected {name} cohort")
    return grouped["train"], grouped["validation"], inputs, case_paths, manifest


@dataclass(frozen=True)
class Proposal:
    """Only fields allowed to reach an ordering policy."""

    tag: str
    native_rank: int
    key: tuple


def proposals(item, pool):
    return tuple(Proposal(c.tag, c.native_rank, c.key) for c in (item.candidates[i] for i in pool))


def rank_predictions(scores):
    return np.argsort(-scores, kind="stable")


def native_order(items):
    return tuple(sorted(range(len(items)), key=lambda i: (items[i].native_rank, items[i].key, items[i].tag)))


def prior_order(items, precision, table, unseen):
    return tuple(sorted(range(len(items)), key=lambda i: (table.get((precision, items[i].tag), unseen),
                                                          items[i].key, items[i].tag)))


def random_order(items, seed, shape, precision):
    workload_seed = hashlib.sha256(f"{seed}/{shape}/{precision}".encode("ascii")).digest()
    indices = list(range(len(items)))
    random.Random(workload_seed).shuffle(indices)
    return tuple(indices)


def evaluate_prefix(prefix, early, retimed):
    """Select from early measurements before evaluating the selected and contained candidates."""
    selected = min(prefix, key=lambda tag: (early[tag], tag))
    return selected, retimed[selected], min(retimed[tag] for tag in prefix)


def simulate(validation, train, models):
    table, unseen = prior_table(train)
    selections, rankings = [], []
    for workload in validation:
        indices = workload.limited
        items = proposals(workload, indices)
        tags = [p.tag for p in items]
        orderings = [("native", None, native_order(items)),
                     ("prior", None, prior_order(items, workload.kind, table, unseen))]
        for level, model in models.items():
            scores = model.inplace_predict(workload.descriptors[list(indices), :WIDTH[level]])
            orderings.append((level, None, rank_predictions(scores)))
        orderings.extend(("random", seed, random_order(items, seed, *workload.id)) for seed in RANDOM_SEEDS)
        orderings.append(("full", None, range(len(items))))
        # A frozen prefix is the sole input from an ordering policy to the replay.
        tagged_orders = [(policy, seed, tuple(tags[i] for i in order)) for policy, seed, order in orderings]
        early = {workload.candidates[i].tag: workload.candidates[i].select_us for i in indices}
        retimed = {workload.candidates[i].tag: workload.candidates[i].retime_us for i in indices}
        ref_tag = min(tags, key=lambda t: (retimed[t], t))
        full_tag = min(tags, key=lambda t: (early[t], t))
        native_tag = tagged_orders[0][2][0]
        vendor = workload.candidates[workload.default]
        candidate_by_tag = {c.tag: c for c in workload.candidates}
        common = dict(shape_id=workload.shape_id, precision=workload.kind, category=workload.category,
                      pool_n=len(tags), best_retimed_tag=ref_tag, best_retimed_us=retimed[ref_tag],
                      full_early_tag=full_tag, full_early_retimed_us=retimed[full_tag],
                      first_strict_native_tag=native_tag, first_strict_native_us=retimed[native_tag],
                      exact_vendor_tag=vendor.tag, exact_vendor_us=vendor.retime_us, vendor_strict=vendor.strict,
                      native_unranked_pool=sum(p.native_rank == NO_NATIVE for p in items))
        for policy, seed, order in tagged_orders:
            rankings.append(dict(shape_id=workload.shape_id, precision=workload.kind, policy=policy,
                                 seed=seed, ordered_tags="|".join(order)))
            for requested in (None,) if policy == "full" else BUDGETS:
                prefix = order if requested is None else order[:requested]
                tag, selected, contained = evaluate_prefix(prefix, early, retimed)
                native_fallback = sum(candidate_by_tag[t].native_rank == NO_NATIVE for t in prefix)
                row = dict(**common, policy=policy, seed=seed, requested_k=requested,
                           realized_k=len(prefix), selected_tag=tag, selected_early_us=early[tag],
                           selected_retimed_us=selected, prefix_best_retimed_us=contained,
                           prefix_best_retimed_tag=min(prefix, key=lambda t: (retimed[t], t)),
                           prefix_tags="|".join(prefix), unranked_in_prefix=native_fallback,
                           ordered_native_fallback=policy == "native" and native_fallback > 0,
                           missing_early=0, missing_retimed=0, regret=selected / retimed[ref_tag] - 1,
                           regret_vs_full_early=selected / retimed[full_tag] - 1,
                           contained_regret=contained / retimed[ref_tag] - 1,
                           speedup_vendor=vendor.retime_us / selected,
                           speedup_first_strict_native=retimed[native_tag] / selected)
                for percent in THRESHOLDS:
                    qualifying = {t for t in tags if retimed[t] / retimed[ref_tag] - 1 <= percent / 100}
                    row[f"recall_at_{percent}pct"] = len(qualifying.intersection(prefix)) / len(qualifying)
                selections.append(row)
        selections.append(dict(**common, policy="exact_vendor", seed=None, requested_k=None, realized_k=0,
                               selected_tag=vendor.tag, selected_retimed_us=vendor.retime_us,
                               missing_early=0, missing_retimed=0, regret=vendor.retime_us / retimed[ref_tag] - 1,
                               regret_vs_full_early=vendor.retime_us / retimed[full_tag] - 1,
                               speedup_vendor=1.0, speedup_first_strict_native=retimed[native_tag] / vendor.retime_us))
    return selections, rankings


def verify_top1(rows):
    current = {(r["shape_id"], r["precision"], r["policy"]): r for r in rows if r["requested_k"] == 1}
    results = {}
    evidence = []
    for phase, levels, methods in (
        ("7c-baseline", ("A",), {"xgb_rank": "A", "first_strict_native": "native", "tuple_prior": "prior"}),
        ("7d-ablation", ("A", "D"), {"xgb_rank": None}),
    ):
        with (ARCHIVE / f"{phase}-selections.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["evaluation"] != "validation" or row["level"] not in levels or row["method"] not in methods:
                    continue
                policy = methods[row["method"]] or row["level"]
                found = current[row["shape_id"], row["precision"], policy]
                if row["chosen"] != found["selected_tag"] or float(row["selected_us"]) != found["selected_retimed_us"]:
                    raise ValueError(f"Top-1 reproduction mismatch for {phase} {policy}: {row['shape_id']}")
                name = f"{phase}/{policy}"
                results[name] = results.get(name, 0) + 1
                evidence.append(dict(archive=phase, policy=policy, shape_id=row["shape_id"],
                                     precision=row["precision"], tag=row["chosen"], retimed_us=row["selected_us"]))
    if len(results) != 5 or set(results.values()) != {46}:
        raise ValueError("Missing archived top-1 outcomes")
    return results, evidence


def geomean(values):
    return float(np.exp(np.mean(np.log(values))))


def metric_rows(selections):
    groups = defaultdict(list)
    for row in selections:
        for precision in ("pooled", row["precision"]):
            groups[row["policy"], row["requested_k"], precision, "all"].append(row)
            if row["vendor_strict"]:
                groups[row["policy"], row["requested_k"], precision, "vendor_strict"].append(row)
    output = []
    for (policy, budget, precision, subset), rows in groups.items():
        draws = len(RANDOM_SEEDS) if policy == "random" else 1
        row = dict(policy=policy, requested_k=budget, precision=precision, subset=subset,
                   workload_n=len(rows) // draws, random_seeds=draws if draws > 1 else None,
                   selected_measurement_coverage=np.mean([r["selected_retimed_us"] is not None for r in rows]),
                   eligible_candidate_count=sum(r["pool_n"] for r in rows) / draws,
                   benchmarked_candidates_total=sum(r["realized_k"] for r in rows) / draws,
                   realized_k_min=min(r["realized_k"] for r in rows),
                   realized_k_mean=np.mean([r["realized_k"] for r in rows]),
                   realized_k_max=max(r["realized_k"] for r in rows),
                   benchmarks_avoided=(1 - sum(r["realized_k"] for r in rows) / sum(r["pool_n"] for r in rows)
                                       if policy != "exact_vendor" else None),
                   missing_selected_early=sum(r["missing_early"] for r in rows) / draws,
                   missing_selected_retimed=sum(r["missing_retimed"] for r in rows) / draws,
                   geomean_speedup_vendor=geomean([r["speedup_vendor"] for r in rows]),
                   geomean_speedup_first_strict_native=geomean([r["speedup_first_strict_native"] for r in rows]))
        for column in ("regret", "regret_vs_full_early", "contained_regret"):
            values = [r[column] for r in rows if column in r]
            if not values:
                continue
            row.update({f"{measure}_{column}": value for measure, value in
                        zip(("median", "mean", "p95", "max"),
                            (*np.percentile(values, [50]), np.mean(values), *np.percentile(values, [95]), max(values)))})
            for t in THRESHOLDS:
                row[f"within_{t}pct_{column}"] = np.mean(np.asarray(values) <= t / 100)
        if policy != "exact_vendor":
            row.update({f"mean_recall_at_{t}pct": np.mean([r[f"recall_at_{t}pct"] for r in rows])
                        for t in THRESHOLDS})
        if policy == "native":
            row["fallback_workloads"] = sum(r["ordered_native_fallback"] for r in rows)
            row["fallback_candidates_benchmarked"] = sum(r["unranked_in_prefix"] for r in rows)
        output.append(row)
    return output


def bootstrap(selections):
    rows = defaultdict(list)
    for r in selections:
        rows[r["policy"], r["requested_k"], r["shape_id"], r["precision"]].append(r)
    ids = sorted({r["shape_id"] for r in selections})
    rng = np.random.default_rng(2797)
    draws = rng.integers(len(ids), size=(10_000, len(ids)))
    result = []
    comparisons = [(("D", k), (baseline, k)) for k in BUDGETS for baseline in ("native", "prior", "random", "A")]
    comparisons += [(("D", 5), ("full", None)), (("D", 5), ("D", 1))]

    def distribution(arm, kinds, field):
        return np.asarray([[[r[field] for r in rows[*arm, shape, kind]] for kind in kinds] for shape in ids])

    def statistics(arm, kinds, indices):
        regrets = distribution(arm, kinds, "regret")
        latency = distribution(arm, kinds, "selected_retimed_us")
        # Reduce random draws within each shape first for means and rates. The quantiles
        # still describe the seed/shape mixture, resampled by shape only.
        mean = regrets.mean(axis=(1, 2))[indices].mean(axis=1)
        rate = (regrets <= .05).mean(axis=(1, 2))[indices].mean(axis=1)
        logged = np.log(latency).mean(axis=(1, 2))[indices].mean(axis=1)
        quantiles = np.concatenate([
            np.percentile(regrets[batch].reshape(len(batch), -1), [50, 95], axis=1)
            for batch in np.array_split(indices, max(1, (len(indices) + 249) // 250))
        ], axis=1)
        return dict(median_regret=quantiles[0], mean_regret=mean, p95_regret=quantiles[1],
                    within_5pct=rate, kernel_speedup=logged)

    estimates = np.concatenate((np.arange(len(ids))[None, :], draws))
    for precision in ("pooled", *PRECISIONS):
        kinds = PRECISIONS if precision == "pooled" else (precision,)
        arms = set(arm for comparison in comparisons for arm in comparison)
        stats = {arm: statistics(arm, kinds, estimates) for arm in arms}
        for left, right in comparisons:
            for metric, left_values in stats[left].items():
                delta = left_values - stats[right][metric]
                if metric == "kernel_speedup":
                    delta = np.exp(-delta)
                low, high = np.percentile(delta[1:], [2.5, 97.5])
                result.append(dict(precision=precision, policy=left[0], k=left[1], comparator=right[0],
                                   comparator_k=right[1], metric=metric, estimate=delta[0],
                                   ci_low=low, ci_high=high, shapes=len(ids), draws=len(draws)))
        values = stats["D", 5]["within_5pct"]
        low, high = np.percentile(values[1:], [2.5, 97.5])
        result.append(dict(precision=precision, policy="D", k=5, comparator=None, comparator_k=None,
                           metric="within_5pct_absolute", estimate=values[0], ci_low=low, ci_high=high,
                           shapes=len(ids), draws=len(draws)))
    return result


def plot(output, rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 7), layout="constrained")
    axes = fig.subplots(2, 3, sharex=False)
    colors = dict(random="#757575", native="#c05a24", prior="#7771a4", A="#448994", D="#143e78")
    for column, precision in enumerate(("bf16", "fp16", "pooled")):
        cohort = [r for r in rows if r["precision"] == precision and r["subset"] == "all"]
        full = next(r for r in cohort if r["policy"] == "full")
        for row, (metric, title) in enumerate((("median_regret", "Median regret (%)"), ("p95_regret", "P95 regret (%)"))):
            ax = axes[row, column]
            for policy in POLICIES:
                values = sorted((r for r in cohort if r["policy"] == policy), key=lambda r: r["requested_k"])
                ax.plot([r["realized_k_mean"] for r in values], [100 * r[metric] for r in values],
                        color=colors[policy], label=policy, marker="o", linewidth=1.6)
            ax.axhline(100 * full[metric], linestyle="--", color="#333333", linewidth=1, label="Full early search")
            ax.grid(alpha=.22)
            if column == 0:
                ax.set_ylabel(title)
            if row == 0:
                ax.set_title(precision.upper() if precision != "pooled" else "Pooled")
            if row == 1:
                ax.set_xlabel("Mean candidates benchmarked")
    axes[0, 2].legend(frameon=False, fontsize=9)
    fig.savefig(output / "budget-regret.png", dpi=150)


def main():
    from phase7g_audit import audit, scenarios
    from phase7g_profile import profile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "phase7g-results")
    parser.add_argument("--verify-against", type=Path, help="Compare deterministic artifacts with an earlier run.")
    opts = parser.parse_args()
    protected = frozen_files()
    if any(protected[name] != value for name, value in FROZEN_HASHES.items()):
        raise ValueError("Frozen design, model lock or stop marker changed")
    if not PROTOCOL.is_file() or "torch" in sys.modules or protocol()["xgboost"]["device"] != "cpu":
        raise ValueError("Missing Phase 7G protocol or non-CPU process state")
    out = opts.output.resolve()
    if out.is_relative_to(ROOT / "raw"):
        raise ValueError("Write Phase 7G output outside archived raw roots")
    out.mkdir(parents=True)
    train, validation, inputs, cases, manifest = development_data()
    print("Verified 79 training and 23 validation shape pairs. Reproducing A and D.", flush=True)
    models = {level: fit("xgb_rank", train, level).get_booster() for level in ("A", "D")}
    for level, model in models.items():
        model.save_model(out / f"ranker-{level}.ubj")
    selections, rankings = simulate(validation, train, models)
    matched, evidence = verify_top1(selections)
    write_csv(out / "archived-top1-reproduction.csv", evidence)
    print("All archived top-1 choices reproduced. Summarizing Top-K and paired intervals.", flush=True)
    metrics = metric_rows(selections)
    write_csv(out / "topk-selections.csv", selections)
    write_csv(out / "topk-rankings.csv", rankings)
    write_csv(out / "topk-metrics.csv", metrics)
    write_csv(out / "paired-bootstrap.csv", bootstrap(selections))
    failures = [r for r in selections if r["regret"] > .10]
    write_csv(out / "topk-failures.csv", sorted(failures, key=lambda r: -r["regret"]))
    plot(out, metrics)
    print("Auditing archived proposal sources and building CPU profile inputs.", flush=True)
    costs, fixtures = audit(out, train, validation, cases, manifest, models)
    write_json(out / "profile-inputs.json", fixtures)
    if opts.verify_against:
        for name in ("archived-top1-reproduction.csv", "topk-selections.csv", "topk-rankings.csv",
                     "topk-metrics.csv", "paired-bootstrap.csv", "topk-failures.csv", "budget-regret.png",
                     "proposal-workloads.csv", "proposal-sources.csv", "source-coverage.csv",
                     "api-pool-prefixes.csv", "api-pool-summary.csv", "archived-costs.csv", "profile-inputs.json",
                     "ranker-A.ubj", "ranker-D.ubj", "cache-example.json"):
            if digest(out / name) != digest(opts.verify_against / name):
                raise ValueError(f"Deterministic reproduction differs for {name}")
        # Complete model and analysis reproduction; CPU timings are process-dependent.
        print("All deterministic artifacts reproduced byte for byte.", flush=True)
        profile_results = read_json(opts.verify_against / "scorer-cost-inputs.json")
    else:
        profile_results = profile(out)
    scenarios(out, selections, costs, profile_results, fixtures)
    if opts.verify_against:
        for name in ("amortization-workloads.csv", "amortization-summary.csv", "break-even.csv"):
            if digest(out / name) != digest(opts.verify_against / name):
                raise ValueError(f"Amortization reproduction differs for {name}")
    if frozen_files() != protected or "torch" in sys.modules:
        raise ValueError("Frozen input changed or GPU framework was imported")
    write_json(out / "run.json", dict(frozen_inputs=protected, development_inputs=inputs, archived_top1_matches=matched,
                                     protocol_sha256=digest(PROTOCOL), libraries=protocol()["packages"],
                                     seeds=RANDOM_SEEDS, capacities=BUDGETS,
                                     independently_reproduced=bool(opts.verify_against),
                                     ranker_sha256={level: digest(out / f"ranker-{level}.ubj") for level in models},
                                     scripts={name: digest(ROOT / name) for name in (
                                         "phase7g.py", "phase7g_audit.py", "phase7g_profile.py", "phase7g_cache.py",
                                         "test_phase7g.py")}))
    print(f"Phase 7G artifacts verified and saved in {out}", flush=True)


if __name__ == "__main__":
    main()
