"""Reproduce Phase 7C–7F on shape-disjoint development receipts using CPU models."""

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import sklearn
import xgboost as xgb
from sklearn.tree import DecisionTreeRegressor

from legion_power import ROOT, save
from phase7a import digest
from phase7ml_data import DEVELOPMENT, FEATURE_NAMES, PILOT, PRECISIONS, REPEAT, WIDTH, load, splits


SEEDS = (2797, 711, 827, 1687, 3571)
FEATURES = tuple(FEATURE_NAMES)
BASELINES = ("vendor_default", "first_strict_native", "fixed_priority", "tuple_prior")
MODELS = ("decision_tree", "xgb_classifier", "xgb_regression", "xgb_rank")
XGB_PARAMS = dict(n_estimators=96, max_depth=4, learning_rate=0.08, tree_method="hist",
                  min_child_weight=2, reg_lambda=4, n_jobs=2, random_state=SEEDS[0], device="cpu")
RANK_PARAMS = dict(objective="rank:ndcg", lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=5)
TREE_PARAMS = dict(max_depth=4, min_samples_leaf=10, random_state=SEEDS[0])
FREEZE_FILE = ROOT / "phase7ml-lock.json"


def early_ratios(item):
    latencies = np.asarray([item.candidates[i].select_us for i in item.limited])
    return latencies / min(latencies)


def fixed_priority(item, candidates):
    return min(candidates, key=lambda idx: item.candidates[idx].key)


def prior_table(train):
    total, count = Counter(), Counter()
    all_logs = []
    for item in train:
        logs = np.log(early_ratios(item))
        all_logs.extend(logs)
        for idx, value in zip(item.limited, logs):
            key = item.kind, item.candidates[idx].tag
            total[key] += value
            count[key] += 1
    # Five pseudo-observations at the training mean avoid overvaluing rare tuples.
    overall = float(np.mean(all_logs))
    return {key: (total[key] + 5 * overall) / (count[key] + 5) for key in count}, overall


def fixed_selector(method, train):
    if method == "vendor_default":
        return lambda item, _: item.default
    if method == "first_strict_native":
        def pick(item, candidates):
            return min(candidates, key=lambda idx: (item.candidates[idx].native_rank, item.candidates[idx].key))
        return pick
    if method == "fixed_priority":
        return fixed_priority
    table, unseen = prior_table(train)
    def pick(item, candidates):
        return min(candidates, key=lambda idx: (table.get((item.kind, item.candidates[idx].tag), unseen),
                                                item.candidates[idx].key))
    return pick


def design_matrix(train, level):
    width = WIDTH[level]
    x = np.vstack([item.descriptors[list(item.limited), :width] for item in train])
    y = np.concatenate([early_ratios(item) for item in train])
    groups = np.asarray([len(item.limited) for item in train])
    return x, y, groups


def fit(method, train, level, *, n_estimators=None, initial=None, balance_precision=False):
    x, ratios, groups = design_matrix(train, level)
    weights = np.ones(len(train), dtype=np.float64)
    if balance_precision:
        counts = Counter(item.kind for item in train)
        weights = np.asarray([len(train) / (2 * counts[item.kind]) for item in train])
    per_row = np.repeat(weights / groups, groups) * len(x) / len(groups)
    params = dict(XGB_PARAMS)
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    if method == "decision_tree":
        estimator = DecisionTreeRegressor(**TREE_PARAMS)
        estimator.fit(x, np.log(ratios), sample_weight=per_row)
    elif method == "xgb_classifier":
        estimator = xgb.XGBClassifier(**params, objective="binary:logistic")
        estimator.fit(x, (ratios <= 1.05).astype(int), sample_weight=per_row)
    elif method == "xgb_regression":
        estimator = xgb.XGBRegressor(**params, objective="reg:squarederror")
        estimator.fit(x, np.log(ratios), sample_weight=per_row, xgb_model=initial)
    elif method == "xgb_rank":
        estimator = xgb.XGBRanker(**params, **RANK_PARAMS)
        relevance = (ratios <= 1.20).astype(int) + (ratios <= 1.05) + (ratios <= 1.01)
        estimator.fit(x, relevance, group=groups, sample_weight=weights)
    else:
        raise ValueError(method)
    return estimator


def model_selector(method, model, level):
    width = WIDTH[level]
    predict = model.predict if method == "decision_tree" else model.get_booster().inplace_predict
    best = np.argmin if method in {"decision_tree", "xgb_regression"} else np.argmax

    def pick(item, candidates):
        return candidates[best(predict(item.descriptors[list(candidates), :width]))]

    return pick


def grouped_folds(train, seed=SEEDS[0], n=5):
    shapes = {}
    for item in train:
        shapes[item.shape_id] = item.category
    by_category = defaultdict(list)
    for shape_id, category in sorted(shapes.items()):
        by_category[category].append(shape_id)
    n = min(n, len(shapes))
    rng = random.Random(seed)
    assignments = [set() for _ in range(n)]
    position = 0
    for category in sorted(by_category):
        ids = by_category[category]
        rng.shuffle(ids)
        for shape_id in ids:
            assignments[position % n].add(shape_id)
            position += 1
    for ids in assignments:
        yield ([item for item in train if item.shape_id not in ids],
               [item for item in train if item.shape_id in ids])


def nested_shapes(train, seed, budgets):
    ids = sorted({item.shape_id for item in train})
    random.Random(seed).shuffle(ids)
    for budget in sorted({min(budget, len(ids)) for budget in budgets}):
        selected = set(ids[:budget])
        yield budget, [item for item in train if item.shape_id in selected]


def evaluation(item, chosen, overhead_us=None, api=None):
    valid = [item.candidates[idx] for idx in item.limited]
    early_best = min(valid, key=lambda c: (c.select_us, c.tag))
    best = min(valid, key=lambda c: (c.retime_us, c.tag))
    default = item.candidates[item.default]
    selected = chosen.retime_us if chosen else None
    return dict(
        shape_id=item.shape_id, precision=item.kind, split=item.split, category=item.category,
        session=item.session, strict_pool_n=len(valid), total_api_eligible=item.api_count,
        total_proposals=item.catalog_count, chosen=chosen.tag if chosen else None,
        selected_strict=chosen.strict if chosen else None, pool_status=chosen.status if chosen else "absent",
        native_rank=chosen.native_rank if chosen and chosen.native_rank < 2**31 - 1 else None,
        best_retimed_tag=best.tag, best_retime_us=best.retime_us, early_best_tag=early_best.tag,
        early_best_retime_us=early_best.retime_us, early_pick_agrees=(best.tag == early_best.tag),
        selected_us=selected, vendor_us=default.retime_us, vendor_strict=default.strict,
        regret=(selected / best.retime_us - 1) if selected is not None else None,
        regret_vs_early_pick=(selected / early_best.retime_us - 1) if selected is not None else None,
        speedup=(default.retime_us / selected) if selected is not None else None,
        overhead_us=overhead_us,
        cold_latency_us=(selected + overhead_us) if selected is not None and overhead_us is not None else None,
        api_only_pick=api.tag if api else None, api_only_status=api.status if api else None,
        api_only_cohort=api.cohort if api else None,
    )


def score(selector, evaluation_set, meta, *, collect_overhead=False, check_api=False):
    rows = []
    for item in evaluation_set:
        choice = selector(item, item.limited)
        overhead = None
        if collect_overhead:
            samples = []
            for _ in range(5):
                start = perf_counter_ns()
                selector(item, item.limited)
                samples.append((perf_counter_ns() - start) / 1000)
            overhead = median(samples)
        alternative = None
        if check_api:
            checked = tuple(i for i, c in enumerate(item.candidates) if c.strict)
            alternative = item.candidates[selector(item, checked)]
        rows.append({**meta, **evaluation(item, item.candidates[choice], overhead, alternative)})
    return rows


def eligible_winner(item):
    return min((item.candidates[i] for i in item.limited), key=lambda c: (c.select_us, c.tag))


def geomean(values):
    return math.exp(float(np.mean(np.log(values)))) if values else None


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def metrics(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        group = tuple(row[k] for k in keys)
        for label in ("all", row["precision"]):
            groups[(*group, label)].append(row)
    results = []
    for group, members in groups.items():
        observed = [r for r in members if r["regret"] is not None]
        strict = [r for r in observed if r["selected_strict"]]
        regrets = [r["regret"] for r in observed]
        overheads = [r["overhead_us"] for r in observed if r["overhead_us"] is not None]
        with_api = [r for r in members if r["api_only_status"]]
        transfer_penalties = [r["target_only_penalty"] for r in observed if "target_only_penalty" in r]
        results.append({
            **dict(zip((*keys, "precision"), group)),
            "n_shapes": len({r["shape_id"] for r in members}), "n_workloads": len(members),
            "n_scored": len(observed), "coverage": len(observed) / len(members),
            "strict_coverage": len(strict) / len(members),
            "median_regret": percentile(regrets, 50), "p95_regret": percentile(regrets, 95),
            "max_regret": max(regrets, default=None),
            "median_strict_regret": percentile([r["regret"] for r in strict], 50),
            "p95_strict_regret": percentile([r["regret"] for r in strict], 95),
            "median_regret_vs_early_pick": percentile([r["regret_vs_early_pick"] for r in observed], 50),
            "geomean_speedup_vendor": geomean([r["speedup"] for r in observed]),
            "geomean_speedup_strict_vendor": geomean([r["speedup"] for r in strict if r["vendor_strict"]]),
            "within_5pct": sum(r <= 0.05 for r in regrets) / len(regrets) if regrets else None,
            "within_5pct_all": sum(r <= 0.05 for r in regrets) / len(members),
            "median_overhead_us": percentile(overheads, 50), "p95_overhead_us": percentile(overheads, 95),
            "geomean_speedup_with_scoring": geomean([r["vendor_us"] / r["cold_latency_us"]
                                                     for r in observed if r["cold_latency_us"] is not None]),
            "api_pool_coverage": (sum(r["api_only_status"] == "measured" for r in with_api) / len(with_api)
                                  if with_api else None),
            "api_pool_unvalidated": sum(r["api_only_status"] == "checked" for r in with_api),
            "api_pool_rejected": sum(r["api_only_status"] == "rejected" for r in with_api),
            "chosen_without_native_rank": sum(r["native_rank"] is None for r in observed),
            "median_penalty_vs_target_only": percentile(transfer_penalties, 50),
            "p95_penalty_vs_target_only": percentile(transfer_penalties, 95),
            "max_penalty_vs_target_only": max(transfer_penalties, default=None),
        })
    return results


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tables(output, suffix, rows, keys):
    write_csv(output / f"{suffix}-selections.csv", rows)
    summary = metrics(rows, keys)
    write_csv(output / f"{suffix}-metrics.csv", summary)
    return summary


def baselines(train, validation, output):
    rows = []
    experiments = [
        ("group_cv", fold, fit_rows, test_rows)
        for fold, (fit_rows, test_rows) in enumerate(grouped_folds(train), 1)
    ]
    experiments.append(("validation", None, train, validation))
    for evaluation_name, fold, fit_rows, test_rows in experiments:
        for method in (*BASELINES, *MODELS):
            if method in BASELINES:
                selector = fixed_selector(method, fit_rows)
            else:
                model = fit(method, fit_rows, "A")
                selector = model_selector(method, model, "A")
            meta = dict(evaluation=evaluation_name, method=method, level="A", fold=fold)
            rows.extend(score(selector, test_rows, meta, collect_overhead=True,
                              check_api=evaluation_name == "validation"))
    tables(output, "7c-baseline", rows, ("evaluation", "method", "level"))
    failures = sorted((r for r in rows if r["regret"] >= 0.20),
                      key=lambda r: (-r["regret"], r["method"], r["shape_id"]))
    write_csv(output / "7c-failures.csv", failures)


def ablation(train, validation, repeat, output):
    rows = []
    for level in FEATURES:
        for method in ("xgb_regression", "xgb_rank"):
            for fold, (fit_rows, test_rows) in enumerate(grouped_folds(train), 1):
                model = fit(method, fit_rows, level)
                meta = dict(evaluation="group_cv", method=method, level=level, fold=fold)
                rows.extend(score(model_selector(method, model, level), test_rows, meta))
            model = fit(method, train, level)
            selector = model_selector(method, model, level)
            meta = dict(evaluation="validation", method=method, level=level, fold=None)
            rows.extend(score(selector, validation, meta, collect_overhead=True, check_api=True))
            # Fix the original selections before consulting the independent session.
            indexed = {item.id: item for item in repeat}
            for item in validation:
                peer = indexed.get(item.id)
                if peer is None:
                    continue
                choice = item.candidates[selector(item, item.limited)]
                match, counterpart_status = direct_choice(peer, choice)
                rows.append({**meta, "evaluation": "independent_validation_repeat",
                             **evaluation(peer, match), "original_choice": choice.tag,
                             "counterpart_status": counterpart_status,
                             "same_inputs": item.input_sha256 == peer.input_sha256})
    tables(output, "7d-ablation", rows, ("evaluation", "method", "level"))


def learning(train, validation, output):
    rows, subsets = [], []
    max_shapes = len({item.shape_id for item in train})
    for seed in SEEDS:
        for budget, sample in nested_shapes(train, seed, (10, 25, 50, 100, max_shapes)):
            shape_ids = sorted({item.shape_id for item in sample})
            slots = sum(len(item.limited) + (not item.candidates[item.default].strict) for item in sample)
            subsets.append(dict(seed=seed, budget=budget, measured_pairs=slots, shape_ids=shape_ids))
            for level in ("A", "D"):
                method = "xgb_rank"
                model = fit(method, sample, level)
                rows.extend(score(model_selector(method, model, level), validation,
                                  dict(seed=seed, budget=budget, measured_pairs=slots, method=method, level=level)))
            rows.extend(score(fixed_selector("tuple_prior", sample), validation,
                              dict(seed=seed, budget=budget, measured_pairs=slots, method="tuple_prior", level="A")))
    save(output / "7e-subsets.json", subsets)
    summary = tables(output, "7e-learning", rows, ("seed", "budget", "measured_pairs", "method", "level"))
    learning_plot(output, summary)


def learning_plot(output, summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    labels = {("xgb_rank", "A"): "Structural ranker",
              ("xgb_rank", "D"): "Hardware-aware ranker",
              ("tuple_prior", "A"): "Static tuple prior"}
    for ax, metric, title in zip(axes, ("median_regret", "p95_regret"), ("Median regret", "95th percentile regret")):
        for (method, level), label in labels.items():
            points = defaultdict(list)
            for row in summary:
                if row["method"] == method and row["level"] == level and row["precision"] == "all":
                    points[row["budget"]].append(100 * row[metric])
            sizes = sorted(points)
            ax.plot(sizes, [median(points[n]) for n in sizes], marker="o", label=label)
            ax.fill_between(sizes, [min(points[n]) for n in sizes], [max(points[n]) for n in sizes], alpha=0.14)
        ax.set(xlabel="Training shapes (both precisions)", ylabel="Latency regret (%)", title=title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Fixed validation workloads · median and range across five subset seeds")
    fig.savefig(output / "7e-learning-curves.png", dpi=160)
    plt.close(fig)


def direct_choice(target, source_choice):
    """Only in-pool matches have comparable target regret. Missing time stays unknown."""
    match = next((c for c in target.candidates if c.tag == source_choice.tag), None)
    status = target.proposal_status.get(source_choice.tag, "unproposed")
    if status == "measured" and match and match.cohort == "limited" and match.strict:
        return match, status
    return None, "measured_outside_limited" if status == "measured" else status


def transfer(train, validation, output):
    rows, subsets, direct_rows = [], [], []
    max_shapes = len({item.shape_id for item in train})
    by_id = {item.id: item for item in validation}
    method = "xgb_regression"
    for source_kind, target_kind in (PRECISIONS, tuple(reversed(PRECISIONS))):
        direction = source_kind + "_to_" + target_kind
        source = [item for item in train if item.kind == source_kind]
        target = [item for item in train if item.kind == target_kind]
        target_validation = [item for item in validation if item.kind == target_kind]
        source_model = fit(method, source, "D", n_estimators=64)
        model_pick = model_selector(method, source_model, "D")
        for seed in SEEDS:
            for budget, sample in nested_shapes(target, seed, (10, 25, 50, 100, max_shapes)):
                measured_pairs = sum(len(item.limited) + (not item.candidates[item.default].strict) for item in sample)
                meta = dict(direction=direction, seed=seed, budget=budget, level="D", measured_pairs=measured_pairs)
                subsets.append({**meta, "shape_ids": sorted({i.shape_id for i in sample})})
                trained = {
                    "target_only": fit(method, sample, "D"),
                    "joint": fit(method, [*source, *sample], "D", balance_precision=True),
                    "source_pretrained": fit(method, sample, "D", n_estimators=32, initial=source_model.get_booster()),
                }
                baseline = {}
                for label, model in trained.items():
                    selected = score(model_selector(method, model, "D"), target_validation, {**meta, "method": label})
                    if label == "target_only":
                        baseline = {r["shape_id"]: r["selected_us"] for r in selected}
                    for row in selected:
                        row["target_only_penalty"] = row["selected_us"] / baseline[row["shape_id"]] - 1
                    rows.extend(selected)
        # Zero-target-training controls are independent of subset seed and budget.
        rows.extend(score(fixed_selector("first_strict_native", []), target_validation,
                          dict(direction=direction, seed=None, budget=0, level="D", measured_pairs=0,
                               method="zero_target_static")))
        for item in target_validation:
            source_peer = by_id[item.shape_id, source_kind]
            choices = {
                "direct_source_model": source_peer.candidates[model_pick(source_peer, source_peer.limited)],
                "direct_source_measured": eligible_winner(source_peer),
            }
            for label, source_choice in choices.items():
                match, status = direct_choice(item, source_choice)
                record = evaluation(item, match)
                direct_rows.append(dict(direction=direction, seed=None, budget=0, level="D", measured_pairs=0,
                                        method=label, **record, source_choice=source_choice.tag,
                                        counterpart_status=status,
                                        counterpart_api_valid=status in {"measured", "measured_outside_limited",
                                                                         "checked", "rejected"},
                                        matched_penalty_vs_early_target=record["regret_vs_early_pick"]))
    save(output / "7f-subsets.json", subsets)
    tables(output, "7f-transfer", [*rows, *direct_rows],
           ("direction", "seed", "budget", "measured_pairs", "method", "level"))
    summary = []
    for direction in sorted({r["direction"] for r in direct_rows}):
        for method in ("direct_source_model", "direct_source_measured"):
            group = [r for r in direct_rows if r["direction"] == direction and r["method"] == method]
            paired = [r["matched_penalty_vs_early_target"] for r in group if r["selected_us"] is not None]
            counts = Counter(r["counterpart_status"] for r in group)
            summary.append(dict(direction=direction, method=method, workload_count=len(group),
                                api_valid=sum(row["counterpart_api_valid"] for row in group),
                                measured_limited=counts["measured"], checked_unmeasured=counts["checked"],
                                measured_outside_limited=counts["measured_outside_limited"],
                                validation_rejected=counts["rejected"], unproposed=counts["unproposed"],
                                incompatible_or_workspace=sum(counts[k] for k in
                                    ("AlgoCheck", "AlgoInit", "ConfigSet", "readback_mismatch", "workspace")),
                                median_penalty=percentile(paired, 50), p95_penalty=percentile(paired, 95),
                                worst_penalty=max(paired, default=None)))
    write_csv(output / "7f-direct-compatibility.csv", summary)


def protocol():
    folder = Path(__file__).resolve().parent
    return dict(
        sources={name: digest(folder / name) for name in ("phase7ml.py", "phase7ml_data.py", "phase7a_analysis.py")},
        feature_names=FEATURE_NAMES, model_methods=MODELS, baselines=BASELINES,
        xgboost=XGB_PARAMS, rank=RANK_PARAMS, decision_tree=TREE_PARAMS, seeds=SEEDS, folds=5,
        relevance_thresholds=(1.20, 1.05, 1.01), classifier_threshold=1.05,
        shape_budgets=(10, 25, 50, 100, "all"),
        train_rounds=(1, 2, 3), evaluation_rounds=(4, 5),
        transfer=dict(level="D", method="xgb_regression", source_trees=64, target_trees=32,
                      joint_precision_total_weights="equal",
                      direct_source_measured="Early-round winner on the same validation shape in source precision",
                      direct_source_model="Source-trained scorer on the same validation shape's measured source shortlist"),
        limits=dict(primary="Shared numerically validated strict limited pool; exact vendor may be ineligible",
                    first_strict_native="Lowest available native rank on the scoring pool, fixed priority fallback",
                    checked_pool="Independent coverage probe on the full strict API-checked proposal pool",
                    overhead="Warm in-process scoring plus matrix selection with prepared descriptors"),
        packages=dict(python=sys.version, numpy=np.__version__, sklearn=sklearn.__version__, xgboost=xgb.__version__,
                      xgboost_distribution=xgboost_distribution()),
    )


def xgboost_distribution():
    for name in ("xgboost-cpu", "xgboost"):
        try:
            return f"{name}=={version(name)}"
        except PackageNotFoundError:
            continue
    return "unknown"


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--freeze", action="store_true", help="Write protocol lock without opening case data.")
    args.add_argument("--development", type=Path, default=DEVELOPMENT)
    args.add_argument("--repeat", type=Path, default=REPEAT)
    args.add_argument("--output", type=Path, default=ROOT / "phase7ml-results")
    args.add_argument("--allow-partial", action="store_true", help="Use only complete, restored precision pairs.")
    args.add_argument("--pilot-only", action="store_true", help="Run the declared Phase 7A development fallback.")
    args.add_argument("--pilot-training-smoke", action="store_true", help="Exercise code on pilot training shapes only.")
    args.add_argument("--phases", nargs="+", choices=("C", "D", "E", "F"), default=["C", "D", "E", "F"])
    options = args.parse_args()
    config = protocol()
    config_serialized = json.loads(json.dumps(config))
    if options.freeze:
        if FREEZE_FILE.exists() and json.loads(FREEZE_FILE.read_text(encoding="utf-8")) != config_serialized:
            raise ValueError("Protocol already frozen with a different configuration. Preserve the old lock before revision.")
        save(FREEZE_FILE, config)
        print(f"Frozen protocol without loading case receipts at {FREEZE_FILE}", flush=True)
        return
    smoke = options.pilot_training_smoke
    if not smoke:
        frozen = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
        if frozen != config_serialized:
            raise ValueError("The protocol no longer matches phase7ml-lock.json")
    pilot, pilot_meta = load(PILOT, allowed_splits=("train",) if smoke else ("train", "validation"))
    workloads = list(pilot)
    data = [pilot_meta]
    repeat = []
    repeat_meta = None
    if not (options.pilot_only or smoke):
        development, dev_meta = load(options.development, options.allow_partial)
        if dev_meta["device"] != pilot_meta["device"]:
            raise ValueError("Pilot and expansion operating contracts differ")
        workloads.extend(development)
        data.append(dev_meta)
        if options.repeat.exists() and (options.repeat / "contract.json").exists():
            repeat, repeat_meta = load(options.repeat, options.allow_partial)
            if repeat_meta["device"] != pilot_meta["device"]:
                raise ValueError("Repeat operating contract differs")
    by_split = splits(workloads)
    train, validation = by_split["train"], by_split["validation"]
    if smoke:
        train, validation = next(grouped_folds(train))
    output = options.output
    if output == ROOT / "phase7ml-results" and (smoke or options.pilot_only or options.allow_partial):
        raise ValueError("Use a distinct --output directory for smoke, pilot-only or partial runs")
    output.mkdir(parents=True, exist_ok=True)
    train_shapes = sorted({i.shape_id for i in train})
    val_shapes = sorted({i.shape_id for i in validation})
    if not train_shapes or not val_shapes or set(train_shapes) & set(val_shapes):
        raise ValueError("Training and validation must be nonempty and shape-disjoint")
    meta = dict(**config, datasets=data, repeat=repeat_meta, phases=options.phases, train_shape_ids=train_shapes,
                validation_shape_ids=val_shapes, pilot_training_smoke=smoke, pilot_only=options.pilot_only,
                allow_partial=options.allow_partial, protocol_lock_sha256=None if smoke else digest(FREEZE_FILE))
    run_file = output / "run.json"
    if run_file.exists() and json.loads(run_file.read_text(encoding="utf-8")) != json.loads(json.dumps(meta)):
        raise ValueError(f"Different run already existed in {output}. Select a new output directory.")
    save(run_file, meta)
    print(f"{len(train_shapes)} training shapes, {len(val_shapes)} validation shapes, "
          f"{len(repeat)} independent repeat workloads", flush=True)
    for phase in options.phases:
        start = perf_counter_ns()
        if phase == "C":
            baselines(train, validation, output)
        elif phase == "D":
            ablation(train, validation, repeat, output)
        elif phase == "E":
            learning(train, validation, output)
        elif phase == "F":
            transfer(train, validation, output)
        print(f"Phase 7{phase} tables written in {(perf_counter_ns() - start) / 1e9:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
