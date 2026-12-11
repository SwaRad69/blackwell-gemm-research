"""Profile CPU ranking paths in fresh processes and verify score equivalence."""

from time import perf_counter_ns

MODULE_START = perf_counter_ns()

import itertools
import json
import subprocess
import sys
from pathlib import Path

from phase7g import Proposal, native_order, rank_predictions, read_json, write_csv, write_json
from phase7g_cache import CacheKey, Configuration, ConfigurationCache
from phase7ml_data import FEATURE_NAMES, WIDTH
from phase7a_analysis import features

import numpy as np
import xgboost as xgb

IMPORT_END = perf_counter_ns()
VARIANTS = ("original", "contiguous", "dmatrix", "batch")
PROCESSES = 8
SWEEPS = 5


def elapsed(start, end):
    return (end - start) / 1000


def measured_features(fixture, indices, level):
    shape = fixture["cache_fields"]["dimensions"]
    device = {name: fixture[name] for name in ("sm_count", "l2_bytes")}
    start = perf_counter_ns()
    dictionaries = [{**shape, **cfg, **(features(shape, cfg, device) if level == "D" else {}),
                     "workspace": fixture["matrix"][i][13], "bf16": fixture["precision"] == "bf16"}
                    for i in indices for cfg in (fixture["configs"][i],)]
    built = perf_counter_ns()
    rows = [[record[name] for name in FEATURE_NAMES[level]] for record in dictionaries]
    boxed = perf_counter_ns()
    matrix = np.asarray(rows, dtype=np.float32)
    converted = perf_counter_ns()
    return matrix, dict(feature_dict_us=elapsed(start, built), python_rows_us=elapsed(built, boxed),
                        numpy_conversion_us=elapsed(boxed, converted), full_features_us=elapsed(start, converted))


def prepared_score(model, matrices, indices, level, variant):
    start = perf_counter_ns()
    inputs = [matrix[list(index), :WIDTH[level]] for matrix, index in zip(matrices, indices, strict=True)]
    gathered = perf_counter_ns()
    if variant == "batch":
        prepared = [np.concatenate(inputs)]
    elif variant == "contiguous":
        prepared = [np.ascontiguousarray(inputs[0])]
    elif variant == "dmatrix":
        prepared = [xgb.DMatrix(inputs[0], nthread=2)]
    else:
        prepared = inputs
    prepared_at = perf_counter_ns()
    predict = model.predict if variant == "dmatrix" else model.inplace_predict
    flat = predict(prepared[0])
    predicted = perf_counter_ns()
    scores = np.split(flat, list(itertools.accumulate(map(len, inputs)))[:-1]) if variant == "batch" else [flat]
    rankings = [rank_predictions(values) for values in scores]
    ranked = perf_counter_ns()
    return scores, rankings, dict(gather_us=elapsed(start, gathered), xgb_input_us=elapsed(gathered, prepared_at),
                                  predict_us=elapsed(prepared_at, predicted), sort_us=elapsed(predicted, ranked),
                                  score_and_sort_us=elapsed(start, ranked))


def original_top1(model, matrix, indices, level):
    return indices[np.argmax(model.inplace_predict(matrix[list(indices), :WIDTH[level]]))]


def pools(fixtures):
    return dict(limited=[tuple(f["limited"]) for f in fixtures],
                api=[tuple(range(len(f["matrix"]))) for f in fixtures])


def verify_equivalence(out, fixtures):
    matrices = [np.asarray(f["matrix"], dtype=np.float32) for f in fixtures]
    evidence = []
    for level in ("A", "D"):
        model = load_model(out, level)
        for pool, indices in pools(fixtures).items():
            expected = [matrix[list(index), :WIDTH[level]] for matrix, index in zip(matrices, indices)]
            current = [measured_features(f, index, level)[0] for f, index in zip(fixtures, indices)]
            for a, b in zip(expected, current):
                np.testing.assert_array_equal(a, b)
            scores, orders, _ = prepared_score(model, matrices, indices, level, "batch")
            n_missing = sum(int(np.count_nonzero(np.isnan(a))) for a in expected)
            n_ties = sum(len(score) - len(np.unique(score)) for score in scores)
            for fixture_index, (matrix, index) in enumerate(zip(matrices, indices)):
                original, order, _ = prepared_score(model, [matrix], [index], level, "original")
                np.testing.assert_array_equal(orders[fixture_index], order[0])
                np.testing.assert_array_equal(scores[fixture_index], original[0])
                assert index[order[0][0]] == original_top1(model, matrix, index, level)
                for variant in ("contiguous", "dmatrix"):
                    changed, reranked, _ = prepared_score(model, [matrix], [index], level, variant)
                    np.testing.assert_array_equal(changed[0], original[0])
                    np.testing.assert_array_equal(reranked[0], order[0])
            evidence.append(dict(level=level, pool=pool, workloads=len(matrices), rows=sum(map(len, expected)),
                                 missing_values=n_missing, tied_scores_beyond_first=n_ties,
                                 predictions_exact=True, rankings_exact=True))
    np.testing.assert_array_equal(rank_predictions(np.asarray([.5, 1., 1., .5, 1.])), [1, 2, 4, 0, 3])
    write_csv(out / "scorer-equivalence.csv", evidence)


def load_model(out, level):
    model = xgb.Booster(params={"device": "cpu", "nthread": 2},
                        model_file=out / f"ranker-{level}.ubj")
    if model.num_boosted_rounds() != 96:
        raise ValueError("Unexpected model size")
    return model


def cache_timings(fixture):
    fields = fixture["cache_fields"]
    cfg = fixture["cache_config"]
    cache = ConfigurationCache()
    key = CacheKey.build(**fields)
    cache.put(key, Configuration(tuple(cfg["public_tuple"]), cfg["workspace_bytes"], cfg["blob"]))
    hit = CacheKey.build(**fields)
    miss = CacheKey.build(**{**fields, "policy": "other"})
    if cache.get(hit) is None or cache.get(miss) is not None:
        raise ValueError("Unexpected cache lookup")
    functions = dict(cache_hit_us=lambda: cache.get(hit), cache_miss_us=lambda: cache.get(miss),
                     cache_key_build_us=lambda: CacheKey.build(**fields))
    batches = []
    for _ in range(20):
        batch = {}
        for label, operation in functions.items():
            start = perf_counter_ns()
            for _ in range(256):
                operation()
            batch[label] = elapsed(start, perf_counter_ns()) / 256
        batches.append(batch)
    return batches


def worker(out, level, variant, process):
    start = perf_counter_ns()
    fixtures = read_json(out / "profile-inputs.json")
    matrices = [np.asarray(f["matrix"], dtype=np.float32) for f in fixtures]
    indices = pools(fixtures)
    ready = perf_counter_ns()
    model = load_model(out, level)
    loaded = perf_counter_ns()
    if "torch" in sys.modules:
        raise ValueError("GPU framework imported in CPU profile")
    cold = process * 5 % len(fixtures)
    cold_indices = indices["api"] if variant == "batch" else [indices["api"][cold]]
    cold_matrices = matrices if variant == "batch" else [matrices[cold]]
    _, _, cold_score = prepared_score(model, cold_matrices, cold_indices, level, variant)
    warm, host, original = [], [], []
    for sweep in range(SWEEPS):
        for pool, index_rows in indices.items():
            if variant == "batch":
                _, _, timings = prepared_score(model, matrices, index_rows, level, variant)
                warm.append(dict(sweep=sweep, pool=pool, unit="batch", workloads=len(matrices),
                                 candidates=sum(map(len, index_rows)), **timings))
                continue
            for fixture, matrix, index in zip(fixtures, matrices, index_rows, strict=True):
                _, _, timings = prepared_score(model, [matrix], [index], level, variant)
                identity = dict(shape_id=fixture["shape_id"], precision=fixture["precision"])
                warm.append(dict(sweep=sweep, pool=pool, unit="workload", workloads=1,
                                 candidates=len(index), **identity, **timings))
                if variant == "original":
                    started = perf_counter_ns()
                    original_top1(model, matrix, index, level)
                    original.append(dict(sweep=sweep, pool=pool, **identity,
                                         original_top1_us=elapsed(started, perf_counter_ns())))
                    _, timing = measured_features(fixture, index, level)
                    proposals = [Proposal(tag, rank, tuple(key)) for tag, rank, key in
                                 (fixture["native_items"][i] for i in index)]
                    began = perf_counter_ns()
                    native_order(proposals)
                    host.append(dict(sweep=sweep, pool=pool, **identity, **timing,
                                     native_sort_us=elapsed(began, perf_counter_ns())))
    return dict(cold=dict(module_start_ns=MODULE_START, import_us=elapsed(MODULE_START, IMPORT_END),
                          fixture_setup_us=elapsed(start, ready), model_load_us=elapsed(ready, loaded),
                          precision=fixtures[cold]["precision"] if variant != "batch" else None,
                          shape_id=fixtures[cold]["shape_id"] if variant != "batch" else None,
                          candidates=sum(map(len, cold_indices)), workloads=len(cold_matrices), **cold_score),
                warm=warm, original=original, host=host,
                cache=cache_timings(fixtures[cold]) if variant == "original" and level == "D" else [])


def profile(out):
    fixtures = read_json(out / "profile-inputs.json")
    cold, warm, host, cache, original = [], [], [], [], []
    for variant in VARIANTS:
        print(f"Profiling CPU scorer path {variant} in fresh processes.", flush=True)
        for level in ("A", "D"):
            for number in range(PROCESSES):
                start = perf_counter_ns()
                response = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(out),
                                           level, variant, str(number)], check=True,
                                          capture_output=True, text=True, encoding="utf-8")
                result = json.loads(response.stdout)
                tags = dict(level=level, variant=variant, process=number)
                sample = result["cold"]
                startup = elapsed(start, sample.pop("module_start_ns"))
                cold.append(dict(**tags, launch_to_module_us=startup, **sample))
                for key, target in (("warm", warm), ("original", original), ("host", host), ("cache", cache)):
                    target.extend({**tags, **row} for row in result[key])
    verify_equivalence(out, fixtures)
    for name, rows in (("scorer-cold", cold), ("scorer-warm", warm), ("scorer-original-top1", original),
                       ("feature-timing", host), ("cache-timing", cache)):
        write_csv(out / f"{name}.csv", rows)
    groups = {}
    for stage, samples in (("cold_api", cold), ("warm", warm), ("original_top1", original),
                           ("host", host), ("cache", cache)):
        for row in samples:
            for metric, value in row.items():
                if metric.endswith("_us"):
                    key = stage, row["level"], row["variant"], row.get("pool", "api" if stage == "cold_api" else None), metric
                    groups.setdefault(key, []).append((row["process"], value))
                    if row.get("workloads", 1) > 1 and metric in {"gather_us", "xgb_input_us", "predict_us",
                                                                  "sort_us", "score_and_sort_us"}:
                        groups.setdefault((*key[:-1], metric + "_per_workload"), []).append(
                            (row["process"], value / row["workloads"]))
    summary = []
    for (stage, level, variant, pool, metric), samples in groups.items():
        by_process = [[value for p, value in samples if p == index] for index in range(PROCESSES)]
        values = [value for _, value in samples]
        p50, p95 = np.percentile(values, [50, 95])
        medians = [np.median(values) for values in by_process]
        summary.append(dict(stage=stage, level=level, variant=variant, pool=pool, metric=metric,
                            samples=len(samples), processes=len(by_process), median=p50, p95=p95,
                            min_process_median=min(medians), max_process_median=max(medians)))
    write_csv(out / "scorer-summary.csv", summary)
    medians = {(r["stage"], r["level"], r["variant"], r["pool"], r["metric"]): r["median"] for r in summary}
    obj = dict(features_api_us=medians["host", "D", "original", "api", "full_features_us"],
               scorer_api_us=medians["warm", "D", "contiguous", "api", "score_and_sort_us"],
               native_api_sort_us=medians["host", "D", "original", "api", "native_sort_us"],
               cold_scorer_us=medians["cold_api", "D", "contiguous", "api", "score_and_sort_us"],
               cold_model_load_us=medians["cold_api", "D", "contiguous", "api", "model_load_us"])
    for name in ("cache_hit_us", "cache_miss_us", "cache_key_build_us"):
        obj[name] = medians["cache", "D", "original", None, name]
    write_json(out / "scorer-cost-inputs.json", obj)
    return obj


if __name__ == "__main__":
    folder, feature_level, implementation, child_number = sys.argv[1:]
    print(json.dumps(worker(Path(folder), feature_level, implementation, int(child_number))))
