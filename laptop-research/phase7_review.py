"""Paired uncertainty and scorer amortization for Phase 7 development results."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from legion_power import ROOT
from phase7a_analysis import write_table


METHODS = ("first_strict_native", "fixed_priority", "tuple_prior", "decision_tree",
           "xgb_classifier", "xgb_regression", "xgb_rank")
PRECISIONS = ("fp16", "bf16")
BOOTSTRAPS = 4000
SEED = 70506


def read_validation(file):
    results = defaultdict(dict)
    with file.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["evaluation"] != "validation":
                continue
            if row["split"] != "validation" or row["precision"] not in PRECISIONS:
                raise ValueError("Paired review requires frozen validation shapes only")
            method = row["method"], row["level"]
            workload = row["shape_id"], row["precision"]
            if workload in results[method]:
                raise ValueError(f"Duplicate result for {method} on {workload}")
            results[method][workload] = row
    return results


def paired(control, treatment, limit_pct=95):
    if control.keys() != treatment.keys() or not control:
        raise ValueError("Paired review requires equivalent validation workloads")
    shapes = sorted({shape for shape, _ in control})
    keys = [(shape, kind) for shape in shapes for kind in PRECISIONS]
    if set(keys) != control.keys():
        raise ValueError("Paired review requires both precisions of every shape")
    columns = ("regret", "selected_us", "overhead_us")
    n = len(shapes)
    a, b = [np.asarray([[float(rows[k][c]) for c in columns] for k in keys]).reshape(n, 2, 3)
            for rows in (control, treatment)]
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a[:, :, 1] <= 0).any() or (b[:, :, 1] <= 0).any():
        raise ValueError("Paired review requires finite measured selections and overhead")

    draws = np.random.default_rng(SEED).integers(0, n, size=(BOOTSTRAPS, n))
    a_regret, b_regret = a[:, :, 0], b[:, :, 0]
    a_latency, b_latency = a[:, :, 1], b[:, :, 1]
    log_speed = np.log(a_latency / b_latency)
    delta_median = np.median(b_regret[draws], axis=(1, 2)) - np.median(a_regret[draws], axis=(1, 2))
    delta_p95 = np.percentile(b_regret[draws], 95, axis=(1, 2)) - np.percentile(a_regret[draws], 95, axis=(1, 2))
    speed = np.exp(log_speed[draws].mean(axis=(1, 2)))
    q = ((100 - limit_pct) / 2, 100 - (100 - limit_pct) / 2)
    m_lo, m_hi = 100 * np.percentile(delta_median, q)
    p_lo, p_hi = 100 * np.percentile(delta_p95, q)
    s_lo, s_hi = np.percentile(speed, q)

    savings = a_latency - b_latency
    has_savings = savings > 0
    # Charge the treatment's entire observed scorer time once and credit the
    # control zero host cost. Construction and checking costs are separate.
    calls = np.ceil(b[:, :, 2][has_savings] / savings[has_savings]).clip(min=1)
    return dict(shapes=n, workloads=len(keys),
                median_regret_delta_pp=100 * (np.median(b_regret) - np.median(a_regret)),
                median_delta_lo_pp=m_lo, median_delta_hi_pp=m_hi,
                p95_regret_delta_pp=100 * (np.percentile(b_regret, 95) - np.percentile(a_regret, 95)),
                p95_delta_lo_pp=p_lo, p95_delta_hi_pp=p_hi,
                geomean_speedup=math.exp(log_speed.mean()), speedup_lo=s_lo, speedup_hi=s_hi,
                faster_workloads=int(has_savings.sum()),
                faster_after_full_scorer_in_one_call=int((savings > b[:, :, 2]).sum()),
                median_calls_to_cover_scorer=float(np.median(calls)) if calls.size else None,
                p95_calls_to_cover_scorer=float(np.percentile(calls, 95)) if calls.size else None)


def review(directory):
    rows = []
    baselines_only = ("vendor_default", *METHODS[:3])
    baselines = read_validation(directory / "7c-baseline-selections.csv")
    ablation = read_validation(directory / "7d-ablation-selections.csv")
    keys = {name: next(key for key in baselines if key[0] == name) for name in (*baselines_only, *METHODS[3:])}
    for control in ("vendor_default", "first_strict_native"):
        for method in METHODS:
            if control != method:
                a, b = keys[control], keys[method]
                rows.append(dict(phase="7c", control=a[0], control_level=a[1], method=b[0], level=b[1],
                                 **paired(baselines[a], baselines[b])))
    for method in dict.fromkeys(method for method, level in ablation if level == "A"):
        if (method, "D") in ablation:
            rows.append(dict(phase="7d", control=method, control_level="A", method=method, level="D",
                             **paired(ablation[method, "A"], ablation[method, "D"])))
            for control in ("vendor_default", "first_strict_native"):
                a = keys[control]
                rows.append(dict(phase="7d", control=control, control_level=a[1], method=method, level="D",
                                 **paired(baselines[a], ablation[method, "D"])))
    write_table(directory / "paired-validation-review.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, default=ROOT / "phase7ml-results", nargs="?")
    review(parser.parse_args().directory)
