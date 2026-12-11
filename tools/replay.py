"""Recompute published development results on CPU from the public evidence."""
import argparse
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SRC = ROOT / "laptop-research"
sys.path.insert(0, str(SRC))


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def early():
    for phase, filename, group, metric in [
        (1, "pilot", "mode", "tflops"),
        (2, "mma", "mode", "block_median_flop_per_sm_cycle"),
        (2, "chunk", "mode", "ms"),
        (3, "fused", "method", "ms"),
    ]:
        samples = json.loads((DATA / "early" / (filename + ".json")).read_text())
        groups = defaultdict(list)
        for row in samples:
            if filename == "mma" and (row["warps"], row["chains"]) != (16, 4):
                continue
            groups[row["run"], row.get("case", ""), row[group]].append(row[metric])
        print(f"Phase {phase} {filename} median {metric}")
        for key, values in sorted(groups.items()):
            print(*key, round(median(values), 5))
    shapes = {}
    for path in sorted((DATA / "early").glob("shapes-layout-*.json")):
        for shape in json.loads(path.read_text())["shapes"]:
            for sample in shape["samples"]:
                key = path.name, shape["m"], shape["n"], shape["k"], sample["mode"]
                shapes.setdefault(key, []).append(sample)
    for row in table(SRC / "raw/phase4-shape-summary.csv"):
        key = row["receipt"], int(row["M"]), int(row["N"]), int(row["K"]), row["method"]
        samples = shapes[key]
        latency = median(sample["ms"] for sample in samples) * 1000
        if len(samples) != int(row["batches"]) or not math.isclose(latency, float(row["median_us"])):
            raise ValueError(f"Phase 4 timing mismatch: {key}")
    for filename in ("phase4-shape-summary", "phase5-holdout"):
        rows = table(SRC / "raw" / (filename + ".csv"))
        print(f"{filename}: {len(rows)} comparisons. M=32 rows:")
        for row in rows:
            if row.get("M", row.get("m")) == "32":
                print(row.get("run", row.get("receipt")), row["method"],
                      row.get("event_median_us", row.get("median_us")), "us")


def power():
    rows = table(DATA / "power-pilot.csv")
    trials = defaultdict(list)
    for row in rows:
        trials[row["case"], int(float(row["limit_w"])), row["tag"],
               int(row["block"]), row["trial"]].append(float(row["latency_us"]))
    blocks = defaultdict(list)
    for (case, watts, tag, block, _), times in trials.items():
        blocks[case, watts, tag, block].append(median(times))
    heldout = defaultdict(list)
    for (case, watts, tag, block), times in blocks.items():
        if block >= 3:
            heldout[case, watts, tag].append(median(times))
    from statistics import mean
    for row in table(SRC / "llt-results/rankings.csv"):
        key = row["case"], int(row["limit_w"]), row["tag"]
        estimate = mean(heldout[key])
        if abs(estimate - float(row["holdout_us"])) > 1e-6:
            raise ValueError(f"Holdout mismatch for {key}")
    print(f"Verified Phase 6 held-out rankings against {len(rows):,} individual calls.")


def development():
    from phase7ml_data import splits, workload
    rows = []
    reserved = {s["shape_id"] for s in json.loads((DATA / "frozen/final-manifest.json").read_text())}
    for path in sorted(DATA.glob("phase7*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                shape = record["shape"]
                if shape["split"] not in {"train", "validation"} or shape["shape_id"] in reserved:
                    raise ValueError("Unexpected split")
                rows.append(workload(record["workload"], shape, {"graph_nodes": 16, "limited_budget": 20},
                                     {"l2_bytes": 32 * 1024**2, "sm_count": 26}))
    grouped = splits(rows)
    if [len(grouped[k]) for k in ("train", "validation")] != [158, 46]:
        raise ValueError("Incomplete development cohort")
    print("Rebuilt 79 training pairs and 23 validation pairs with original feature and timing functions.")
    return grouped


def shortlist():
    timings = {}
    for path in sorted(DATA.glob("phase7*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                shape, case = record["shape"], record["workload"]
                if shape["split"] != "validation":
                    continue
                rounds = defaultdict(dict)
                for sample in case["samples"]:
                    rounds[sample["tag"]][sample["trial"]] = median(sample["graph_us"]) / 16
                timings[shape["shape_id"], case["dtype"]] = {
                    tag: (median(values[i] for i in (0, 1, 2)), median(values[i] for i in (3, 4)))
                    for tag, values in rounds.items()
                }
    for filename, policy, budget, regret in [
        ("phase7g-results/topk-selections.csv", "policy", "requested_k", "regret"),
        ("phase7h-results/restricted-selections.csv", "ordering", "requested_k", "regret_original"),
    ]:
        counts = defaultdict(list)
        for row in table(SRC / filename):
            if row["precision"] == "bf16" and row[budget] == "5" and row[policy] != "random":
                prefix = row.get("prefix_tags", row.get("prefix"))
                if prefix:
                    times = timings[row["shape_id"], row["precision"]]
                    winner = min(prefix.split("|"), key=lambda tag: (times[tag][0], tag))
                    selected = row.get("selected_tag", row.get("selected"))
                    latency = row.get("selected_retimed_us", row.get("retimed_us"))
                    if winner != selected or times[winner][1] != float(latency):
                        raise ValueError(f"Prefix replay mismatch for {row['shape_id']}")
                counts[row.get("source", "measured"), row[policy]].append(
                    bool(row[regret]) and float(row[regret]) <= .05)
        for label, values in sorted(counts.items()):
            print(filename, *label, f"{sum(values)}/{len(values)} within 5%")


def prospective():
    from phase8a_analysis import bootstrap, effective_rows
    rows = []
    for session in "AB":
        cases = json.loads((DATA / "phase8a" / (session + ".json")).read_text())
        rows.extend(effective_rows(session, cases))
    expected = table(SRC / "phase8a-results/policy-results.csv")
    def key(row):
        return row["session"], row["shape_id"], row["arm"], str(row["k"] or "")
    for row, saved in zip(sorted(rows, key=key), sorted(expected, key=key), strict=True):
        for field, value in row.items():
            if ("" if value is None else str(value)) != saved[field]:
                raise ValueError(f"Mismatch at {key(row)}, {field}")
    ci = table(SRC / "phase8a-results/paired-bootstrap.csv")
    for row, saved in zip(bootstrap(rows), ci, strict=True):
        if any(str(value) != saved[field] for field, value in row.items()):
            raise ValueError("Bootstrap mismatch")
    print(f"Verified {len(rows)} Phase 8A policy rows and {len(ci)} paired bootstrap rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["early", "power", "development", "shortlist", "prospective"])
    options = parser.parse_args()
    {"early": early, "power": power, "development": development,
     "shortlist": shortlist, "prospective": prospective}[options.phase]()


if __name__ == "__main__":
    main()
