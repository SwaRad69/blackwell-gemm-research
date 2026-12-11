"""Summarize held-out samples in completed Phase 5 shape and layer receipts."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(receipts):
    for path in receipts:
        run=json.loads(path.read_text())
        if run["status"]!="complete":
            raise ValueError(f"Incomplete measurement in {path}")
        for p in sorted(run["problems"],key=lambda p:p["m"]):
            by_method=defaultdict(list)
            for trial in p["final"]:
                by_method[trial["mode"]].append(trial)
            for method,samples in sorted(by_method.items()):
                assert {r["trial"] for r in samples}==set(range(9)) and len(samples)==9
                t=[r["event_us"] for r in samples]
                err=p["errors"][method]
                winner=p["winner"] if method in ("tuned","layer_lt") else {}
                row=dict(run=path.parent.name,m=p["m"],n=p["n"],k=p["k"],method=method,
                         event_median_us=median(t),event_min_us=min(t),event_max_us=max(t),
                         request_median_us="",graph_median_us="",
                         max_abs=err["max_abs"],relative_l2=err["rel"],
                         lt_layout=winner.get("layout",""),lt_workspace_bytes=winner.get("workspace",""),
                         lt_algorithm_id=winner.get("config",{}).get("id",""))
                for field in ("request","graph"):
                    if field+"_us" in samples[0]:
                        row[field+"_median_us"]=median(r[field+"_us"] for r in samples)
                yield row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("receipts",type=Path,nargs="+")
    args=p.parse_args()
    rows=list(summarize(args.receipts))
    with args.output.open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
