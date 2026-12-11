"""Replay interval decisions against recorded GEMMs, and time a standalone range scan."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from benchmark import check, telemetry
from fused_gemm import INTERVALS, inputs, power


def choose(a_max,b_max):
    # Range screen only. 256 is the candidate from Phase 2.
    safe=[i for i in INTERVALS if 0<i<=256 and i*a_max*b_max <= 0.9*65504]
    return f"fused_{max(safe)}" if safe else "blas32"


def replay(receipt):
    r=json.loads(receipt.read_text())
    assert r["status"]=="complete"
    result={}
    for case,bounds in r["bounds"].items():
        rows=[z for z in r["samples"] if z["case"]==case]
        budget={"normal":.001,"range":.001,"cancellation":.01,"overflow":0}[case]
        eligible={}
        for name in {z["method"] for z in rows}:
            group=[z for z in rows if z["method"]==name]
            if all(z["nonfinite"]==0 and z["relative_l2"]<=budget for z in group):
                eligible[name]=statistics.median(z["ms"] for z in group)
        oracle=min((n for n in eligible if n.startswith("fused_") and n!="fused_0"),
                   key=eligible.get)
        policy=choose(*bounds)
        result[case]=dict(fastest_passing_interval=oracle,oracle_ms=eligible[oracle],
                          fixed64_ms=eligible.get("fused_64"),choice=policy,
                          policy_ms=eligible.get(policy),blas32_ms=eligible["blas32"])
    return result


def scan_cost():
    state=power()
    device="GPU-"+str(torch.cuda.get_device_properties(0).uuid)
    before=telemetry(device)
    check(before)
    a,b=inputs("normal")
    times=[]
    for i in range(9):
        torch.cuda.synchronize()
        start=time.perf_counter()
        extrema=torch.stack([*torch.aminmax(a),*torch.aminmax(b)]).cpu().tolist()
        bounds=[max(abs(v) for v in extrema[j:j+2]) for j in (0,2)]
        decision=choose(*bounds)
        ms=(time.perf_counter()-start)*1000
        if i>=2:
            times.append(ms)
    after=telemetry(device)
    check(after)
    return dict(ms=times,decision=decision,bounds=bounds,before=before,after=after,
                start_power=state,end_power=power())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("receipts",type=Path,nargs="+")
    args=p.parse_args()
    with args.output.open("x",encoding="utf-8") as f:
        result=dict(replay={r.parent.name:replay(r) for r in args.receipts},scan=scan_cost())
        json.dump(result,f,indent=2)
