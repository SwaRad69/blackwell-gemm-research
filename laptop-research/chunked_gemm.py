"""End-to-end FP16-output GEMM, including partial stores and FP32 reductions."""
import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch

from benchmark import SIZE, check, telemetry

MODES = ("fp32", "fp16", "chunk256", "chunk1024")


@torch.inference_mode()
def experiment(report, order_seed):
    props = torch.cuda.get_device_properties(0)
    device = "GPU-" + str(props.uuid)
    report["preflight"] = telemetry(device)
    check(report["preflight"])
    rng = random.Random(order_seed)
    torch.manual_seed(5060)
    a,b = [torch.randn(SIZE,SIZE,device="cuda",dtype=torch.float16) for _ in range(2)]
    out, partial = torch.empty_like(a), torch.empty_like(a)
    total = torch.empty_like(a,dtype=torch.float32)
    idx = torch.linspace(0,SIZE-1,32).long().cuda()
    mm = torch.backends.cuda.matmul
    mm.allow_fp16_reduced_precision_reduction = False

    for case in ("normal","cancellation"):
        if case == "cancellation":
            # Almost opposing half-products. Leave one rank-one residual.
            k = SIZE//2
            a[:,k:].copy_(a[:,:k])
            b[k:].copy_(-b[:k])
            b[-1].zero_()
        ref = a[idx].cpu().double() @ b[:,idx].cpu().double()
        chunks = {mode: list(zip(a.split(length,1),b.split(length,0),strict=True))
                  for mode,length in (("chunk256",256),("chunk1024",1024))}

        def run(mode):
            if mode in chunks:
                total.zero_()
                for left,right in chunks[mode]:
                    torch.mm(left,right,out=partial)
                    total.add_(partial)
                out.copy_(total)
            else:
                torch.mm(a,b,out=out)

        order = list(MODES)
        rng.shuffle(order)
        for trial in range(4):
            for mode in order[trial:]+order[:trial]:
                before = telemetry(device)
                check(before)
                mm.allow_fp16_accumulation = mode != "fp32"
                run(mode)
                start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(3):
                    run(mode)
                end.record()
                end.synchronize()
                after = telemetry(device)
                check(after)
                ms = start.elapsed_time(end)/3
                err = out[idx[:,None],idx].cpu().double()-ref
                finite = bool(out.isfinite().all())
                relative = float(err.norm()/ref.norm())
                row = dict(case=case,mode=mode,trial=trial,before=before,after=after,
                           dense_tflops=2*SIZE**3/ms/1e9,ms=ms,all_finite=finite,
                           sample_relative_l2=relative,abs_p99=float(err.abs().quantile(.99)),
                           max_abs=float(err.abs().max()),
                           accuracy_pass=finite and relative <= (0.001 if case=="normal" else 0.01))
                report["samples"].append(row)
                if not finite:
                    raise RuntimeError("Non-finite GEMM output")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--seed",type=int,default=5060,help="mode order seed")
    args=p.parse_args()
    report=dict(start_utc=datetime.now(timezone.utc).isoformat(), samples=[],shape=[SIZE]*3,
                order_seed=args.seed,input_seed=5060,torch=torch.__version__,timed_calls=3)
    with args.receipt.open("x", encoding="utf-8") as f:
        try:
            experiment(report,args.seed)
            report["status"]="complete"
        except BaseException as e:
            report.update(status="aborted",error=repr(e))
            raise
        finally:
            json.dump(report,f,indent=2)
