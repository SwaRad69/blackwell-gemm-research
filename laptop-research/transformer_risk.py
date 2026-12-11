"""Blind input screens for the K=256 kernel on logical 32x4096x4096."""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from transformer_shapes import Blas, Environment, load_fused, checked

CASES=("normal","reciprocal","cancel","permuted","overflow","rare")


def inputs(case,seed):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    a=torch.zeros(64,4096,device="cuda",dtype=torch.float16)
    a[:32].normal_()
    b=torch.randn(4096,4096,device="cuda",dtype=torch.float16)
    if case in ("cancel","permuted"):
        order=torch.arange(2048,device="cuda") if case=="cancel" else torch.randperm(2048,device="cuda")
        a[:32,2048:]=a[:32,order]
        b[2048:]=-b[order]
        b[-1].zero_()
    elif case=="reciprocal":
        scales=2.0**((torch.arange(4096,device="cuda")%17)-8).float()
        a.mul_(scales)
        b.div_(scales[:,None])
    elif case=="overflow":
        a[:32].fill_(32)
        b[:2048].fill_(16)
        b[2048:].fill_(-16)
        b[-1].zero_()
    elif case=="rare":
        # Only one output has two 40,000 products before a later cancellation.
        k=256*rng.randrange(8)+rng.randrange(250)
        row,col=rng.randrange(32),rng.randrange(4096)
        for j,sign in [(k,1),(k+1,1),(k+2048,-1),(k+2049,-1)]:
            b[j].zero_()
            a[row,j]=200
            b[j,col]=sign*200
    return a,b


def error(out,ref):
    actual=out.cpu().double()
    finite=torch.isfinite(actual)
    diff=(actual-ref)[finite]
    return dict(nonfinite=int((~finite).sum()),rel=float(diff.norm()/ref[finite].norm()) if diff.numel() else None,
                max_abs=float(diff.abs().max()) if diff.numel() else None,
                mean_abs=float(diff.abs().mean()) if diff.numel() else None)


def features(a,b,seed):
    gen=torch.Generator(device="cuda").manual_seed(seed)
    def idx(n):
        return torch.randint(n,(256,),device="cuda",generator=gen)
    ai,bi=idx(a.numel()),idx(b.numel())
    rr,cc,kk=idx(32),idx(4096),idx(2048)
    # Simulated producer metadata, timed separately if it has to be made.
    torch.cuda.synchronize()
    start=time.perf_counter()
    ma,mb=torch.stack((a.abs().amax(),b.abs().amax())).cpu().tolist()
    make_us=(time.perf_counter()-start)*1e6
    def metadata():
        return 256*ma*mb>0.9*65504
    def sampled():
        x,y=torch.stack((a.flatten()[ai].abs().amax(),b.flatten()[bi].abs().amax())).cpu().tolist()
        return 256*x*y>0.9*65504
    def paired():
        x=a[rr,kk].float()*b[kk,cc].float()
        y=a[rr,kk+2048].float()*b[kk+2048,cc].float()
        ratio=(x+y).abs().sum()/(x.abs()+y.abs()).sum().clamp_min(1e-20)
        return float(ratio)<0.1
    return {"metadata":metadata,"sample":sampled,"sample_pair":lambda:sampled() or paired(),
            "metadata_pair":lambda:metadata() or paired()},make_us,[ma,mb]


@torch.inference_mode()
def execute(report,seed):
    env=Environment(report)
    module=load_fused()
    blas=Blas()
    order=[(case,seed+rep*100) for rep in range(3) for case in CASES]
    rng=random.Random(seed)
    rng.shuffle(order)
    try:
        for case,s in order:
            env.sample()
            a,b=inputs(case,s)
            ref=a[:32].cpu().double() @ b.cpu().double()
            out=torch.empty(64,4096,device="cuda",dtype=torch.float16)
            launch=module.bind(a,b,out)
            safe=blas.bind(a[:32],b,out[:32],False)
            def fast():
                launch("fused_256")
            options,cost,bounds=features(a[:32],b,s+707)
            truth={}
            for name,run in [("fast",fast),("safe",safe),("native",lambda:launch("fused_0"))]:
                run()
                truth[name]=error(out[:32],ref)
            e=truth["fast"]
            unsafe=bool(e["nonfinite"] or e["rel"]>0.001 or e["max_abs"]>0.5)
            row=dict(case=case,seed=s,unsafe=unsafe,errors=truth,metadata_build_us=cost,
                     bounds=bounds,measures={})
            report["cases"].append(row)
            options.update(always_fast=lambda:False,always_safe=lambda:True)
            for trial in range(4):
                keys=list(options)
                rng.shuffle(keys)
                for key in keys:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    risk=options[key]()
                    decided=time.perf_counter()
                    (safe if risk else fast)()
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    if trial:
                        row["measures"].setdefault(key,[]).append(
                            dict(flag=risk,decision_us=(decided-start)*1e6,total_us=elapsed*1e6))
        env.sample()
    finally:
        checked(blas.dll.cublasDestroy_v2,blas.handle)
        checked(module.driver.cuModuleUnload,module.handle)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--seed",type=int,default=1001)
    args=p.parse_args()
    r=dict(seed=args.seed,cases=[])
    with args.receipt.open("x",encoding="utf-8") as f:
        try:
            execute(r,args.seed)
            r["status"]="complete"
        except BaseException as exc:
            r.update(status="aborted",error=repr(exc))
            raise
        finally:
            json.dump(r,f)
