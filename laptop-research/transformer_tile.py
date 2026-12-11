"""Controlled 32x64 versus 64x64 CTA ablation at M=32 and M=512."""
import argparse
import json
import random
from pathlib import Path

import torch

from fused_gemm import Fused, HERE, compile_fused
from transformer_shapes import Environment, checked, event_ms, load_fused


class Narrow(Fused):
    tile_m=32
    threads=64


def narrow_source():
    # Record the exact intervention to the frozen Phase 3 source. Same 32x32
    # warp tile, two column-neighbor warps, half as many A vectors per slab.
    src=(HERE/"fused.cu").read_text()
    for old,new,count in [
        ("a[64][40]","a[32][40]",1),("i<256;i+=128","i<256;i+=64",1),
        ("copy16(&s.a[ar][ac],a+ar*k+ac);","if (i<128) copy16(&s.a[ar][ac],a+ar*k+ac);",1),
        ("blockIdx.y*64","blockIdx.y*32",2)
    ]:
        assert src.count(old)==count
        src=src.replace(old,new)
    return src.encode()


def experiment(dest,report,seed):
    env=Environment(report)
    original=load_fused()
    src=narrow_source()
    (dest/"tile.cu").write_bytes(src)
    narrow=Narrow(compile_fused(dest,src))
    report.update(resources=narrow.resources)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    rng=random.Random(seed)
    try:
        for m in (32,512):
            torch.manual_seed(5060+m+4096)
            a=torch.randn(m,4096,device="cuda",dtype=torch.float16)
            pad=torch.zeros(max(64,m),4096,device="cuda",dtype=a.dtype)
            pad[:m].copy_(a)
            b=torch.randn(4096,4096,device="cuda",dtype=a.dtype)
            bs=[b,b.clone()]
            trans=[w.T.contiguous().T for w in bs]
            out=torch.empty_like(pad)
            op={}
            for tile,mod,x,y in [(32,narrow,a,out[:m]),(64,original,pad,out)]:
                fs=[mod.bind(x,w,y) for w in bs]
                for interval in (0,64):
                    def run(i,fs=fs,interval=interval,tile=tile):
                        if tile==64 and m==32:
                            pad[:m].copy_(a)
                        fs[i%2](f"fused_{interval}")
                    op[f"tile{tile}_{interval}"]=run
            op["row32"]=lambda i:torch.mm(a,bs[i%2],out=out[:m])
            op["trans32"]=lambda i:torch.mm(a,trans[i%2],out=out[:m])
            op["row16"]=op["row32"]
            op["trans16"]=op["trans32"]
            for interval in (0,64):
                op[f"tile64_{interval}"](0)
                ref=out[:m].clone()
                out.fill_(float("nan"))
                op[f"tile32_{interval}"](0)
                if not torch.equal(ref,out[:m]):
                    raise RuntimeError("Tile change altered numerical result")
            for trial in range(8):
                env.sample()
                order=list(op)
                rng.shuffle(order)
                for key in order:
                    torch.backends.cuda.matmul.allow_fp16_accumulation=key in ("row16","trans16")
                    run=op[key]
                    for i in range(8):
                        run(i)
                    ms=event_ms(run,24)
                    report["samples"].append(dict(m=m,trial=trial,mode=key,ms=ms))
        env.sample()
    finally:
        for mod in (original,narrow):
            checked(mod.driver.cuModuleUnload,mod.handle)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--seed",type=int,default=51)
    args=p.parse_args()
    args.directory.mkdir()
    r=dict(seed=args.seed,samples=[])
    try:
        experiment(args.directory,r,args.seed)
        r["status"]="complete"
    except BaseException as e:
        r.update(status="aborted",error=repr(e))
        raise
    finally:
        (args.directory/"receipt.json").write_text(json.dumps(r),encoding="utf-8")
