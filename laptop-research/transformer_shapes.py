"""Phase 4 shape screen. FP16 row-major A/B/C, exact logical dimensions."""
import argparse
import ctypes as C
import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from fused_gemm import Fused, HERE, PTR, check, checked, power, telemetry

SHAPES = [(1,4096),(32,4096),(128,4096),(512,4096),(128,14336)]
K = 4096


class Environment:
    def __init__(self, record):
        props = torch.cuda.get_device_properties(0)
        self.device = "GPU-"+str(props.uuid)
        self.initial = power()
        self.record = record
        record.update(start=datetime.now(timezone.utc).isoformat(), torch=torch.__version__,
                      gpu=props.name, sm_count=props.multi_processor_count, start_power=self.initial,
                      scheme=subprocess.check_output(["powercfg","/getactivescheme"],text=True).strip(),
                      readings=[])
        self.sample()

    def sample(self):
        state = power()
        reading = telemetry(self.device)
        self.record["readings"].append(dict(state=state,gpu=reading))
        check(reading)
        if any(state[k]!=self.initial[k] for k in ("ac","saver")):
            raise RuntimeError("Power state changed; repeat in a stable state")
        if not state["ac"] and state["percent"]<=2:
            raise RuntimeError("Windows critical battery level reached")


def load_fused():
    archive=HERE/"raw"/"fused-01"
    binary=(archive/"fused.cubin").read_bytes()
    assert hashlib.sha256(binary).hexdigest()==json.loads((archive/"receipt.json").read_text())["cubin_sha256"]
    torch.empty(1,device="cuda")
    return Fused(binary)


class Blas:
    def __init__(self):
        self.dll=C.WinDLL(str(Path(torch.__file__).parent/"lib"/"cublas64_12.dll"))
        self.handle=PTR()
        checked(self.dll.cublasCreate_v2,C.byref(self.handle))
        checked(self.dll.cublasSetStream_v2,self.handle,PTR(torch.cuda.current_stream().cuda_stream))
        # Match the Phase 3 single-precision reduction policy.
        checked(self.dll.cublasSetMathMode,self.handle,16)

    def bind(self,a,b,out,half):
        m,k=a.shape
        n=b.shape[1]
        assert b.shape==(k,n) and out.shape==(m,n)
        alpha,beta=(C.c_ushort(0x3c00),C.c_ushort(0)) if half else (C.c_float(1),C.c_float(0))
        args=(self.handle,0,0,n,m,k,C.byref(alpha),PTR(b.data_ptr()),2,n,
              PTR(a.data_ptr()),2,k,C.byref(beta),PTR(out.data_ptr()),2,n,64 if half else 68,-1)
        return lambda: checked(self.dll.cublasGemmEx,*args)


def event_ms(run,calls):
    begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for i in range(calls):
        run(i)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)/calls


def calibration(blas,env):
    # Disjoint buffers, 128 MiB apiece, exceed the GPU's 32 MiB L2.
    a=torch.randn(64*1024**2,device="cuda",dtype=torch.float16)
    b=torch.empty_like(a)
    b.copy_(a)
    copies=[event_ms(lambda i:b.copy_(a),8) for _ in range(5)]
    x,y=[torch.randn(K,K,device="cuda",dtype=torch.float16) for _ in range(2)]
    out=torch.empty_like(x)
    result={}
    for mode in (False,True):
        run=blas.bind(x,y,out,mode)
        run()
        result["half" if mode else "single"]=[2*K**3/event_ms(lambda i:run(),3)/1e9 for _ in range(3)]
        env.sample()
    return dict(copy_gbs=[2*a.numel()*2/ms/1e6 for ms in copies],square_tflops=result)


def shape_run(m,n,module,blas,rng,env,report,layout_check):
    # Separate allocations alternate weight addresses, including for cuBLAS.
    rows=max(64,m)
    a=torch.zeros(rows,K,device="cuda",dtype=torch.float16)
    a[:m].normal_()
    weights=[torch.randn(K,n,device="cuda",dtype=torch.float16)]
    weights.append(weights[0].clone())
    out=torch.empty(rows,n,device="cuda",dtype=torch.float16)
    logical=out[:m]
    fs=[module.bind(a,b,out) for b in weights]
    ops={key:(lambda i,k=key:fs[i%2](k)) for key in module.funcs}
    for key in ("blas16","blas32"):
        calls=[blas.bind(a[:m],b,logical,key=="blas16") for b in weights]
        ops[key]=lambda i,functions=calls:functions[i%2]()
    ops["torch16"]=ops["torch32"]=lambda i:torch.mm(a[:m],weights[i%2],out=logical)
    if layout_check:
        # F.linear convention for static, prepacked projection weights.
        stored=[b.T.contiguous() for b in weights]
        # mm(out=...) with transposed strides implements the same bias-free
        # projection and preserves the common preallocated output contract.
        def linear(i):
            torch.mm(a[:m],stored[i%2].T,out=logical)
        ops["linear16"]=ops["linear32"]=linear
        if m<64:
            incoming=a[:m].clone()
            def pack_then_run(i,mode):
                a[:m].copy_(incoming)
                fs[i%2](mode)
            for mode in ("fused_0","fused_64"):
                ops["pack_"+mode]=lambda i,key=mode:pack_then_run(i,key)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    ri=torch.linspace(0,m-1,min(32,m)).long().cuda()
    ci=torch.linspace(0,n-1,128).long().cuda()
    ref=a[ri].cpu().double() @ weights[0][:,ci].cpu().double()
    rows_out=[]
    report["shapes"].append(dict(m=m,n=n,k=K,custom_rows=rows,blocks=rows*n//4096,
                                 intensity=2*m*n*K/(2*(m*K+n*K+m*n)),samples=rows_out))
    for trial in range(4):
        env.sample()
        order=list(ops)
        rng.shuffle(order)
        for key in order:
            torch.backends.cuda.matmul.allow_fp16_accumulation=key in ("torch16","linear16")
            run=ops[key]
            for i in range(8 if layout_check else 2):
                run(i)
            ms=event_ms(run,32 if layout_check else 10)
            err=logical[ri[:,None],ci].cpu().double()-ref
            if not torch.isfinite(logical).all() or err.norm()/ref.norm()>0.02:
                raise RuntimeError(f"Validation failed for {m,n,key}")
            rows_out.append(dict(trial=trial,mode=key,ms=ms,tflops=2*m*n*K/ms/1e9,
                                 rel=float(err.norm()/ref.norm()),max_abs=float(err.abs().max()),
                                 mean_abs=float(err.abs().mean())))
    env.sample()


def execute(report,seed):
    env=Environment(report)
    torch.manual_seed(5060)
    module=load_fused()
    blas=Blas()
    try:
        report["resources"]=module.resources
        report["calibration"]=calibration(blas,env)
        shapes=list(SHAPES)
        rng=random.Random(seed)
        rng.shuffle(shapes)
        for m,n in shapes:
            torch.manual_seed(5060+m+n)
            shape_run(m,n,module,blas,rng,env,report,report["layout_check"])
    finally:
        checked(blas.dll.cublasDestroy_v2,blas.handle)
        checked(module.driver.cuModuleUnload,module.handle)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--layout-check",action="store_true")
    args=p.parse_args()
    r=dict(seed=args.seed,layout_check=args.layout_check,shapes=[])
    with args.receipt.open("x",encoding="utf-8") as f:
        try:
            execute(r,args.seed)
            r["status"]="complete"
        except BaseException as e:
            r.update(status="aborted",error=repr(e))
            raise
        finally:
            json.dump(r,f)
