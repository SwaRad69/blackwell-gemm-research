"""Phase 6. Time fixed cuBLASLt schedules under a manually selected factory mode."""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
import platform
import random
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import torch

from fused_gemm import PTR, checked, power
from lt_search import Algo, Lt, Result, attribute
from transformer_shapes import Environment, event_ms


# M,N,K, input/output storage, requested compute, scalar storage, relative L2 cutoff
CASES = {
    "decode32": (32,4096,4096,"fp16",68,0,0.0007),
    "square_bf16": (1536,1536,1536,"bf16",68,0,0.004),
    "rect_half": (512,3072,1024,"fp16",64,2,0.012),
    "square_fp32": (1536,1536,1536,"fp32",69,0,0.00002),
    "square_tf32": (1536,1536,1536,"fp32",77,0,0.002),
    "large_half": (3072,3072,3072,"fp16",68,0,0.0007),
}
DTYPES={"fp16": (torch.float16,2), "bf16": (torch.bfloat16,14), "fp32":(torch.float32,0)}
COMPUTE={64:"FP16",68:"FP32",69:"pedantic FP32",77:"FP32, TF32 multiplication permitted"}
BUDGET=8*1024**2


class Sensors:
    def __init__(self,stack,uuid):
        dll=C.WinDLL("nvml.dll")
        checked(dll.nvmlInit_v2)
        stack.callback(checked,dll.nvmlShutdown)
        handle=PTR()
        checked(dll.nvmlDeviceGetHandleByUUID,uuid.encode(),C.byref(handle))
        self.dll,self.gpu=dll,handle

    def read(self):
        def read_int(fn,*args,wide=False):
            out=C.c_ulonglong() if wide else C.c_uint()
            checked(fn,self.gpu,*args,C.byref(out))
            return out.value
        d=self.dll
        sample=dict(time_ns=time.time_ns(),state=power(),
            sm_mhz=read_int(d.nvmlDeviceGetClockInfo,1),mem_mhz=read_int(d.nvmlDeviceGetClockInfo,2),
            temperature_c=read_int(d.nvmlDeviceGetTemperature,0),power_mw=read_int(d.nvmlDeviceGetPowerUsage),
            limit_mw=read_int(d.nvmlDeviceGetEnforcedPowerLimit),
            reasons=read_int(d.nvmlDeviceGetCurrentClocksEventReasons,wide=True))
        if (sample["state"]["ac"]!=1 or sample["state"]["saver"]!=0 or
                sample["temperature_c"]>=80 or sample["reasons"] & 0x60):
            raise RuntimeError(f"AC/saver or thermal stop {sample}")
        return sample


def signature(blob):
    return hashlib.sha256(blob).hexdigest()[:16]


def config(dll,algo):
    result={}
    for i,name in enumerate(("id","tile","split","reduction","swizzle","custom","stages")):
        value=C.c_int()
        written=C.c_size_t()
        checked(dll.cublasLtMatmulAlgoConfigGetAttribute,C.byref(algo),i,C.byref(value),
                C.c_size_t(4),C.byref(written))
        result[name]=value.value
    return result


class Problem:
    def __init__(self,stack,lt,case,*,query_only=False):
        self.lt=lt
        self.case=case
        m,n,k,kind,compute,scale,self.tolerance=CASES[case]
        dtype,enum=DTYPES[kind]
        desc=lt.create(stack,"MatmulDesc",(compute,scale))
        attribute(lt.dll.cublasLtMatmulDescSetAttribute,desc,3,C.c_int(1))
        def matrix(rows,cols):
            return lt.create(stack,"MatrixLayout",(enum,C.c_uint64(rows),C.c_uint64(cols),C.c_int64(rows)))
        a,b,c=matrix(k,n),matrix(k,m),matrix(n,m)
        self.descriptors=(lt.handle,desc,a,b,c,c)
        self.pref=lt.create(stack,"MatmulPreference",())
        if query_only:
            return
        gen=torch.Generator().manual_seed(506032)
        x,w=[torch.randn(shape,generator=gen).to(dtype) for shape in ((m,k),(n,k))]
        self.digest=hashlib.sha256(x.view(torch.uint8).numpy().tobytes()+
                                   w.view(torch.uint8).numpy().tobytes()).hexdigest()
        self.ref=(x.double() @ w.double().T).cuda()
        self.refnorm=self.ref.norm()
        self.x=x.cuda()
        weight=w.cuda()
        self.weights=(weight,weight.clone())
        self.y=torch.empty((m,n),device="cuda",dtype=dtype)
        self.alpha,self.beta=(C.c_ushort(0x3c00),C.c_ushort(0)) if scale==2 else (C.c_float(1),C.c_float(0))

    def recommend(self,count=1,budget=BUDGET):
        # Keep library defaults on all preferences except available scratch.
        attribute(self.lt.dll.cublasLtMatmulPreferenceSetAttribute,self.pref,1,C.c_uint64(budget))
        out=(Result*count)()
        returned=C.c_int()
        rc=self.lt.dll.cublasLtMatmulAlgoGetHeuristic(*self.descriptors,self.pref,count,out,C.byref(returned))
        if rc==15:
            return []
        if rc:
            raise RuntimeError(f"heuristic returned {rc}")
        return [bytes(item.algo) for item in out[:returned.value] if item.state==0 and item.workspace<=budget]

    def valid_workspace(self,algo):
        result=Result()
        rc=self.lt.dll.cublasLtMatmulAlgoCheck(*self.descriptors,C.byref(algo),C.byref(result))
        return result.workspace if rc==result.state==0 and result.workspace<=BUDGET else None

    def options(self,first,include_prior):
        pool={}
        def add(blob):
            algo=Algo.from_buffer_copy(blob)
            size=self.valid_workspace(algo)
            if size is not None and blob not in pool:
                pool[blob]=config(self.lt.dll,algo)
        for blob in first+self.recommend(24)+self.recommend(24,0):
            add(blob)
        # Add split-K schedules with compute-type intermediate reductions.
        for base in list(pool)[:4]:
            for split in (2,4):
                algo=Algo.from_buffer_copy(base)
                for key,val in ((2,split),(3,2)):
                    attribute(self.lt.dll.cublasLtMatmulAlgoConfigSetAttribute,C.byref(algo),key,C.c_uint(val))
                add(bytes(algo))
        selected=[]
        if first and first[0] in pool:
            selected.append(first[0])
        keys=("id","tile","split","reduction","stages")
        while len(selected)<min(5,len(pool)):
            def distance(blob):
                return min((sum(pool[blob][k]!=pool[s][k] for k in keys) for s in selected),default=0)
            selected.append(max((b for b in pool if b not in selected),key=distance))
        if include_prior and self.case=="decode32":
            archive=Path(__file__).parent/"raw/lt-02/receipt.json"
            prev=json.loads(archive.read_text())
            champion=next(p["winner"] for p in prev["problems"] if p["m"]==32)
            if self.lt.version==prev["lt_version"] and champion["layout"]=="NK":
                blob=bytes.fromhex(champion["blob"])
                add(blob)
                if blob in pool and blob not in selected:
                    selected.append(blob)
        return selected

    def bind(self,blob):
        algo=Algo.from_buffer_copy(blob)
        size=self.valid_workspace(algo)
        if size is None:
            return None,None
        handle,desc,a,b,c,_=self.descriptors
        calls=[(handle,desc,C.byref(self.alpha),PTR(w.data_ptr()),a,PTR(self.x.data_ptr()),b,
                C.byref(self.beta),PTR(self.y.data_ptr()),c,PTR(self.y.data_ptr()),c,C.byref(algo),
                PTR(self.lt.scratch.data_ptr()) if size else None,C.c_size_t(size),
                PTR(torch.cuda.current_stream().cuda_stream)) for w in self.weights]
        def run(i):
            checked(self.lt.dll.cublasLtMatmul,*calls[i%2])
        info=dict(blob=blob.hex(),config=config(self.lt.dll,algo),workspace=size)
        self.y.fill_(float("nan"))
        try:
            run(0)
        except RuntimeError as exc:
            if str(exc).endswith(("returned 15","returned 7")):
                info["rejected"]=str(exc)
                return info,None
            raise
        diff=self.y.double()-self.ref
        absolute,rel=torch.stack((diff.abs().max(),diff.norm()/self.refnorm)).tolist()
        if not math.isfinite(rel) or not math.isfinite(absolute):
            info["rejected"]="nonfinite"
            return info,None
        info.update(max_abs=absolute,relative_l2=rel)
        if rel>self.tolerance:
            info["rejected"]="relative L2"
            return info,None
        return info,run


def version_contract(r):
    return {k:r[k] for k in ("gpu","uuid","torch","lt_version","driver","cuda_build","tf32_override")}


def run_case(case,problem,lt,sensors,root,r,log,rng,rounds):
    m,n,k,storage,compute,_,tol=CASES[case]
    log.update(shape=[m,n,k],precision=dict(input=storage,weight=storage,accumulation=COMPUTE[compute],output=storage),
               compute_enum=compute,layout="row-major X[M,K], W[N,K], Y[M,N]",input_sha256=problem.digest,
               tolerance=tol,candidates={},samples=[],query_before=sensors.read())
    capacity=C.c_size_t()
    checked(lt.dll.cublasLtHeuristicsCacheGetCapacity,C.byref(capacity))
    cold=problem.recommend()
    repeated=problem.recommend()
    checked(lt.dll.cublasLtHeuristicsCacheSetCapacity,C.c_size_t(0))
    try:
        fresh=problem.recommend()
        path=root/(case+".json")
        if path.exists():
            manifest=json.loads(path.read_text())
            if manifest["software"]!=version_contract(r) or manifest["input_sha256"]!=problem.digest:
                raise ValueError("Frozen configuration software/input mismatch")
            locked=[bytes.fromhex(v) for v in manifest["blobs"]]
        else:
            locked=problem.options(fresh,not r["pilot"])
            manifest=dict(case=case,software=version_contract(r),input_sha256=problem.digest,
                          origin_profile=r["profile"],origin_limit_mw=log["query_before"]["limit_mw"],
                          baseline_default=fresh[0].hex() if fresh else None,blobs=[v.hex() for v in locked])
            with path.open("x") as f:
                json.dump(manifest,f,indent=2)
    finally:
        checked(lt.dll.cublasLtHeuristicsCacheSetCapacity,capacity)
    def top(options):
        return signature(options[0]) if options else None
    baseline=manifest["baseline_default"]
    log.update(query_after=sensors.read(),cache_capacity=capacity.value,first=top(cold),repeat=top(repeated),
               fresh=top(fresh),cached_baseline=signature(bytes.fromhex(baseline)) if baseline else None,
               locked=[signature(b) for b in locked])
    ops={}
    for blob in dict.fromkeys(locked+cold+repeated+fresh):
        tag=signature(blob)
        info,run=problem.bind(blob)
        log["candidates"][tag]=info or dict(blob=blob.hex(),rejected="AlgoCheck")
        if run:
            ops[tag]=run
    # A default can legally use an output-precision split reduction. Keep it
    # as a comparator and expose its reduction enum for contract-aware analysis.
    for fn in ops.values():
        for i in range(8):
            fn(i)
    torch.cuda.synchronize()
    for trial in range(rounds):
        order=list(ops)
        rng.shuffle(order)
        for pos,tag in enumerate(order):
            fn=ops[tag]
            for i in range(8):
                fn(i)
            torch.cuda.synchronize()
            before=sensors.read()
            us=event_ms(fn,16)*1000
            after=sensors.read()
            log["samples"].append(dict(trial=trial,position=pos,tag=tag,us=us,before=before,after=after))


@torch.inference_mode()
def experiment(args,r):
    env=Environment(r)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    r.update(uuid=env.device,driver=r["readings"][0]["gpu"]["driver_version"],cuda_build=torch.version.cuda,
             python=platform.python_version(),tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"),
             rounds=args.rounds,calls=16,warmups=8,workspace_budget=BUDGET)
    rng=random.Random(args.seed)
    cases=list(CASES)[:2] if args.pilot else list(CASES)
    rng.shuffle(cases)
    args.manifest.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        sensors=Sensors(stack,env.device)
        r["start_sensors"]=sensors.read()
        lt=Lt(stack)
        r["lt_version"]=lt.version
        for case in cases:
            with ExitStack() as descriptors:
                sensors.read()
                log={}
                r["cases"][case]=log
                run_case(case,Problem(descriptors,lt,case),lt,sensors,args.manifest,r,log,rng,args.rounds)
        r["end_sensors"]=sensors.read()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--manifest",type=Path,default=Path(__file__).parent/"raw/power-configs")
    parser.add_argument("--profile",required=True,choices=("Performance","Balance","Quiet"))
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--rounds",type=int,default=10)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    if args.rounds<3:
        parser.error("at least three paired rounds")
    report=dict(phase=6,profile=args.profile,seed=args.seed,pilot=args.pilot,cases={},status="running")
    with args.receipt.open("x",encoding="utf-8") as file:
        try:
            experiment(args,report)
            report["status"]="complete"
        except BaseException as exc:
            report.update(status="aborted",error=repr(exc))
            raise
        finally:
            json.dump(report,file,allow_nan=False)
