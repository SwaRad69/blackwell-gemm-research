"""Phase 3. Run from a fresh Python process with a new receipt directory."""
import argparse
import ctypes as C
import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from benchmark import check, telemetry
from mma_phase2 import HERE, OPTIONS, PTR, Module, checked

INTERVALS = (0, 16, 32, 64, 128, 256, 512, 1024)
METHODS = [f"fused_{i}" for i in INTERVALS] + ["blas32", "blas16", "global256", "global1024"]


def power():
    data = (C.c_ubyte*12)()
    if not C.windll.kernel32.GetSystemPowerStatus(C.byref(data)):
        raise OSError("GetSystemPowerStatus failed")
    return dict(ac=int(data[0]), percent=int(data[2]), saver=int(data[3]))


def compile_fused(dest, source=None):
    if source is None:
        source = (HERE/"fused.cu").read_bytes()
    rtc = C.WinDLL(str(Path(torch.__file__).parent/"lib"/"nvrtc64_120_0.dll"))
    prog = PTR()
    checked(rtc.nvrtcCreateProgram,C.byref(prog),source,b"fused.cu",0,None,None)

    def get(kind):
        size = C.c_size_t()
        checked(getattr(rtc,"nvrtcGet"+kind+"Size"),prog,C.byref(size))
        buf = C.create_string_buffer(size.value)
        checked(getattr(rtc,"nvrtcGet"+kind),prog,buf)
        return buf.raw

    try:
        options = (C.c_char_p*len(OPTIONS))(*OPTIONS)
        if rtc.nvrtcCompileProgram(prog,len(OPTIONS),options):
            raise RuntimeError(get("ProgramLog").rstrip(b"\0").decode())
        binary = get("CUBIN")
        (dest/"fused.ptx").write_bytes(get("PTX").rstrip(b"\0"))
        (dest/"fused.cubin").write_bytes(binary)
        return binary
    finally:
        checked(rtc.nvrtcDestroyProgram,C.byref(prog))


class Fused(Module):
    tile_m = 64
    threads = 128
    def __init__(self, binary):
        super().__init__(binary)
        self.funcs = {}
        self.resources = {}
        limit = C.c_int()
        checked(self.driver.cuDeviceGetAttribute,C.byref(limit),39,0)
        for interval in INTERVALS:
            name = f"fused_{interval}"
            f = PTR()
            checked(self.driver.cuModuleGetFunction,C.byref(f),self.handle,name.encode())
            self.funcs[name] = f
            meta = {}
            for key,attr in [("regs",4),("local_bytes",3),("shared_bytes",1)]:
                x = C.c_int()
                checked(self.driver.cuFuncGetAttribute,C.byref(x),attr,f)
                meta[key] = x.value
            blocks = C.c_int()
            checked(self.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                    C.byref(blocks),f,self.threads,C.c_size_t(0))
            meta.update(blocks_per_sm=blocks.value,occupancy=self.threads*blocks.value/limit.value)
            if meta["local_bytes"]:
                raise RuntimeError(f"{name} uses local memory: {meta}")
            self.resources[name] = meta

    def bind(self,a,b,out):
        m,k = a.shape
        n = b.shape[1]
        assert b.shape==(k,n) and out.shape==(m,n) and m%self.tile_m==n%64==k%1024==0
        assert all(t.is_cuda and t.dtype==torch.float16 and t.is_contiguous() for t in (a,b,out))
        args = [PTR(t.data_ptr()) for t in (a,b,out)]+[C.c_int(n),C.c_int(k)]
        params = (PTR*5)(*(C.addressof(x) for x in args))
        stream = PTR(torch.cuda.current_stream().cuda_stream)

        def launch(name):
            # Keep ctypes argument storage and tensors alive through launch.
            _ = args,a,b,out
            checked(self.driver.cuLaunchKernel,self.funcs[name],n//64,m//self.tile_m,1,
                    self.threads,1,1,0,stream,params,None)
        return launch


def inputs(case):
    torch.manual_seed(5060)
    n = 4096
    a,b = [torch.randn(n,n,device="cuda",dtype=torch.float16) for _ in range(2)]
    if case=="cancellation":
        k=n//2
        a[:,k:].copy_(a[:,:k])
        b[k:].copy_(-b[:k])
        b[-1].zero_()
    elif case=="overflow":
        a.fill_(32)
        b[:n//2].fill_(16)
        b[n//2:].fill_(-16)
        b[-1].zero_()
    elif case=="range":
        scale = 2.0**(torch.arange(n,device="cuda")%17-8).float()
        a.mul_(scale)
        b.div_(scale[:,None])
    return a,b


@torch.inference_mode()
def experiment(dest,r,seed):
    props = torch.cuda.get_device_properties(0)
    assert (props.major,props.minor)==(12,0)
    device = "GPU-"+str(props.uuid)
    r.update(start_power=power(),scheme=subprocess.check_output(
        ["powercfg","/getactivescheme"],text=True).strip(),preflight=telemetry(device))
    check(r["preflight"])
    torch.cuda.init()
    binary = compile_fused(dest)
    torch.empty(1,device="cuda")  # Establish the primary context on this thread.
    module = Fused(binary)
    r.update(resources=module.resources,cubin_sha256=hashlib.sha256(binary).hexdigest())
    try:
        torch.manual_seed(31)
        a,b=[torch.randint(-1,2,shape,device="cuda").half() for shape in [(128,1024),(1024,192)]]
        out = torch.empty((128,192),device="cuda",dtype=a.dtype)
        ref = a.cpu().double() @ b.cpu().double()
        launch = module.bind(a,b,out)
        for name in module.funcs:
            out.fill_(float("nan"))
            launch(name)
            if not torch.equal(out.cpu().double(),ref):
                raise RuntimeError(f"Full exact matrix check failed for {name}")
        r["exact_check"]="all 8 kernels, 128x192x1024, all elements equal to CPU FP64"
        mm = torch.backends.cuda.matmul
        mm.allow_fp16_reduced_precision_reduction=False
        rng=random.Random(seed)
        for case in ("normal","cancellation","overflow","range"):
            a,b=inputs(case)
            out=torch.empty_like(a)
            partial=torch.empty_like(a)
            total=torch.empty_like(a,dtype=torch.float32)
            launch=module.bind(a,b,out)
            views={f"global{i}":list(zip(a.split(i,1),b.split(i,0))) for i in (256,1024)}
            idx=torch.linspace(0,4095,32).long().cuda()
            ref=a[idx].cpu().double() @ b[:,idx].cpu().double()
            r["bounds"][case]=[float(a.abs().max()),float(b.abs().max())]

            def run(mode):
                if mode in module.funcs:
                    launch(mode)
                elif mode in views:
                    total.zero_()
                    for left,right in views[mode]:
                        torch.mm(left,right,out=partial)
                        total.add_(partial)
                    out.copy_(total)
                else:
                    torch.mm(a,b,out=out)

            for trial in range(3):
                order=METHODS.copy()
                rng.shuffle(order)
                for mode in order:
                    state=power()
                    if any(state[key]!=r["start_power"][key] for key in ("ac","saver")):
                        raise RuntimeError("AC or Windows battery-saver state changed")
                    before=telemetry(device)
                    check(before)
                    mm.allow_fp16_accumulation=mode!="blas32"
                    run(mode)
                    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(2):
                        run(mode)
                    end.record()
                    end.synchronize()
                    ms=start.elapsed_time(end)/2
                    after=telemetry(device)
                    check(after)
                    nonfinite=int((~out.isfinite()).sum())
                    err=out[idx[:,None],idx].cpu().double()-ref
                    rel=float(err.norm()/ref.norm()) if not nonfinite else None
                    if nonfinite and case!="overflow":
                        raise RuntimeError("Unexpected nonfinite output")
                    r["samples"].append(dict(case=case,method=mode,trial=trial,ms=ms,
                                             tflops=2*4096**3/ms/1e9,nonfinite=nonfinite,
                                             relative_l2=rel,p99_abs=float(err.abs().quantile(.99))
                                             if not nonfinite else None,before=before,after=after,power=state))
    finally:
        checked(module.driver.cuModuleUnload,module.handle)
        r["end_power"]=power()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--thermal-profile",default="unreported",help="Observed Lenovo Vantage mode")
    args=p.parse_args()
    args.directory.mkdir()
    report=dict(start=datetime.now(timezone.utc).isoformat(),order_seed=args.seed,
                torch=torch.__version__,source_sha256=hashlib.sha256((HERE/"fused.cu").read_bytes()).hexdigest(),
                oem_profile=args.thermal_profile,samples=[],bounds={})
    try:
        experiment(args.directory,report,args.seed)
        report["status"]="complete"
    except BaseException as e:
        report.update(status="aborted",error=repr(e))
        raise
    finally:
        (args.directory/"receipt.json").write_text(json.dumps(report),encoding="utf-8")
