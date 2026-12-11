"""Windows sm_120 instruction benchmark. Use a fresh output directory."""
import argparse
import ctypes as C
import hashlib
import json
import platform
import random
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from benchmark import check, telemetry

HERE = Path(__file__).resolve().parent
PTR = C.c_void_p
OPTIONS = [b"--gpu-architecture=sm_120", b"--std=c++17"]
LOOPS = 32
BATCH = 12


def checked(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} returned {rc}")


def compile_module(dest, static_count=32):
    lib = Path(torch.__file__).parent / "lib" / "nvrtc64_120_0.dll"
    rtc = C.WinDLL(str(lib))
    prog = PTR()
    source = (HERE/"mma.cu").read_bytes()
    if static_count == 16:  # Compile-only instruction-count control.
        assert source.count(b"j<32") == 1
        source = source.replace(b"j<32", b"j<16")
    elif static_count != 32:
        raise ValueError("Expected 16 or 32 static MMA calls")
    checked(rtc.nvrtcCreateProgram, C.byref(prog), source,
            b"mma.cu", 0, None, None)

    def get(name):
        size = C.c_size_t()
        checked(getattr(rtc, "nvrtcGet"+name+"Size"), prog, C.byref(size))
        buf = C.create_string_buffer(size.value)
        checked(getattr(rtc, "nvrtcGet"+name), prog, buf)
        return buf.raw

    try:
        args = (C.c_char_p * len(OPTIONS))(*OPTIONS)
        rc = rtc.nvrtcCompileProgram(prog, len(OPTIONS), args)
        if rc:
            raise RuntimeError(get("ProgramLog").rstrip(b"\0").decode())
        ptx = get("PTX").rstrip(b"\0")
        binary = get("CUBIN")
    finally:
        checked(rtc.nvrtcDestroyProgram, C.byref(prog))
    (dest/"mma.ptx").write_bytes(ptx)
    (dest/"mma.cubin").write_bytes(binary)
    if shutil.which("nvdisasm"):
        with (dest/"mma.sass").open("wb") as f:
            subprocess.run(["nvdisasm", str(dest/"mma.cubin")], stdout=f, check=True)
    # Reject a different number or shape of static MMA calls in any entry.
    entries = re.findall(r"\.entry (half|single)_(\d+)\((.*?)(?=\.visible \.entry|\Z)",
                         ptx.decode(), re.S)
    assert len(entries) == 8
    for mode, n, body in entries:
        ty = "f16" if mode == "half" else "f32"
        assert body.count(f"mma.sync.aligned.m16n8k16.row.col.{ty}.f16.f16.{ty}") == static_count, (mode,n)
    assert ptx.count(b"mma.sync.aligned.") == 8*static_count
    return binary


class Module:
    def __init__(self, binary):
        self.driver = C.WinDLL("nvcuda.dll")
        self.handle = PTR()
        checked(self.driver.cuModuleLoadData, C.byref(self.handle), binary)

    def kernel(self, name, threads, shared):
        fn = PTR()
        checked(self.driver.cuModuleGetFunction, C.byref(fn), self.handle, name.encode())
        checked(self.driver.cuFuncSetAttribute, fn, 8, shared)
        meta = {}
        for key, attr in [("registers_per_thread",4), ("local_bytes_per_thread",3),
                          ("static_shared_bytes",1), ("binary_version",6)]:
            result = C.c_int()
            checked(self.driver.cuFuncGetAttribute, C.byref(result), attr, fn)
            meta[key] = result.value
        blocks = C.c_int()
        checked(self.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor, C.byref(blocks),
                fn, threads, C.c_size_t(shared))
        meta["active_blocks_per_sm"] = blocks.value
        if blocks.value != 1:
            raise RuntimeError(f"occupancy control failed: {meta}")
        return fn, meta

    def launch(self, fn, blocks, threads, shared, params):
        checked(self.driver.cuLaunchKernel, fn, blocks,1,1, threads,1,1, shared,
                PTR(torch.cuda.current_stream().cuda_stream), params, None)


def measure(dest, report, seed):
    props = torch.cuda.get_device_properties(0)
    device = "GPU-" + str(props.uuid)
    report.update(gpu=props.name, sm_count=props.multi_processor_count,
                  preflight=telemetry(device))
    check(report["preflight"])
    assert (props.major,props.minor) == (12,0)
    binary = compile_module(dest)
    report["cubin_sha256"] = hashlib.sha256(binary).hexdigest()
    # Each half product contributes exactly 1 per output element per MMA.
    seeds = np.array([0.25,0.25,*range(8)], dtype=np.float16).view(np.uint16).astype(np.int32)
    packed = torch.from_numpy(seeds | seeds << 16).cuda()
    blocks = props.multi_processor_count
    stamp = torch.empty((blocks,6), device="cuda", dtype=torch.int64)
    module = Module(binary)
    shared = 56*1024
    rng = random.Random(seed)
    try:
        for trial in range(4):
            cases = [(w,n) for w in (1,8,16) for n in (1,2,4,8)]
            rng.shuffle(cases)
            for w,n in cases:
                threads = 32*w
                out = torch.empty((blocks,threads,n,4), device="cuda")
                args = [PTR(t.data_ptr()) for t in (packed,out,stamp)] + [C.c_int(LOOPS)]
                params = (PTR*len(args))(*(C.addressof(x) for x in args))
                before = telemetry(device)
                check(before)
                for mode in (("half","single") if (trial+seed)%2==0 else ("single","half")):
                    name = f"{mode}_{n}"
                    fn, meta = module.kernel(name, threads, shared)
                    for _ in range(3):
                        module.launch(fn, blocks, threads, shared, params)
                    start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(BATCH):
                        module.launch(fn, blocks, threads, shared, params)
                    end.record()
                    end.synchronize()
                    ms = start.elapsed_time(end)
                    after = telemetry(device)
                    row = dict(trial=trial, mode=mode, chains=n, warps=w, before=before,
                               after=after, batch_ms=ms, **meta)
                    report["samples"].append(row)
                    check(after)
                    stamps = stamp.cpu().numpy()
                    expected = np.arange(n) + LOOPS*32//n
                    err = np.abs(out.cpu().numpy()-expected[None,None,:,None]).max()
                    row.update(stamps=stamps.tolist(), max_abs_error=float(err))
                    ids = stamps[:,0]
                    cycles = stamps[:,3]-stamps[:,2]
                    ns = stamps[:,5]-stamps[:,4]
                    if (err != 0 or len(set(ids)) != blocks or np.any(ids != stamps[:,1])
                            or min(cycles)<=0 or min(ns)<=0):
                        raise RuntimeError("Incorrect output, SM placement or counter interval")
                    work = w*LOOPS*32*4096
                    row.update(event_tflops=work*blocks*BATCH/ms/1e9,
                               block_median_flop_per_sm_cycle=float(np.median(work/cycles)),
                               block_median_ghz=float(np.median(cycles/ns)),
                               loop_grid_tflops=work*blocks/(max(stamps[:,5])-min(stamps[:,4]))/1000)
                    before = after
    finally:
        checked(module.driver.cuModuleUnload,module.handle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, default=5060)
    args = p.parse_args()
    args.directory.mkdir()
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  torch=torch.__version__, cuda=torch.version.cuda, seed=args.seed, loops=LOOPS,
                  launches_per_batch=BATCH, dynamic_shared_bytes=56*1024,
                  options=[s.decode() for s in OPTIONS], samples=[])
    try:
        measure(args.directory,report,args.seed)
        report["status"]="complete"
    except BaseException as e:
        report.update(status="aborted",error=repr(e))
        raise
    finally:
        (args.directory/"receipt.json").write_text(json.dumps(report),encoding="utf-8")


if __name__ == "__main__":
    main()
