"""Collect dispatch names outside the timed benchmark, at the same shape."""

import json
import sys
from pathlib import Path

import torch

from benchmark import MODES, SIZE, check, telemetry


def collect(rows):
    gpu = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
    torch.manual_seed(5060)
    check(telemetry(gpu))
    a, b = [torch.randn(SIZE, SIZE, dtype=torch.float16, device="cuda") for _ in range(2)]
    mm = torch.backends.cuda.matmul
    mm.allow_fp16_reduced_precision_reduction = False
    mm.allow_bf16_reduced_precision_reduction = False
    for mode in MODES:
        check(telemetry(gpu))
        left, right = (a.bfloat16(), b.bfloat16()) if mode.startswith("bf16") else (a, b)
        out = torch.empty_like(left)
        mm.allow_fp16_accumulation = mode == "fp16_allow_half"
        torch.mm(left, right, out=out)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as trace:
            torch.mm(left, right, out=out)
            torch.cuda.synchronize()
        rows[mode] = [e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        check(telemetry(gpu))


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf-8") as receipt:
        rows = {}
        try:
            collect(rows)
        finally:
            json.dump(rows, receipt, indent=2)
