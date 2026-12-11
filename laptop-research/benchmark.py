"""Paired, dense, fixed-shape GEMM pilot. Run in a dedicated Python process."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch


SIZE = 4096
BATCH = 12
MODES = ("fp16_allow_half", "fp16_request_single", "bf16_request_single")
FIELDS = ("pci.device_id", "driver_version", "temperature.gpu", "clocks.sm",
          "power.draw", "enforced.power.limit", "clocks_event_reasons.sw_power_cap",
          "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown")


def telemetry(device):
    cmd = ["nvidia-smi", "-i", device, "--query-gpu=" + ",".join(FIELDS),
           "--format=csv,noheader,nounits"]
    row = subprocess.check_output(cmd, text=True, timeout=8).strip().split(",")
    return dict(zip(FIELDS, (v.strip() for v in row), strict=True))


def check(sample):
    if sample["pci.device_id"].upper() != "0X2D1910DE":
        raise RuntimeError("Unexpected GPU PCI ID")
    if float(sample["temperature.gpu"]) >= 80 or any(
        sample[key] != "Not Active" for key in FIELDS[-2:]
    ):
        raise RuntimeError(f"Thermal stop: {sample}")


@torch.inference_mode()
def measure(report):
    p = torch.cuda.get_device_properties(0)
    device = "GPU-" + str(p.uuid)
    report.update(gpu=p.name, sm_count=p.multi_processor_count, capability=[p.major, p.minor],
                  memory_bytes=p.total_memory, preflight=telemetry(device))
    check(report["preflight"])
    torch.manual_seed(5060)
    a, b = [torch.randn(SIZE, SIZE, dtype=torch.float16, device="cuda") for _ in range(2)]
    mats = {torch.float16: (a, b), torch.bfloat16: (a.bfloat16(), b.bfloat16())}
    indices = torch.linspace(0, SIZE - 1, 32).long().cuda()
    refs, outputs = {}, {}
    for dtype, (left, right) in mats.items():
        refs[dtype] = left[indices].cpu().double() @ right[:, indices].cpu().double()
        outputs[dtype] = torch.empty_like(left)

    mm = torch.backends.cuda.matmul
    mm.allow_fp16_reduced_precision_reduction = False
    mm.allow_bf16_reduced_precision_reduction = False
    # All permutations balance the position of every mode within a round.
    from itertools import permutations
    for group, order in enumerate(permutations(MODES), start=1):
        for mode in order:
            row = dict(group=group, mode=mode, before=telemetry(device))
            report["samples"].append(row)
            check(row["before"])
            dtype = torch.bfloat16 if mode.startswith("bf16") else torch.float16
            mm.allow_fp16_accumulation = mode == "fp16_allow_half"
            left, right = mats[dtype]
            out = outputs[dtype]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for _ in range(4):
                torch.mm(left, right, out=out)
            start.record()
            for _ in range(BATCH):
                torch.mm(left, right, out=out)
            end.record()
            end.synchronize()
            row["batch_ms"] = start.elapsed_time(end)
            row["after"] = telemetry(device)
            check(row["after"])
            observed = out[indices[:, None], indices].cpu().double()
            error = observed - refs[dtype]
            rel = (error.norm() / refs[dtype].norm()).item()
            row.update(relative_l2=rel, max_abs=error.abs().max().item(),
                       tflops=2 * SIZE**3 * BATCH / row["batch_ms"] / 1e9)
            if not math.isfinite(rel) or rel > 0.05:
                raise RuntimeError(f"Sample accuracy check failed for {mode}: {rel}")
    report["median_tflops"] = {
        mode: statistics.median(r["tflops"] for r in report["samples"] if r["mode"] == mode)
        for mode in MODES
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="new JSON file")
    args = parser.parse_args()
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                  python=platform.python_version(), torch=torch.__version__, cuda_build=torch.version.cuda,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  shape=[SIZE]*3, dense=True, warmups=4, timed_calls=BATCH, seed=5060, samples=[])
    with args.receipt.open("x", encoding="utf-8") as f:
        try:
            measure(report)
            report["status"] = "complete"
            print(report["median_tflops"])
        except BaseException as exc:
            report.update(status="aborted", error=repr(exc))
            raise
        finally:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
