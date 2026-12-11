"""Run or resume the six-workload LLT pilot. A fresh process owns each power visit."""
import argparse
import ctypes as C
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from legion_power import LIMITS, ROOT, STATE, PowerManager, command, exclusive, read, save


DATA = ROOT / "raw/llt-pilot"
# Phase 5 also used these projection heights. FP32 accumulation is requested
# for every case, with the legacy full-output relative L2 cutoffs.
WORK = {
    "decode32": (32, 4096, 4096, "fp16"),
    "decode32_bf16": (32, 4096, 4096, "bf16"),
    "mid128_fp16": (128, 4096, 4096, "fp16"),
    "mid128_bf16": (128, 4096, 4096, "bf16"),
    "square_fp16": (1536, 1536, 1536, "fp16"),
    "square_bf16": (1536, 1536, 1536, "bf16"),
}
ROUNDS, CALLS, SEED = 6, 12, 60627


def schedule():
    rng = random.Random(SEED)
    names = list(LIMITS)
    rng.shuffle(names)
    # Randomized Latin square: every condition occupies every position once.
    shifts = list(range(len(names)))
    rng.shuffle(shifts)
    return [names[i:] + names[:i] for i in shifts]


def manifest():
    files = ("llt_pilot.py", "legion_power.py", "power_gemm.py", "lt_search.py", "phase5.py",
             "transformer_shapes.py", "fused_gemm.py")
    return dict(schema=1, seed=SEED, rounds=ROUNDS, calls=CALLS, work=WORK, order=schedule(),
                sources={n:hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in files})


def bind_problem(stack, lt, name, software, output):
    from power_gemm import CASES, Problem, signature
    m, n, k, kind = WORK[name]
    CASES[name] = (m, n, k, kind, 68, 0, .0007 if kind == "fp16" else .004)
    p = Problem(stack, lt, name)
    path = output / "configs" / (name + ".json")
    legacy = ROOT / "raw/power-main-configs" / (name + ".json")
    origin = "generated at original mode"
    if path.exists() or legacy.exists():
        source = read(path if path.exists() else legacy)
        if source["software"] != software or source["input_sha256"] != p.digest:
            raise RuntimeError(f"{name} frozen input/software mismatch")
        blobs = [bytes.fromhex(b) for b in source["blobs"]]
        origin = source.get("origin", "Phase 6 power-main-configs")
    else:
        blobs = p.options(p.recommend(), False)
    if not path.exists():
        save(path, dict(case=name, shape=[m,n,k], storage=kind, compute_enum=68, tolerance=p.tolerance,
                        input_sha256=p.digest, software=software, origin=origin, blobs=[b.hex() for b in blobs]))
    return p, {signature(b): b for b in blobs}


def query(p):
    from power_gemm import signature
    answer = p.recommend()
    if len(answer) != 1:
        raise RuntimeError("Expected a top-1 cuBLASLt recommendation")
    return signature(answer[0]), answer[0]


def query_all(problems):
    return {name:query(p) for name,(p,_) in problems.items()}


def under_load(manager, watts, fn):
    import torch
    from phase5 import capture
    graph = capture(fn, 16)
    start = time.monotonic()
    snapshots = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = None
        while True:
            graph.replay()
            torch.cuda.current_stream().synchronize()
            now = time.monotonic()
            if not snapshots or now - previous >= .08:
                snapshots.append(manager.sample(watts))
                previous = now
            if future is None and now - start > .6:
                future = pool.submit(manager.limits)
            if future is not None and future.done():
                limits = future.result()
                if set(limits.values()) != {watts}:
                    raise RuntimeError(f"Full power query under load returned {limits}")
                return dict(full=limits, telemetry=snapshots, end=manager.sample(watts))
            if now - start > 15:
                raise TimeoutError("Under-load power verification timed out")


def measure(manager, watts, p, frozen, recommendations, seed):
    import torch
    rng = random.Random(seed)
    blobs = dict(frozen)
    for tag, blob in recommendations.values():
        blobs[tag] = blob
    candidates, ops = {}, {}
    for tag, blob in blobs.items():
        manager.sample(watts)
        info, fn = p.bind(blob)
        candidates[tag] = info or dict(blob=blob.hex(), rejected="AlgoCheck")
        if fn:
            ops[tag] = fn
    if not set(frozen) & ops.keys() or any(t not in ops for t, _ in recommendations.values()):
        raise RuntimeError("Missing valid kernel or heuristic comparator")
    log = dict(input_sha256=p.digest, locked=list(frozen), candidates=candidates,
               queries={k:v[0] for k,v in recommendations.items()}, samples=[])
    log["load_probe"] = under_load(manager, watts, ops[log["queries"]["fresh"]])
    # Pre-initialize device events. Adjacent marks surround individual GEMMs.
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(CALLS + 1)]
    for mark in marks:
        mark.record()
    torch.cuda.synchronize()
    for trial in range(ROUNDS):
        order = list(ops)
        rng.shuffle(order)
        for position, tag in enumerate(order):
            fn = ops[tag]
            before = manager.sample(watts)
            for i in range(16):
                fn(i)
            for i in range(CALLS):
                marks[i].record()
                fn(i)
            marks[-1].record()
            marks[-1].synchronize()
            after = manager.sample(watts)
            us = [1000 * a.elapsed_time(b) for a,b in zip(marks, marks[1:])]
            if not all(0 < x < float("inf") for x in us):
                raise ValueError("Invalid CUDA event latency")
            log["samples"].append(dict(trial=trial, position=position, tag=tag, calls_us=us,
                                       us=median(us), before=before, after=after))
    log["end_limits"] = manager.limits()
    if set(log["end_limits"].values()) != {watts}:
        raise RuntimeError("Power limit changed during timings")
    return log


def cell(output, block, action):
    import torch
    from fused_gemm import checked
    from power_gemm import Lt, Sensors
    from transformer_shapes import Environment
    watts = LIMITS[action]
    directory = output / f"block-{block}" / action
    run = {}
    env = Environment(run)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with ExitStack() as stack, torch.inference_mode():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        stack.enter_context(torch.cuda.stream(stream))
        stack.callback(stream.synchronize)
        sensors = Sensors(stack, env.device)
        mgr = PowerManager(env.device, sensors)
        lt = Lt(stack)
        software = dict(gpu=run["gpu"], uuid=env.device, torch=str(torch.__version__), lt_version=lt.version,
                        driver=run["readings"][0]["gpu"]["driver_version"], cuda_build=torch.version.cuda,
                        tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"))
        run.update(software=software, python=platform.python_version(), action=action, block=block)
        with mgr.session() as original:
            contract = dict(presets=mgr.contract, digest=mgr.digest, original=original, scheme=run["scheme"],
                            software=software)
            path = output / "operating-contract.json"
            if path.exists() and read(path) != contract:
                raise RuntimeError("Operating contract changed since the pilot started")
            if not path.exists():
                save(path, contract)
            problems = {}
            for name in WORK:
                mgr.sample()
                problems[name] = bind_problem(stack, lt, name, software, output)
            # Clear any discovery queries, enable the default capacity, and
            # prime the same live descriptors at the recorded original power.
            cap = C.c_size_t()
            checked(lt.dll.cublasLtHeuristicsCacheGetCapacity, C.byref(cap))
            if not cap.value:
                raise ValueError("cuBLASLt heuristic cache is disabled")
            setcap = lt.dll.cublasLtHeuristicsCacheSetCapacity
            checked(setcap, C.c_size_t(0))
            checked(setcap, cap)
            initial = query_all(problems)
            repeat = query_all(problems)
            if mgr.limits() != original["limits"]:
                raise RuntimeError("Baseline changed while priming the heuristic cache")
            run.update(cache_capacity=cap.value, original=original, switched=mgr.switch(action))
            if command("powercfg", "/getactivescheme") != run["scheme"]:
                raise RuntimeError("Active Windows power plan changed")
            retained = query_all(problems)
            checked(setcap, C.c_size_t(0))
            try:
                fresh = query_all(problems)
            finally:
                checked(setcap, cap)
            order = list(WORK)
            random.Random(SEED + block * 1000 + watts).shuffle(order)
            run["order"] = order
            for name in order:
                path = directory / (name + ".json")
                if path.exists():
                    continue
                refs = {k:v[name] for k,v in (("initial",initial),("repeat",repeat),
                                                ("cached",retained),("fresh",fresh))}
                p, frozen = problems[name]
                log = measure(mgr, watts, p, frozen, refs, SEED + block * 10000 + watts * 10 + order.index(name))
                if mgr.selected() != action or mgr.mode() != "godmode" or command("powercfg", "/getactivescheme") != run["scheme"]:
                    raise RuntimeError("LLT mode, preset, or power scheme changed")
                save(path, dict(case=name, block=block, action=action, contract=mgr.digest, start=run["start"], **log))
            run["end"] = mgr.sample(watts)
        save(directory / "complete.json", dict(**run, restored=original))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DATA)
    p.add_argument("--cell", nargs=2, metavar=("BLOCK","ACTION"), help=argparse.SUPPRESS)
    p.add_argument("--recover", action="store_true", help="Restore a pending controller journal and exit")
    args = p.parse_args()
    output = args.output.resolve()
    if args.recover:
        import torch
        from power_gemm import Sensors
        with exclusive(STATE / "device.lock"), ExitStack() as stack:
            uuid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
            PowerManager(uuid, Sensors(stack, uuid)).recover()
        return
    if args.cell:
        cell(output, int(args.cell[0]), args.cell[1])
        return
    with exclusive(STATE / "pilot.lock"):
        plan = json.loads(json.dumps(manifest()))
        path = output / "design.json"
        if path.exists() and read(path) != plan:
            raise RuntimeError("Design/source changed. Use a new destination for a new experiment.")
        if not path.exists():
            save(path, plan)
        for block, actions in enumerate(plan["order"], 1):
            for action in actions:
                directory = output / f"block-{block}" / action
                if (directory / "complete.json").exists() and all((directory / (n + ".json")).exists() for n in WORK):
                    continue
                print(f"Block {block}/5: {action}", flush=True)
                state = dict(block=block, action=action, status="running")
                save(output / "progress.json", state)
                try:
                    subprocess.run([sys.executable, __file__, "--output", str(output), "--cell", str(block), action],
                                   check=True)
                except BaseException as exc:
                    save(output / "progress.json", dict(state, status="interrupted", error=repr(exc),
                                                        recovery_pending=(STATE / "restore.json").exists()))
                    raise
        save(output / "progress.json", dict(status="complete", visits=25, cases=25*len(WORK)))


if __name__ == "__main__":
    main()
