"""Generate or resume the fixed 105 W Phase 7A dataset on the Phase 6 Windows host."""
import argparse
import csv
import ctypes as C
import hashlib
import json
import math
import os
import platform
import random
import time
from contextlib import ExitStack
from pathlib import Path

from legion_power import ROOT, STATE, PowerManager, command, exclusive, read, save
from phase7a_manifest import KINDS, SEED, manifest

DATA = ROOT / "raw/phase7a-pilot"
ROUNDS, EAGER, GRAPH, REPLAYS = 5, 8, 16, 3
SOURCES = ("phase7a.py", "phase7a_candidates.py", "phase7a_manifest.py", "legion_power.py",
           "llt_pilot.py", "power_gemm.py", "lt_search.py", "phase5.py", "transformer_shapes.py",
           "fused_gemm.py", "mma_phase2.py", "benchmark.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Frozen design or operating contract mismatch at {path}")
    else:
        save(path, data)


def prepare(out):
    rows = manifest()
    freeze(out / "manifest.json", rows)
    sources = {n: digest(ROOT / n) for n in SOURCES}
    for path in [ROOT / "llt-results/rankings.csv", ROOT / "raw/llt-pilot/operating-contract.json",
                 *sorted((ROOT / "raw/llt-pilot/block-1/GPU100").glob("*.json"))]:
        sources[path.relative_to(ROOT).as_posix()] = digest(path)
    freeze(out / "design.json", dict(version=1, sources=sources, manifest_sha256=digest(out / "manifest.json"),
                                     seed=SEED, warmup_eager=8, rounds=ROUNDS, eager_calls=EAGER,
                                     graph_nodes=GRAPH, graph_replays=REPLAYS, watts=105,
                                     limited_budget=20, broad_budget=60, workspace_bytes=8*1024**2))
    return rows


def prior_descriptors(lt, software):
    from lt_search import Algo
    from phase7a_candidates import describe
    old = read(ROOT / "raw/llt-pilot/operating-contract.json")["software"]
    if old != software:
        raise ValueError("Archived Phase 6 descriptors require the original software and GPU identity")
    winners = []
    with (ROOT / "llt-results/rankings.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["profile"] == "GPU100" and row["rank"] == "1":
                name = row["case"]
                archive = read(ROOT / f"raw/llt-pilot/block-1/GPU100/{name}.json")
                blob = bytes.fromhex(archive["candidates"][row["tag"]]["blob"])
                if hashlib.sha256(blob).hexdigest()[:16] != row["tag"]:
                    raise ValueError("Archive identity mismatch")
                winners.append((name, describe(lt.dll, Algo.from_buffer_copy(blob))))
    if len(winners) != 6:
        raise ValueError("Missing Phase 6 winner")
    return winners


def register(shape, kind):
    from power_gemm import CASES
    key = shape["shape_id"] + "-" + kind
    CASES[key] = (shape["m"], shape["n"], shape["k"], kind, 68, 0, .0007 if kind == "fp16" else .004)
    return key


def descriptor(p, kind):
    def buffer(tensor):
        ptr = tensor.data_ptr()
        return dict(shape=list(tensor.shape), stride_elements=list(tensor.stride()),
                    pointer_alignment_bytes=ptr & -ptr)
    return dict(x=buffer(p.x), weights=[buffer(w) for w in p.weights], y=buffer(p.y),
                dtype=kind, accumulation="fp32", scale="fp32", output=kind, alpha=1, beta=0,
                epilogue="default", api_order="COL", op_a="T", op_b="N", c_alias_d=True,
                a_ld=p.x.shape[1], b_ld=p.x.shape[1], cd_ld=p.y.shape[1], batch_count=1)


def cooled_sample(manager, pauses, trigger=70, target=65):
    sample = manager.sample(105)
    if sample["temperature_c"] >= trigger:
        start = time.perf_counter()
        history = [sample]
        while sample["temperature_c"] > target:
            if time.perf_counter() - start > 120:
                raise RuntimeError("GPU failed to cool at idle")
            time.sleep(.25)
            sample = manager.sample(105)
            history.append(sample)
        pauses.append(dict(seconds=time.perf_counter()-start, telemetry=history))
    return sample


def time_rounds(manager, ops, seed, pauses):
    import torch
    from phase5 import capture
    rng = random.Random(seed)
    start = time.perf_counter()
    graphs = {}
    for tag, fn in ops.items():
        manager.sample(105)
        graphs[tag] = capture(fn, GRAPH)
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(max(EAGER, REPLAYS) + 1)]
    for mark in marks:
        mark.record()
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - start

    def intervals(count):
        marks[count].record()
        marks[count].synchronize()
        values = [1000 * marks[i].elapsed_time(marks[i+1]) for i in range(count)]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Invalid CUDA event interval")
        return values

    samples = []
    for trial in range(ROUNDS):
        order = list(ops)
        rng.shuffle(order)
        for pos, tag in enumerate(order):
            before = cooled_sample(manager, pauses)
            fn, graph = ops[tag], graphs[tag]
            for i in range(8):
                fn(i)
            for i in range(EAGER):
                marks[i].record()
                fn(i)
            eager = intervals(EAGER)
            graph.replay()
            for i in range(REPLAYS):
                marks[i].record()
                graph.replay()
            graph_us = intervals(REPLAYS)
            samples.append(dict(trial=trial, position=pos, tag=tag, eager_us=eager, graph_us=graph_us,
                                before=before, after=manager.sample(105)))
    return samples, setup_s


def measure(manager, lt, shape, kind, prior, seed):
    import torch
    from llt_pilot import under_load
    from phase7a_candidates import BROAD, LIMITED, collect_pool
    from power_gemm import Problem
    start = time.perf_counter()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    if shape["estimated_device_bytes"] + 512*1024**2 > free:
        raise RuntimeError(f"Insufficient free VRAM for {shape['shape_id']}")
    with ExitStack() as stack:
        p = Problem(stack, lt, register(shape, kind))
        other = KINDS[1 - KINDS.index(kind)]
        peer = Problem(stack, lt, register(shape, other), query_only=True)
        details = descriptor(p, kind)
        pool_start = time.perf_counter()
        records, valid, order, default, catalog = collect_pool(p, peer, kind, prior, seed)
        pool_s = time.perf_counter() - pool_start
        ops = {}
        target = BROAD if shape["broad"] else LIMITED
        validate_start = time.perf_counter()
        for pos, tag in enumerate(order):
            if len(ops) >= target:
                break
            manager.sample(105)
            info, fn = p.bind(valid[tag])
            record = records[tag]
            record["attempt_position"] = pos
            if info:
                record.update({k: v for k, v in info.items() if k != "config"})
            if fn is None:
                record.update(status="rejected", rejected=record.get("rejected", "AlgoCheck on bind"))
                continue
            record.update(status="measured", cohort="limited" if len(ops) < LIMITED else "broad_extra")
            ops[tag] = fn
        if not ops:
            raise RuntimeError("No numerically valid configuration")
        validation_s = time.perf_counter() - validate_start
        probe_tag = default if default in ops else next(iter(ops))
        pauses = []
        cooled_sample(manager, pauses, trigger=66, target=62)
        probe = under_load(manager, 105, ops[probe_tag])
        timing_start = time.perf_counter()
        samples, graph_setup_s = time_rounds(manager, ops, seed, pauses)
        end = manager.limits()
        if set(end.values()) != {105} or manager.selected() != "GPU100" or manager.mode() != "godmode":
            raise RuntimeError("Operating condition changed")
        return dict(shape_id=shape["shape_id"], split=shape["split"], dtype=kind, seed=seed,
                    free_bytes_before=free, total_bytes=total, input_sha256=p.digest,
                    descriptor=details, tolerance=p.tolerance, catalog=catalog, candidates=records,
                    default=default, probe_tag=probe_tag, load_probe=probe, samples=samples, end_limits=end,
                    cooling_pauses=pauses,
                    costs_s=dict(problem_setup=pool_start-start, pool=pool_s, validation=validation_s,
                                 graph_setup=graph_setup_s, timing_with_setup=time.perf_counter()-timing_start,
                                 cooling=sum(v["seconds"] for v in pauses), workload=time.perf_counter()-start))


def collect(out, rows):
    import torch
    from fused_gemm import checked
    from power_gemm import Lt, Sensors
    from transformer_shapes import Environment
    progress_path = out / "progress.json"
    progress = read(progress_path) if progress_path.exists() else dict(receipts={})
    receipts = progress["receipts"]
    plan_id = digest(out / "design.json")
    jobs = []
    for i, s in enumerate(rows):
        for kind in (KINDS if i % 2 == 0 else KINDS[::-1]):
            key = s["shape_id"] + "-" + kind
            path = out / "cases" / (key + ".json")
            if key in receipts:
                if digest(path) != receipts[key]:
                    raise ValueError(f"Checkpoint hash mismatch for {key}")
            else:
                jobs.append((s, kind, key, path, SEED + i*2 + KINDS.index(kind)))
    if not jobs and not (STATE / "restore.json").exists() and progress.get("status") == "complete":
        print(f"Verified {len(receipts)} completed checkpoints")
        return
    env_log = {}
    env = Environment(env_log)
    props = torch.cuda.get_device_properties(0)
    if props.name != "NVIDIA GeForce RTX 5060 Laptop GPU":
        raise ValueError(f"Unexpected GPU {props.name}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with torch.inference_mode(), ExitStack() as stack:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        stack.enter_context(torch.cuda.stream(stream))
        stack.callback(stream.synchronize)
        manager = PowerManager(env.device, Sensors(stack, env.device))
        lt = Lt(stack)
        checked(lt.dll.cublasLtHeuristicsCacheSetCapacity, C.c_size_t(0))
        software = dict(gpu=props.name, uuid=env.device, torch=str(torch.__version__), lt_version=lt.version,
                        driver=env_log["readings"][0]["gpu"]["driver_version"], cuda_build=torch.version.cuda,
                        tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"))
        prior = prior_descriptors(lt, software)
        contract = dict(software=software, scheme=env_log["scheme"], presets=manager.contract,
                        digest=manager.digest, sm_count=props.multi_processor_count, l2_bytes=props.L2_cache_size,
                        compute_capability=[props.major, props.minor], device_bytes=props.total_memory,
                        python=platform.python_version(), windows=platform.platform(), threads=torch.get_num_threads(),
                        cache_capacity=0, prior=dict(prior))
        freeze(out / "contract.json", contract)
        session_id = str(time.time_ns())
        session_file = out / "sessions" / (session_id + ".json")
        session = dict(session_id=session_id, environment=env_log, start_ns=time.time_ns(), plan_id=plan_id)
        try:
            with manager.session() as original:
                session["original"] = original
                save(session_file, session)
                if jobs:
                    session["switched"] = manager.switch("GPU100")
                    save(session_file, session)
                for shape, kind, key, path, seed in jobs:
                    progress.update(status="running", current=key)
                    save(progress_path, progress)
                    log = measure(manager, lt, shape, kind, prior, seed)
                    if command("powercfg", "/getactivescheme") != contract["scheme"]:
                        raise RuntimeError("Windows scheme changed")
                    save(path, dict(session_id=session_id, plan_id=plan_id, **log))
                    receipts[key] = digest(path)
                    save(progress_path, progress)
                    print(f"{len(receipts)}/120 {key}", flush=True)
            session["restored"] = original  # session() verifies mode, remembered preset and both limits
            session["end_ns"] = time.time_ns()
            save(session_file, session)
        except BaseException as exc:
            session.update(error=repr(exc), end_ns=time.time_ns(), recovery_pending=manager.journal.exists())
            save(session_file, session)
            progress.update(status="interrupted", error=repr(exc))
            save(progress_path, progress)
            raise
    save(progress_path, dict(status="complete", receipts=receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    with exclusive(out / "collection.lock"):
        rows = prepare(out)
        if not args.manifest_only:
            collect(out, rows)


if __name__ == "__main__":
    main()
