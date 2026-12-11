"""Collect the Phase 7B cohorts serially with the Phase 7A power and timing contract."""

import argparse
import ctypes as C
import os
import platform
import time
from contextlib import ExitStack

from legion_power import ROOT, STATE, PowerManager, command, exclusive, read, save
from phase7a import (DATA, EAGER, GRAPH, REPLAYS, ROUNDS, SOURCES, cooled_sample, descriptor,
                     digest, freeze, prior_descriptors, register, time_rounds)
from phase7a_manifest import KINDS
from phase7b_manifest import SEED, cohorts, expand


RAW = ROOT / "raw"
BUDGETS = dict(development=60, repeat=20, final=120)
LIMITED = 20
STOP = RAW / "phase7b-safety-stop.json"


def cohort_path(cohort):
    return RAW / f"phase7b-{cohort}"


def prepare():
    archived, added, _ = expand()
    cohorts_for_run = cohorts()
    manifest_path = RAW / "phase7b-manifest.json"
    freeze(manifest_path, archived + added)
    phase7a_design = read(DATA / "design.json")
    if digest(DATA / "manifest.json") != phase7a_design["manifest_sha256"]:
        raise ValueError("Phase 7A manifest integrity check failed")
    original_sources = set(SOURCES) | set(phase7a_design["sources"])
    current_sources = {name: digest(ROOT / name) for name in sorted(original_sources)}
    if current_sources != phase7a_design["sources"]:
        raise ValueError("Phase 7A source or discovery archive differs from the verified benchmark design")
    current_sources.update({name: digest(ROOT / name) for name in ("phase7b.py", "phase7b_manifest.py")})
    for label, rows in cohorts_for_run.items():
        out = cohort_path(label)
        freeze(out / "manifest.json", rows)
        freeze(out / "design.json", dict(
            version=2, cohort=label, sources=current_sources, seed=SEED,
            manifest_sha256=digest(out / "manifest.json"), complete_manifest_sha256=digest(manifest_path),
            phase7a_design_sha256=digest(DATA / "design.json"), warmup_eager=8, rounds=ROUNDS,
            eager_calls=EAGER, graph_nodes=GRAPH, graph_replays=REPLAYS, watts=105,
            limited_budget=LIMITED, broad_budget=BUDGETS[label], workspace_bytes=8*1024**2,
            validation_cooling_c=[64, 60], sustained_probe_cooling_c=[62, 58],
            block_cooling_c=[70, 65], hard_stop_c=80, timing_seed_xor=SEED if label == "repeat" else 0))
    return cohorts_for_run


def measure(manager, lt, shape, kind, prior, seed, design):
    import torch
    from llt_pilot import under_load
    from phase7a_candidates import collect_pool
    from power_gemm import Problem

    start = time.perf_counter()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    if shape["estimated_device_bytes"] + 512*1024**2 > free:
        raise RuntimeError(f"Insufficient free VRAM for {shape['shape_id']}")
    pauses = []
    cooled_sample(manager, pauses, *design["validation_cooling_c"])
    with ExitStack() as stack:
        problem = Problem(stack, lt, register(shape, kind))
        peer_kind = KINDS[1 - KINDS.index(kind)]
        peer = Problem(stack, lt, register(shape, peer_kind), query_only=True)
        details = descriptor(problem, kind)
        pool_start = time.perf_counter()
        records, valid, order, default, catalog = collect_pool(problem, peer, kind, prior, seed)
        validation_start = time.perf_counter()
        ops = {}
        target = design["broad_budget"] if shape["broad"] else design["limited_budget"]
        for pos, tag in enumerate(order):
            if len(ops) >= target:
                break
            cooled_sample(manager, pauses, *design["validation_cooling_c"])
            info, fn = problem.bind(valid[tag])
            manager.sample(105)
            record = records[tag]
            record["attempt_position"] = pos
            if info:
                record.update({key: value for key, value in info.items() if key != "config"})
            if fn is None:
                record.update(status="rejected", rejected=record.get("rejected", "AlgoCheck on bind"))
                continue
            record.update(status="measured", cohort="limited" if len(ops) < LIMITED else "broad_extra")
            ops[tag] = fn
        if not ops:
            raise RuntimeError("No numerically valid configuration")
        validation_s = time.perf_counter() - validation_start
        probe_tag = default if default in ops else next(iter(ops))
        cooled_sample(manager, pauses, *design["sustained_probe_cooling_c"])
        probe = under_load(manager, 105, ops[probe_tag])
        timing_start = time.perf_counter()
        timing_seed = seed ^ design["timing_seed_xor"]
        samples, graph_setup_s = time_rounds(manager, ops, timing_seed, pauses)
        end = manager.limits()
        if set(end.values()) != {105} or manager.selected() != "GPU100" or manager.mode() != "godmode":
            raise RuntimeError("Operating condition changed")
        return dict(shape_id=shape["shape_id"], split=shape["split"], dtype=kind, seed=seed,
                    timing_seed=timing_seed, requested_candidate_budget=target, ordered_proposals=len(order),
                    free_bytes_before=free, total_bytes=total, input_sha256=problem.digest,
                    descriptor=details, tolerance=problem.tolerance, catalog=catalog, candidates=records,
                    default=default, probe_tag=probe_tag, load_probe=probe, samples=samples, end_limits=end,
                    cooling_pauses=pauses,
                    costs_s=dict(problem_setup=pool_start-start, pool=validation_start-pool_start,
                                 validation=validation_s, graph_setup=graph_setup_s,
                                 timing_with_setup=time.perf_counter()-timing_start,
                                 cooling=sum(v["seconds"] for v in pauses), workload=time.perf_counter()-start))


def collect(cohort, rows):
    import torch
    from fused_gemm import checked
    from power_gemm import Lt, Sensors
    from transformer_shapes import Environment

    out = cohort_path(cohort)
    progress_path = out / "progress.json"
    progress = read(progress_path) if progress_path.exists() else dict(receipts={})
    receipts = progress["receipts"]
    design_path = out / "design.json"
    design, plan_id = read(design_path), digest(design_path)
    all_rows = read(RAW / "phase7b-manifest.json")
    offsets = {s["shape_id"]: index for index, s in enumerate(all_rows)}
    jobs = []
    expected = set()
    for s in rows:
        i = offsets[s["shape_id"]]
        for kind in (KINDS if i % 2 == 0 else KINDS[::-1]):
            key = s["shape_id"] + "-" + kind
            path = out / "cases" / (key + ".json")
            expected.add(key)
            if key in receipts:
                if digest(path) != receipts[key] or read(path)["plan_id"] != plan_id:
                    raise ValueError(f"Checkpoint integrity mismatch for {key}")
            else:
                jobs.append((s, kind, key, path, SEED + i*2 + KINDS.index(kind)))
    if not receipts.keys() <= expected:
        raise ValueError("Checkpoint has receipts outside the frozen cohort")
    if not jobs and not (STATE / "restore.json").exists() and progress.get("status") == "complete":
        print(f"Verified {len(receipts)} completed {cohort} checkpoints")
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
        if contract != read(DATA / "contract.json"):
            raise ValueError("Phase 7B operating contract differs from verified Phase 7A stack")
        freeze(out / "contract.json", contract)
        session_id = str(time.time_ns())
        session_path = out / "sessions" / (session_id + ".json")
        session = dict(session_id=session_id, environment=env_log, start_ns=time.time_ns(), plan_id=plan_id)
        original = None
        try:
            with manager.session() as original:
                session["original"] = original
                save(session_path, session)
                if jobs:
                    session["switched"] = manager.switch("GPU100")
                    save(session_path, session)
                for shape, kind, key, path, seed in jobs:
                    progress.update(status="running", current=key)
                    progress.pop("error", None)
                    save(progress_path, progress)
                    log = measure(manager, lt, shape, kind, prior, seed, design)
                    if command("powercfg", "/getactivescheme") != contract["scheme"]:
                        raise RuntimeError("Windows scheme changed")
                    if path.exists():
                        raise ValueError(f"Unindexed raw receipt must be reconciled before replacing it: {path}")
                    save(path, dict(session_id=session_id, plan_id=plan_id, **log))
                    receipts[key] = digest(path)
                    save(progress_path, progress)
                    print(f"{cohort} {len(receipts)}/{len(expected)} {key}", flush=True)
        except BaseException as exc:
            session.update(error=repr(exc), end_ns=time.time_ns(), recovery_pending=manager.journal.exists())
            if original and not session["recovery_pending"]:
                session["restored"] = original
            cause, causes = exc, []
            while cause is not None:
                causes.append(str(cause))
                cause = cause.__context__
            session["error_chain"] = causes
            if any(any(flag in cause for flag in ("thermal stop", "failed to cool", "Hardware power brake"))
                   for cause in causes):
                save(STOP, dict(cohort=cohort, current=progress.get("current"), session_id=session_id,
                                reasons=causes, recovery_pending=session["recovery_pending"]))
            save(session_path, session)
            progress.update(status="interrupted", error=repr(exc))
            save(progress_path, progress)
            raise
        session.update(restored=original, end_ns=time.time_ns())
        save(session_path, session)
    save(progress_path, dict(status="complete", receipts=receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=(*BUDGETS, "manifest"))
    args = parser.parse_args()
    # Serialize Phase 7B invocations before even initializing CUDA. PowerManager
    # also acquires the previous phases' shared device lock for the transaction.
    with exclusive(RAW / "phase7b.lock"):
        rows = prepare()
        if args.cohort == "manifest":
            print(f"Frozen 200 shapes. Collection counts: {[(k, len(v)) for k, v in rows.items()]}")
            return
        if STOP.exists():
            raise RuntimeError(f"Collection halted by the saved safety stop at {STOP}")
        collect(args.cohort, rows[args.cohort])


if __name__ == "__main__":
    main()
