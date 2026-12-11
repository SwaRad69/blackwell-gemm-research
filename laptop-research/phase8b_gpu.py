"""Authorized Phase 8B backend using the pinned Phase 8A user-space GEMM path."""

import ctypes as C
import os
import platform
import time
from contextlib import ExitStack

from legion_power import PowerManager, STATE, save
from phase7h_cache import EXACT, UNVERIFIED, CONFIG_FIELDS, Configuration, ExecutionCache, ExecutionKey, ValidationEvidence
from phase8a import DISTRIBUTIONS, SafetyAbort, ThermalGate, digest, rng_for
from phase8a_gpu import Runtime, idle_limits, timed, transaction_under_device_lock
from phase8b import ARMS, COLLECTION, DISPATCH_CALLS, SEEDS, dispatch_schedule, preparation_order, workload_order
from phase8b_analysis import policies, strict_fallback


class FinalRuntime(Runtime):
    preflight_preparation = None

    def prepare_arm(self, arm, target, peer, shape):
        result = super().prepare_arm(arm, target, peer, shape)
        if self.preflight_preparation is None:
            self.preflight_preparation = result[2]["prep_us"]
        return result

    def prepare(self, arm, shape):
        self.gate.checked(105)
        with ExitStack() as stack:
            layout = {}
            target = timed(layout, "target_layout_us", lambda: self.problem(stack, shape, "bf16"))
            peer = (timed(layout, "peer_layout_us", lambda: self.problem(stack, shape, "fp16"))
                    if arm.startswith("union") else None)
            order, candidates, evidence = self.prepare_arm(arm, target, peer, shape)
            evidence["prep_us"].update(layout)
        self.gate.checked(105)
        return dict(arm=arm, order=order, **evidence), candidates

    def validate_pool(self, problem, shape, measurements, seed):
        bindings = {}
        for key in sorted(measurements):
            candidate = measurements[key]
            launch, bind_us = self.gate.run(lambda: self.bind(problem, candidate))
            candidate.update(bind_us=bind_us, bind_failed=launch is None, validation={}, validation_us=0.,
                             graph_round_us=[], round_wall_us=[], rounds=[])
            if launch is not None:
                bindings[key] = launch
        inputs = {}
        for name in DISTRIBUTIONS:
            inputs[name] = self.stage_input(problem, shape, name)
            order = sorted(measurements)
            rng_for(seed, f"validation/{name}").shuffle(order)
            for key in order:
                candidate = measurements[key]
                checks = []
                for address in range(2):
                    launch = bindings.get(key)
                    if launch is None:
                        detail, elapsed = dict(status="bind_check_failed", max_abs=None, relative_l2=None), 0.
                    else:
                        detail, elapsed = self.gpu_batch(lambda: self.validate(problem, launch, address))
                    checks.append(dict(weight_index=address, wall_us=elapsed, **detail))
                    candidate["validation_us"] += elapsed
                candidate["validation"][name] = checks
        for candidate in measurements.values():
            candidate["eligible"] = all(c["status"] == "passed" for group in candidate["validation"].values() for c in group)
        return inputs, {key: launch for key, launch in bindings.items() if measurements[key]["eligible"]}

    def prepared_launch(self, p, shape, choice, candidate, launch, inputs):
        fields, actual = self.cache_fields(p, shape, choice["arm"], choice["requested_k"])
        if choice["arm"] == "union_prior":
            fields["selector"]["prior_sha256"] = self.lock["prior_sha256"]
        elapsed = {}
        key = timed(elapsed, "key_build_us", lambda: ExecutionKey.build(**fields))
        cfg = Configuration.bind(key, public_tuple=[candidate["config"][f] for f in CONFIG_FIELDS],
                                 workspace_bytes=candidate["workspace"], required_alignment=actual,
                                 opaque_hex=candidate["blob"])
        cache = ExecutionCache()
        cache.put(key, cfg)
        for name, item in inputs.items():
            checks = candidate["validation"][name]
            cache.record(key, cfg, ValidationEvidence(item["input_sha256"], name, "CPU FP64 full output",
                         max(c["relative_l2"] for c in checks), max(c["max_abs"] for c in checks), p.tolerance,
                         tuple(candidate["graph_round_us"]) if name == "normal" else ()))
        args = key, actual, fields["workspace_bytes"]
        normal = inputs["normal"]["input_sha256"]
        unseen = cache.lookup(*args, "0"*64, p.tolerance)
        if unseen.status != UNVERIFIED:
            raise RuntimeError("Changed input needs its own validation")

        def lookup():
            found = cache.lookup(*args, normal, p.tolerance)
            if found.status != EXACT or found.configuration != cfg:
                raise RuntimeError("Prepared lookup did not recover the exact validated configuration")

        _, wall = self.gate.run(lambda: [lookup() for _ in range(32)])
        choice["dispatch_preparation"] = dict(**elapsed, prepared_lookup_us=wall/32, key_digest=key.digest,
                                               lookup_status=EXACT, unseen_lookup=unseen.status)

        def cached(i):
            lookup()
            launch(i)

        return cached

    def dispatch_blocks(self, p, shape, choices, measurements, launches, inputs, seed):
        cached = {}
        owners = {}
        for choice in choices:
            blob = choice["selected"]
            if blob:
                run = self.prepared_launch(p, shape, choice, measurements[blob], launches[blob], inputs)
                if blob not in cached:
                    cached[blob] = run
                    owners[blob] = choice["arm"]
        rows = {blob: dict(lookup_arm=owners[blob], pairs=[]) for blob in cached}
        start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))

        def block(run):
            start.record()
            for i in range(DISPATCH_CALLS):
                run(i)
            end.record()
            end.synchronize()

        for trial, position, blob, modes in dispatch_schedule(seed, cached):
            pair = dict(trial=trial, position=position, order=list(modes))
            for mode in modes:
                run = launches[blob] if mode == "direct" else cached[blob]
                _, wall = self.gpu_batch(lambda: block(run))
                event = start.elapsed_time(end) * 1000
                if not 0 < event < float("inf"):
                    raise RuntimeError("Invalid dispatch event interval")
                pair[mode] = dict(calls=DISPATCH_CALLS, cuda_event_total_us=event, synchronized_wall_total_us=wall)
            rows[blob]["pairs"].append(pair)
        return rows

    def workload(self, shape, seed, arm_order, prepared_checkpoint):
        from phase7a import descriptor

        with ExitStack() as stack:
            shared = {}
            p = timed(shared, "execution_layout_us", lambda: self.problem(stack, shape, "bf16"))
            _, allocate_us = self.gpu_batch(lambda: self.allocate(p, shape))
            passes = {"first": [], "repeat": [], "strict_fallback": []}
            measurements = {}
            for kind, order in (("first", arm_order), ("repeat", arm_order[::-1])):
                for arm in order:
                    record, candidates = self.prepare(arm, shape)
                    passes[kind].append(record)
                    prepared_checkpoint(passes)
                    if kind == "first":
                        for blob, candidate in candidates.items():
                            old = measurements.setdefault(blob, dict(candidate))
                            if any(old[field] != candidate[field] for field in ("tag", "workspace", "strict")):
                                raise SafetyAbort("Opaque configuration metadata changed")
            arms = {row["arm"]: row for row in passes["first"]}
            if set(arms["union_prior"]["order"]) != set(arms["union_full"]["order"]):
                raise SafetyAbort("Primary prior and full-search API candidate sets differ")
            if strict_fallback(arms):
                record, fallback = self.prepare("native_only", shape)
                passes["strict_fallback"].append(record)
                prepared_checkpoint(passes)
                if not fallback.keys() <= set(arms["union_full"]["order"]):
                    raise SafetyAbort("Strict native fallback differs from the native subset of the union")
            inputs, launches = self.validate_pool(p, shape, measurements, seed)
            if any(row["input_sha256"] != self.lock["input_sha256"][shape["shape_id"]][name] for name, row in inputs.items()):
                raise SafetyAbort("Frozen BF16 operand hash differs")
            primary = self.stage_input(p, shape, "normal")
            self.timings(launches, measurements, seed, lambda _: None)
            result = policies(passes, measurements)
            dispatch = self.dispatch_blocks(p, shape, result, measurements, launches, inputs, seed)
            return dict(shape_id=shape["shape_id"], precision="bf16", descriptor=descriptor(p, "bf16"),
                        allocation_us=allocate_us, **shared, preparations=passes, measurements=measurements,
                        inputs=inputs, primary_reload=primary, policy_results=result, prepared_dispatch=dispatch)


def verify_environment(torch, contract, env, record):
    properties = torch.cuda.get_device_properties(0)
    software = dict(gpu=properties.name, uuid=env.device, torch=str(torch.__version__),
                    driver=record["readings"][0]["gpu"]["driver_version"], cuda_build=torch.version.cuda,
                    tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"))
    expected = {key: value for key, value in contract["software"].items() if key != "lt_version"}
    if (software != expected or record["scheme"] != contract["scheme"]
            or properties.multi_processor_count != contract["sm_count"] or properties.L2_cache_size != contract["l2_bytes"]
            or properties.total_memory != contract["device_bytes"]
            or [properties.major, properties.minor] != contract["compute_capability"]
            or platform.python_version() != contract["python"] or platform.platform() != contract["windows"]):
        raise SafetyAbort("Device, software or Windows contract differs")


def run_session(session, folder, verified, checkpoint):
    lock, lock_sha, shapes, contract = verified
    costs = session["cold_initialization_us"]

    def backend():
        import torch
        from fused_gemm import checked
        from power_gemm import Lt, Sensors
        from transformer_shapes import Environment

        return torch, checked, Lt, Sensors, Environment

    torch, checked, Lt, Sensors, Environment = timed(costs, "backend_import", backend)
    with ExitStack() as sensors_stack:
        uuid = contract["software"]["uuid"]
        manager = timed(costs, "sensors_and_preset_audit", lambda: PowerManager(uuid, Sensors(sensors_stack, uuid)))
        gate = ThermalGate(manager.sample)
        session["admission_telemetry"] = gate.history
        if manager.digest != contract["digest"] or manager.contract != contract["presets"]:
            raise SafetyAbort("Archived LLT preset contract differs")
        session["start_temperature_samples"] = gate.start_samples(None)
        environment = {}
        env = timed(costs, "cuda_and_environment_discovery", lambda: Environment(environment))
        verify_environment(torch, contract, env, environment)
        session["environment"] = environment
        torch.set_num_threads(contract["threads"])
        gate.checked(None, preflight=True)
        try:
            with transaction_under_device_lock(manager, session, checkpoint):
                original = session["original"]
                if (original["mode"], original["preset"], original["limits"]) != (
                    "performance", "GPU100", {"current_w": 115, "requested_w": 115}
                ):
                    raise SafetyAbort("Original Performance/GPU100/115 W condition differs")
                gate.require_time()
                session["switched"] = manager.switch("GPU100")
                session["phase"] = "preflight"
                active_start = len(gate.history)
                session["preset_temperature_samples"] = gate.start_samples(105, preflight=True)
                with torch.inference_mode(), ExitStack() as stack:
                    previous = torch.cuda.current_stream()
                    stream = timed(costs, "stream_create", torch.cuda.Stream)
                    stack.enter_context(torch.cuda.stream(stream))
                    stream.wait_stream(previous)
                    try:
                        lt = timed(costs, "lt_handle_and_scratch", lambda: Lt(stack))
                    except BaseException:
                        stream.synchronize()
                        raise
                    stack.callback(stream.synchronize)
                    if lt.version != contract["software"]["lt_version"]:
                        raise SafetyAbort("cuBLASLt version differs")
                    timed(costs, "disable_heuristic_cache",
                          lambda: checked(lt.dll.cublasLtHeuristicsCacheSetCapacity, C.c_size_t(0)))
                    runtime = FinalRuntime(torch, lt, gate, contract, lock, lock_sha, None)
                    checkpoint()
                    pre = idle_limits(manager, contract, gate, stream.synchronize, preflight=True)
                    gate.start_samples(105, preflight=True)
                    pulse = timed(costs, "bounded_preflight", lambda: runtime.preflight(lock["preflight_anchor"]))
                    post = idle_limits(manager, contract, gate, stream.synchronize, preflight=True)
                    session["preflight"] = dict(**pulse, full_before=pre, full_after=post, telemetry=gate.history[active_start:],
                                                cooling=list(gate.cooling), native_preparation_us=runtime.preflight_preparation)
                    session.pop("admission_telemetry")
                    checkpoint()
                    label = session["label"]
                    for index, key in enumerate(session["workload_order"]):
                        gate.history.clear()
                        gate.cooling.clear()
                        sample_started = gate.sample_wall_us
                        began = time.perf_counter_ns()
                        session.update(phase="workload", current=key)
                        checkpoint()

                        def preserve_preparation(passes):
                            session["incomplete_preparation"] = {
                                name: [dict(arm=r["arm"], prep_us=r["prep_us"]) for r in seq] for name, seq in passes.items()
                            }
                            checkpoint()

                        before = idle_limits(manager, contract, gate, stream.synchronize)
                        seed = rng_for(SEEDS[label], key).getrandbits(64)
                        result = runtime.workload(shapes[key], seed, preparation_order(lock, label, key), preserve_preparation)
                        after = idle_limits(manager, contract, gate, stream.synchronize)
                        path = folder / "cases" / (key + ".json")
                        save(path, dict(**result, lock_sha256=lock_sha, session_id=session["session_id"], index=index,
                                        full_before=before, full_after=after, telemetry=list(gate.history),
                                        passive_cooling=list(gate.cooling), safety_sample_us=gate.sample_wall_us-sample_started,
                                        workload_wall_us=(time.perf_counter_ns()-began)/1000))
                        session["case_hashes"][key] = digest(path)
                        session.pop("incomplete_preparation", None)
                        checkpoint()
                        print(f"Phase 8B {label} {index+1}/40 checkpointed", flush=True)
        except BaseException:
            session["telemetry_before_failure"] = gate.history
            session["cooling_before_failure"] = gate.cooling
            raise


def collect(label, verified, approval_sha, a_sha):
    folder = COLLECTION / label
    folder.mkdir(parents=True)
    lock, lock_sha, _, _ = verified
    session = dict(label=label, seed=SEEDS[label], lock_sha256=lock_sha, approval_sha256=approval_sha,
                   session_a_sha256=a_sha, session_id=str(time.time_ns()), start_time_ns=time.time_ns(),
                   process_id=os.getpid(), status="in_progress", phase="admission", case_hashes={},
                   cold_initialization_us={}, workload_order=workload_order(lock, label))

    def checkpoint():
        save(folder / "session.json", session)

    checkpoint()
    try:
        run_session(session, folder, verified, checkpoint)
    except BaseException as exc:
        session.update(status="interrupted", end_time_ns=time.time_ns(), error=repr(exc),
                       recovery_pending=(STATE / "restore.json").exists() or (STATE / "restore.json.tmp").exists())
        save(COLLECTION / "safety-stop.json", dict(label=label, phase=session["phase"], current=session.get("current"),
                                                   lock_sha256=lock_sha, reason=repr(exc), time_ns=time.time_ns()))
        checkpoint()
        raise
    session.update(status="complete", phase="restored", recovery_pending=False, end_time_ns=time.time_ns())
    session.pop("current", None)
    checkpoint()
