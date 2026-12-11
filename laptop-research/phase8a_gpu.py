"""Authorized-only Phase 8A backend using the archived Phase 7 user-space GEMM path."""

import ctypes as C
import hashlib
import math
import os
import platform
import time
from contextlib import ExitStack, contextmanager
from statistics import median

from legion_power import PowerManager, STATE, command, read, save
from phase8a import (ARMS, BUDGETS, DISTRIBUTIONS, GRAPH_NODES, MAX_POOL, PULSE_SECONDS, SESSION_SEEDS,
                     SafetyAbort, ThermalGate, digest, historical_positions, identity, pulse_preflight, rng_for,
                     select_policy, timing_terms)
from phase7h_cache import EXACT, STRICT, UNVERIFIED, VENDOR, Configuration, ExecutionCache, ExecutionKey, ValidationEvidence


@contextmanager
def transaction_under_device_lock(manager, session, checkpoint):
    """Use the existing durable recovery journal under the caller's shared lock."""
    if manager.journal.exists():
        raise RuntimeError("A previous restoration journal requires separate review")
    try:
        original = manager.snapshot()
    except Exception as exc:
        raise SafetyAbort(f"Unable to verify the original operating contract: {exc}") from exc
    save(manager.journal, original)
    try:
        session["original"] = original
        checkpoint()
        yield
    finally:
        manager.recover()
        if manager.journal.exists():
            raise RuntimeError("Restoration left a pending journal")
        session["restored"] = original


def timed(costs, field, operation):
    start = time.perf_counter_ns()
    answer = operation()
    costs[field] = (time.perf_counter_ns() - start) / 1000
    return answer


def idle_limits(manager, contract, gate, synchronize, *, preflight=False):
    try:
        synchronize()
    except Exception as exc:
        raise SafetyAbort(f"Unable to establish an idle stream for the power query: {exc}") from exc
    gate.checked(105, preflight=preflight)
    try:
        full = manager.limits()
        matched = (full == {"current_w": 105, "requested_w": 105} and manager.selected() == "GPU100"
                   and manager.mode() == "godmode" and command("powercfg", "/getactivescheme") == contract["scheme"])
    except Exception as exc:
        raise SafetyAbort(f"Unable to verify the idle operating contract: {exc}") from exc
    if not matched:
        raise SafetyAbort(f"The verified 105 W operating contract changed: {full}")
    gate.checked(105, preflight=preflight)
    return full


class Runtime:
    def __init__(self, torch, lt, gate, contract, lock, lock_sha, model):
        self.torch, self.lt, self.gate, self.contract = torch, lt, gate, contract
        self.lock, self.lock_sha, self.model = lock, lock_sha, model

    def synchronize(self):
        self.torch.cuda.current_stream().synchronize()

    def gpu_batch(self, operation, *, preflight=False):
        return self.gate.run(operation, preflight=preflight, on_error=self.synchronize)

    def problem(self, stack, shape, kind):
        from phase7a import register
        from power_gemm import Problem

        return Problem(stack, self.lt, register(shape, kind), query_only=True)

    def allocate(self, problem, shape):
        torch = self.torch
        m, n, k = (shape[key] for key in "mnk")
        free, _ = torch.cuda.mem_get_info()
        if free < shape["estimated_device_bytes"] + 512 * 1024**2:
            raise SafetyAbort("GPU free memory below the archived estimate plus 512 MiB")
        problem.x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
        problem.weights = tuple(torch.empty((n, k), dtype=torch.bfloat16, device="cuda") for _ in range(2))
        problem.y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        problem.ref = torch.empty((m, n), dtype=torch.float64, device="cuda")
        problem.alpha, problem.beta = C.c_float(1), C.c_float(0)
        if any(buf.data_ptr() % 256 for buf in (problem.x, *problem.weights, problem.y, self.lt.scratch)):
            raise SafetyAbort("Buffer or scratch alignment differs from the archived requirement")
        self.synchronize()

    def stage_input(self, p, shape, distribution, *, preflight=False):
        torch = self.torch
        seed = DISTRIBUTIONS[distribution]
        start = time.perf_counter_ns()
        gen = torch.Generator().manual_seed(seed)
        dims = [(shape[key], shape["k"]) for key in ("m", "n")]
        if distribution == "uniform":
            inputs = [torch.rand(s, generator=gen).mul_(2).sub_(1).mul_(math.sqrt(3)) for s in dims]
        else:
            inputs = [torch.randn(s, generator=gen) for s in dims]
            if distribution == "column_scaled_normal":
                scales = torch.tensor([.25, .5, 1., 2., 4.]).repeat((shape["k"]+4)//5)[:shape["k"]]
                inputs = [x * scales for x in inputs]
        x, w = (operand.to(torch.bfloat16) for operand in inputs)
        sha = hashlib.sha256()
        for operand in (x, w):
            sha.update(memoryview(operand.view(torch.uint8).numpy()))
        input_sha = sha.hexdigest()
        if distribution == "normal" and input_sha != shape["archived_input_sha256"]:
            raise ValueError("Primary BF16 input differs from its Phase 7 archive")
        ref = x.double() @ w.double().T
        norm = float(ref.norm().item())
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid FP64 reference norm")
        cpu = (time.perf_counter_ns() - start) / 1000

        def upload():
            p.x.copy_(x)
            for dst in p.weights:
                dst.copy_(w)
            p.ref.copy_(ref)
            torch.cuda.current_stream().synchronize()

        _, copy_us = self.gpu_batch(upload, preflight=preflight)
        p.refnorm = norm
        return dict(input_sha256=input_sha, distribution=distribution, seed=seed,
                    input_and_cpu_reference_us=cpu, upload_us=copy_us)

    def prepare_arm(self, arm, target, peer, shape):
        from lt_search import Algo
        from phase7a_candidates import check, describe, reconstruct, signature, strict

        def queries(problem, count_only=False):
            first = problem.recommend(1)
            pool = first if count_only else list(dict.fromkeys(first + problem.recommend(32) + problem.recommend(32, 0)))
            return first, pool

        costs, report = {}, {}
        first, native = timed(costs, "native_query_us", lambda: queries(target, arm == "vendor"))
        if arm == "vendor":
            if len(first) != 1:
                return [], {}, dict(prep_us=costs, outcomes=[], unavailable="exact top-one query gave no blob")
            blob = first[0]
            cfg = timed(costs, "descriptor_read_us", lambda: describe(self.lt.dll, Algo.from_buffer_copy(blob)))
            outcome = timed(costs, "target_check_us", lambda: check(target, Algo.from_buffer_copy(blob)))
            key = identity(blob)
            candidate = dict(tag=signature(cfg), config=cfg, strict=strict(cfg), **outcome,
                             native_rank=0, native_ranks=[0], peer_ranks=[], blob=blob.hex())
            if outcome["status"] != "checked":
                return [], {}, dict(prep_us=costs, outcomes=[candidate], unavailable="vendor target check failed")
            return [key], {key: candidate}, dict(prep_us=costs, outcomes=[candidate])
        peer_blobs = [] if arm == "native_only" else timed(costs, "peer_query_us", lambda: queries(peer)[1][:8])

        def memberships():
            tuples = {}
            for origin, blobs in (("native", native), ("peer", peer_blobs)):
                for rank, blob in enumerate(blobs):
                    cfg = describe(self.lt.dll, Algo.from_buffer_copy(blob))
                    entry = tuples.setdefault(signature(cfg), dict(config=cfg, native_ranks=[], peer_ranks=[]))
                    entry[f"{origin}_ranks"].append(rank)
            return tuples

        tuples = timed(costs, "descriptor_read_and_dedup_us", memberships)
        if len(tuples) > MAX_POOL:
            raise SafetyAbort("Restricted pool exceeded its proposal bound")

        def checked_candidates():
            candidates, outcomes = {}, []
            for tag, prospect in sorted(tuples.items()):
                cfg = prospect["config"]
                row = dict(**prospect, tag=tag, strict=strict(cfg),
                           native_rank=min(prospect["native_ranks"], default=2**31-1))
                if row["strict"]:
                    algo, outcome = reconstruct(target, "bf16", cfg)
                    row.update(outcome)
                    if outcome["status"] == "checked":
                        blob = bytes(algo)
                        row["blob"] = blob.hex()
                        candidates[identity(blob)] = row
                else:
                    row["status"] = "strict_reduction_excluded"
                outcomes.append(row)
            return candidates, outcomes

        candidates, outcomes = timed(costs, "target_reconstruct_check_us", checked_candidates)
        ids = sorted(candidates, key=lambda key: (candidates[key]["tag"], key))
        report.update(prep_us=costs, outcomes=outcomes)
        if not ids:
            return ids, candidates, report

        def fixed(key):
            row = candidates[key]
            from phase7h_cache import CONFIG_FIELDS
            return (max(1, row["config"]["split"]), row["workspace"],
                    *(row["config"][f] for f in CONFIG_FIELDS), row["tag"], key)

        if arm == "union_D":
            import numpy as np
            from phase7a_analysis import features
            from phase7ml_data import FEATURE_NAMES

            def feature_matrix():
                matrix = []
                for key in ids:
                    row = candidates[key]
                    values = {**shape, **row["config"], **features(shape, row["config"], self.contract),
                              "bf16": True, "workspace": row["workspace"]}
                    matrix.append([values[f] for f in FEATURE_NAMES["D"]])
                return np.asarray(matrix, dtype=np.float32)

            x = timed(costs, "feature_us", feature_matrix)
            scores = timed(costs, "scorer_us", lambda: self.model.inplace_predict(x))
            if not np.isfinite(scores).all():
                raise ValueError("Ranker emitted nonfinite score")
            order = timed(costs, "sort_us", lambda: [ids[i] for i in np.argsort(-scores, kind="stable")])
        elif arm == "union_prior":
            table, unseen = self.lock["bf16_prior"], self.lock["prior_unseen"]
            order = timed(costs, "sort_us", lambda: sorted(ids, key=lambda key: (
                table.get(candidates[key]["tag"], unseen), fixed(key))))
        elif arm == "union_full":
            order = ids
        else:
            order = timed(costs, "sort_us", lambda: sorted(ids, key=lambda key: (candidates[key]["native_rank"], fixed(key))))
        return order, candidates, report

    def bind(self, p, candidate):
        from lt_search import Algo
        from power_gemm import PTR, checked

        algo = Algo.from_buffer_copy(bytes.fromhex(candidate["blob"]))
        workspace = p.valid_workspace(algo)
        if workspace != candidate["workspace"]:
            return None
        handle, desc, a, b, c, _ = p.descriptors
        stream = PTR(self.torch.cuda.current_stream().cuda_stream)
        scratch = PTR(self.lt.scratch.data_ptr()) if workspace else None
        calls = [(handle, desc, C.byref(p.alpha), PTR(w.data_ptr()), a, PTR(p.x.data_ptr()), b,
                  C.byref(p.beta), PTR(p.y.data_ptr()), c, PTR(p.y.data_ptr()), c, C.byref(algo),
                  scratch, C.c_size_t(workspace), stream) for w in p.weights]

        def launch(i):
            checked(self.lt.dll.cublasLtMatmul, *calls[i % 2])

        return launch

    def validate(self, p, launch, address):
        torch = self.torch
        p.y.fill_(float("nan"))
        try:
            launch(address)
        except RuntimeError as exc:
            if not str(exc).endswith(("returned 7", "returned 15")):
                raise
            torch.cuda.current_stream().synchronize()
            return dict(status="launch_rejected", error=str(exc), max_abs=None, relative_l2=None)
        diff = p.y.double() - p.ref
        absolute, rel = torch.stack((diff.abs().max(), diff.norm() / p.refnorm)).tolist()
        self.synchronize()
        if not math.isfinite(rel) or not math.isfinite(absolute):
            return dict(status="nonfinite", max_abs=None, relative_l2=None)
        return dict(status="passed" if rel <= p.tolerance else "relative_L2", max_abs=absolute, relative_l2=rel)

    def events(self, calls, launch, *, adjacent=False):
        n_marks = calls + 1 if adjacent else 2
        marks = [self.torch.cuda.Event(enable_timing=True) for _ in range(n_marks)]
        marks[0].record()
        for i in range(calls):
            if adjacent and i:
                marks[i].record()
            launch(i)
        marks[-1].record()
        marks[-1].synchronize()
        values = [a.elapsed_time(b) * 1000 for a, b in zip(marks, marks[1:])]
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise RuntimeError(f"Invalid CUDA event intervals: {values}")
        return values if adjacent else values[0]

    def preflight(self, shape):
        with ExitStack() as stack:
            p = self.problem(stack, shape, "bf16")
            self.gpu_batch(lambda: self.allocate(p, shape), preflight=True)
            staged = self.stage_input(p, shape, "normal", preflight=True)
            self.gate.checked(105, preflight=True)
            order, candidates, _ = self.prepare_arm("native_only", p, None, shape)
            if not order:
                raise SafetyAbort("No strict native preflight candidate")
            candidate = candidates[order[0]]
            launch, _ = self.gate.run(lambda: self.bind(p, candidate), preflight=True)
            if launch is None:
                raise SafetyAbort("Preflight bind check failed")
            evidence, _ = self.gpu_batch(lambda: self.validate(p, launch, 0), preflight=True)
            if evidence["status"] != "passed":
                raise SafetyAbort(f"Preflight numerical check failed: {evidence}")
            start = self.gate.clock()
            bursts = pulse_preflight(self.gate, lambda count: self.events(count, launch), on_error=self.synchronize)
            pulse_elapsed_s = self.gate.clock() - start
            if pulse_elapsed_s >= PULSE_SECONDS:
                raise SafetyAbort("Preflight pulse deadline reached")
            return dict(shape_id=shape["shape_id"], tag=candidate["tag"], input=staged, validation=evidence,
                        pulses=bursts, pulse_elapsed_s=pulse_elapsed_s, strict=candidate["strict"])

    def timings(self, launches, measurements, seed, on_complete):
        from phase5 import capture

        graphs = {}
        for key in sorted(launches):
            def capture_idle():
                captured = capture(launches[key], GRAPH_NODES)
                self.synchronize()
                return captured

            graph, elapsed = self.gpu_batch(capture_idle)
            graphs[key] = graph
            measurements[key]["capture_us"] = elapsed
        for trial in range(5):
            order = sorted(launches)
            rng_for(seed, f"round/{trial}").shuffle(order)
            for position, key in enumerate(order):
                launch, graph = launches[key], graphs[key]

                def eager():
                    for i in range(4):
                        launch(i)
                    return self.events(4, launch, adjacent=True)

                def warm():
                    graph.replay()
                    self.torch.cuda.current_stream().synchronize()

                eager_us, eager_wall = self.gpu_batch(eager)
                _, warm_wall = self.gpu_batch(warm)
                replay, replay_wall = [], []
                for _ in range(3):
                    us, wall = self.gpu_batch(lambda: self.events(1, lambda _: graph.replay()))
                    replay.append(us)
                    replay_wall.append(wall)
                candidate = measurements[key]
                candidate["graph_round_us"].append(median(replay) / GRAPH_NODES)
                candidate["round_wall_us"].append(eager_wall + warm_wall + sum(replay_wall))
                candidate["rounds"].append(dict(trial=trial, position=position, eager_us=eager_us,
                                                graph_replay_us=replay, eager_wall_us=eager_wall,
                                                warm_wall_us=warm_wall, replay_wall_us=replay_wall))
                if trial == 4:
                    on_complete(key)

    def cache_fields(self, p, shape, arm, budget):
        from phase7a import descriptor

        d = descriptor(p, "bf16")
        m, n, k = (shape[c] for c in "mnk")

        def matrix(rows, cols, leading):
            return dict(shape=[rows, cols], layout=d["api_order"], leading_dimension=leading,
                        stride_elements=[1, leading], batch_stride_elements=0)

        op = dict(types=dict(a="bf16", b="bf16", c="bf16", d="bf16", compute="fp32", scale="fp32"),
                  matrices=dict(a=matrix(k,n,d["a_ld"]), b=matrix(k,m,d["b_ld"]),
                                c=matrix(n,m,d["cd_ld"]), d=matrix(n,m,d["cd_ld"])),
                  transpose_a=d["op_a"], transpose_b=d["op_b"], batch_count=d["batch_count"],
                  epilogue=d["epilogue"], scaling=dict(alpha=d["alpha"], beta=d["beta"], pointer_mode="host"),
                  c_alias_d=d["c_alias_d"], weight_rotation="two buffers, identical weights",
                  logical_strides=[x["stride_elements"] for x in (d["x"], *d["weights"], d["y"])])
        scratch = self.lt.scratch.data_ptr()
        actual = tuple(x["pointer_alignment_bytes"] for x in (d["x"], *d["weights"], d["y"])) + (scratch & -scratch,)
        fields = dict(dimensions={name: shape[name] for name in "mnk"}, operation=op,
                      required_alignment=(256,)*5, workspace_bytes=8*1024**2,
                      device=dict(uuid=self.contract["software"]["uuid"], compute_capability=self.contract["compute_capability"],
                                  sm_count=self.contract["sm_count"], l2_bytes=self.contract["l2_bytes"]),
                      software=self.contract["software"],
                      operating=dict(power_w=105, ac=1, saver=0, mode="godmode", preset="GPU100",
                                     scheme=self.contract["scheme"], preset_digest=self.contract["digest"],
                                     protocol_lock_sha256=self.lock_sha),
                      arithmetic=VENDOR if arm == "vendor" else STRICT,
                      selector=dict(policy=arm, version=1, budget=budget,
                                    model_sha256=self.lock["model_sha256"] if arm == "union_D" else None))
        if min(actual) < 256:
            raise SafetyAbort("Prepared GEMM alignment below archived cuBLASLt contract")
        return fields, actual

    def dispatch(self, p, shape, result, measurements, launches, inputs, seed):
        from phase7h_cache import CONFIG_FIELDS

        cache = ExecutionCache()
        physical = {}
        for row in result:
            key_id = row["selected"]
            if key_id is None:
                continue
            candidate = measurements[key_id]
            fields, actual = self.cache_fields(p, shape, row["arm"], row["requested_k"])
            elapsed = {}
            key = timed(elapsed, "key_build_us", lambda: ExecutionKey.build(**fields))
            cfg = Configuration.bind(key, public_tuple=[candidate["config"][f] for f in CONFIG_FIELDS],
                                     workspace_bytes=candidate["workspace"], required_alignment=actual,
                                     opaque_hex=candidate["blob"])
            cache.put(key, cfg)
            for name, data in inputs.items():
                addresses = candidate["validation"][name]
                evidence = ValidationEvidence(data["input_sha256"], name, "CPU FP64 full output",
                                              max(x["relative_l2"] for x in addresses),
                                              max(x["max_abs"] for x in addresses), p.tolerance,
                                              tuple(candidate["graph_round_us"]) if name == "normal" else ())
                cache.record(key, cfg, evidence)
            hash_now = inputs["normal"]["input_sha256"]
            args = key, actual, fields["workspace_bytes"]
            unseen = cache.lookup(*args, "0"*64, p.tolerance)
            if unseen.status != UNVERIFIED:
                raise ValueError("Unseen inputs must stay unverified")
            launch = launches[key_id]

            def lookup():
                hit = cache.lookup(*args, hash_now, p.tolerance)
                if hit.status != EXACT or hit.configuration != cfg:
                    raise RuntimeError("Dispatch did not recover the validated configuration")

            _, total = self.gate.run(lambda: [lookup() for _ in range(32)])
            elapsed["prepared_lookup_us"] = total/32
            row["dispatch_preparation"] = elapsed
            row["unseen_lookup"] = unseen.status
            if key_id in physical:
                continue

            def cached(i):
                lookup()
                launch(i)

            modes = ["direct", "cached"]
            rng_for(seed, f"dispatch/{key_id}").shuffle(modes)
            physical[key_id] = {}
            for mode in modes:
                fn = launch if mode == "direct" else cached
                event, wall = self.gpu_batch(lambda: self.events(4, fn))
                physical[key_id][mode] = dict(calls=4, cuda_event_total_us=event, synchronized_wall_total_us=wall)
            physical[key_id]["order"] = modes
        return physical

    def workload(self, shape, seed, report_positions=None):
        from phase7a import descriptor

        with ExitStack() as stack:
            shared = {}
            p = timed(shared, "execution_layout_us", lambda: self.problem(stack, shape, "bf16"))
            _, allocate_us = self.gpu_batch(lambda: self.allocate(p, shape))
            arm_order = list(ARMS)
            rng_for(seed, "arm_order").shuffle(arm_order)
            orders, preparation, measurements, union_sets = {}, {}, {}, []
            for arm in arm_order:
                self.gate.checked(105)
                with ExitStack() as policy_stack:
                    layout = {}
                    target = timed(layout, "target_layout_us", lambda: self.problem(policy_stack, shape, "bf16"))
                    peer = (timed(layout, "peer_layout_us", lambda: self.problem(policy_stack, shape, "fp16"))
                            if arm.startswith("union") else None)
                    order, candidates, evidence = self.prepare_arm(arm, target, peer, shape)
                    evidence["prep_us"].update(layout)
                self.gate.checked(105)
                orders[arm], preparation[arm] = order, evidence
                if arm.startswith("union"):
                    union_sets.append(set(order))
                for key, candidate in candidates.items():
                    if key not in measurements:
                        measurements[key] = dict(**candidate, validation={}, validation_us=0., rounds=[],
                                                 graph_round_us=[], round_wall_us=[])
                    elif measurements[key]["tag"] != candidate["tag"] or measurements[key]["workspace"] != candidate["workspace"]:
                        raise ValueError("Opaque measurement identity has inconsistent descriptors")
            if any(group != union_sets[0] for group in union_sets[1:]) or not set(orders["native_only"]) <= union_sets[0]:
                raise ValueError("Independent policy preparation returned different shared candidate pools")
            initial = historical_positions(shape, preparation, orders, measurements)
            tracked = {row["blob_sha256"] for row in initial if row["blob_sha256"]}

            def checkpoint_positions(key=None):
                if report_positions is not None and initial and (key is None or key in tracked):
                    report_positions(historical_positions(shape, preparation, orders, measurements))

            checkpoint_positions()
            walk = sorted(measurements)
            bindings = {}
            for key in walk:
                launch, bind_us = self.gate.run(lambda: self.bind(p, measurements[key]))
                measurements[key]["bind_us"] = bind_us
                if launch is not None:
                    bindings[key] = launch
                else:
                    measurements[key]["bind_failed"] = True
                    checkpoint_positions(key)
            inputs = {}
            for distribution in DISTRIBUTIONS:
                inputs[distribution] = self.stage_input(p, shape, distribution)
                ordered = list(walk)
                rng_for(seed, f"validation/{distribution}").shuffle(ordered)
                for key in ordered:
                    checks = []
                    measurements[key]["validation"][distribution] = checks
                    for address in range(2):
                        if key in bindings:
                            detail, elapsed = self.gpu_batch(lambda: self.validate(p, bindings[key], address))
                            checks.append(dict(weight_index=address, wall_us=elapsed, **detail))
                            measurements[key]["validation_us"] += elapsed
                            if detail["status"] != "passed":
                                checkpoint_positions(key)
                        else:
                            checks.append(dict(weight_index=address, status="bind_check_failed", wall_us=0.))
            primary = self.stage_input(p, shape, "normal")
            if primary["input_sha256"] != inputs["normal"]["input_sha256"]:
                raise ValueError("Primary input reload changed its hash")
            launches = {}
            for key in walk:
                eligible = all(r["status"] == "passed" for group in measurements[key]["validation"].values() for r in group)
                measurements[key]["eligible"] = eligible
                if eligible:
                    launches[key] = bindings[key]
            checkpoint_positions()
            self.timings(launches, measurements, seed, checkpoint_positions)
            results = []
            for arm in ARMS:
                for k in ((None,) if arm in ("vendor", "union_full") else BUDGETS):
                    prefix = orders[arm] if k is None else orders[arm][:k]
                    selected = select_policy(prefix, measurements)
                    prep = preparation[arm]["prep_us"]
                    results.append(dict(arm=arm, requested_k=k, realized_candidates=len(prefix), prefix=prefix,
                                        selected=selected, cost_us=timing_terms(prefix, measurements, prep, arm=="vendor")))
            physical = self.dispatch(p, shape, results, measurements, launches, inputs, seed)
            return dict(shape_id=shape["shape_id"], precision="bf16", allocation_us=allocate_us,
                        **shared,
                        descriptor=descriptor(p, "bf16"), inputs=inputs, prepare_order=arm_order,
                        primary_reload=primary, api_order=orders, preparation=preparation,
                        measurements=measurements, policy_results=results, prepared_dispatch=physical,
                        phase7h_positions=historical_positions(shape, preparation, orders, measurements))


def collect(root, label, lock, lock_sha, approval_sha):
    """Called only while the caller holds both locks and has verified authorization."""
    folder = root / label
    folder.mkdir(parents=True)
    session = dict(label=label, lock_sha256=lock_sha, approval_sha256=approval_sha, session_id=str(time.time_ns()),
                   start_time_ns=time.time_ns(), process_id=os.getpid(), seed=SESSION_SEEDS[label], case_hashes={},
                   phase7h_positions={s["shape_id"]: historical_positions(s) for s in lock["shapes"] if s["unresolved"]})
    status = folder / "session.json"
    checkpoint = lambda: save(status, session)
    checkpoint()
    gate = None
    try:
        import torch
        from fused_gemm import checked
        from phase7g_profile import load_model
        from phase7a import DATA
        from phase8a import D_MODEL
        from power_gemm import Lt, Sensors
        from transformer_shapes import Environment

        contract = read(DATA / "contract.json")
        with ExitStack() as sensors_stack:
            manager = PowerManager(contract["software"]["uuid"], Sensors(sensors_stack, contract["software"]["uuid"]))
            gate = ThermalGate(manager.sample)
            if manager.digest != contract["digest"] or manager.contract != contract["presets"]:
                raise SafetyAbort("Archived LLT preset contract differs")
            session["start_temperature_samples"] = gate.start_samples(None)
            if STATE.joinpath("restore.json").exists():
                raise RuntimeError("Pending restoration journal")
            environment = {}
            env = Environment(environment)
            properties = torch.cuda.get_device_properties(0)
            torch.set_num_threads(contract["threads"])
            software = dict(gpu=properties.name, uuid=env.device, torch=str(torch.__version__),
                            driver=environment["readings"][0]["gpu"]["driver_version"],
                            cuda_build=torch.version.cuda, tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"))
            expected = {name: value for name, value in contract["software"].items() if name != "lt_version"}
            if (software != expected or environment["scheme"] != contract["scheme"]
                    or properties.multi_processor_count != contract["sm_count"]
                    or properties.L2_cache_size != contract["l2_bytes"]
                    or properties.total_memory != contract["device_bytes"]
                    or [properties.major, properties.minor] != contract["compute_capability"]
                    or platform.python_version() != contract["python"] or platform.platform() != contract["windows"]):
                raise SafetyAbort("Device, software or Windows contract differs")
            session["environment"] = environment
            if digest(D_MODEL) != lock["model_sha256"]:
                raise SafetyAbort("Frozen D model changed before loading")
            model = timed(session, "model_load_us", lambda: load_model(D_MODEL.parent, "D"))
            session["loaded_model_sha256"] = digest(D_MODEL)
            if session["loaded_model_sha256"] != lock["model_sha256"]:
                raise SafetyAbort("Frozen D model changed while loading")
            gate.checked(None, preflight=True)
            with transaction_under_device_lock(manager, session, checkpoint):
                try:
                    gate.require_time()
                    try:
                        session["switched"] = manager.switch("GPU100")
                    except Exception as exc:
                        raise SafetyAbort(f"Unable to establish the verified 105 W preset: {exc}") from exc
                    session["phase"] = "preflight"
                    active_samples = len(gate.history)
                    session["preset_temperature_samples"] = gate.start_samples(105, preflight=True)
                    with torch.inference_mode(), ExitStack() as stack:
                        previous_stream = torch.cuda.current_stream()
                        stream = torch.cuda.Stream()
                        stack.enter_context(torch.cuda.stream(stream))
                        try:
                            lt = Lt(stack)
                        except BaseException:
                            stream.synchronize()
                            raise
                        stack.callback(stream.synchronize)
                        stream.wait_stream(previous_stream)
                        if lt.version != contract["software"]["lt_version"]:
                            raise SafetyAbort("cuBLASLt version differs")
                        checked(lt.dll.cublasLtHeuristicsCacheSetCapacity, C.c_size_t(0))
                        runtime = Runtime(torch, lt, gate, contract, lock, lock_sha, model)
                        anchor = next(s for s in lock["shapes"] if s["shape_id"] == lock["anchor"])
                        checkpoint()
                        pre = idle_limits(manager, contract, gate, stream.synchronize, preflight=True)
                        gate.start_samples(105, preflight=True)
                        evidence = runtime.preflight(anchor)
                        post = idle_limits(manager, contract, gate, stream.synchronize, preflight=True)
                        session["preflight"] = dict(**evidence, full_before=pre, full_after=post,
                                                    telemetry=gate.history[active_samples:], cooling=list(gate.cooling))
                        checkpoint()
                        order = list(lock["shapes"])
                        rng_for(session["seed"], "shapes").shuffle(order)
                        session["workload_order"] = [s["shape_id"] for s in order]
                        for shape in order:
                            gate.history.clear()
                            gate.cooling.clear()
                            sample_started = gate.sample_wall_us
                            key = shape["shape_id"]
                            session["phase"], session["current"] = "workload", key
                            checkpoint()
                            began = time.perf_counter_ns()
                            start_limits = idle_limits(manager, contract, gate, stream.synchronize)
                            seed = rng_for(session["seed"], key).getrandbits(64)

                            def report_positions(positions):
                                session["phase7h_positions"][key] = positions
                                checkpoint()

                            result = runtime.workload(shape, seed, report_positions)
                            end_limits = idle_limits(manager, contract, gate, stream.synchronize)
                            path = folder / "cases" / (key + ".json")
                            save(path, dict(**result, session_id=session["session_id"], lock_sha256=lock_sha,
                                            full_before=start_limits, full_after=end_limits, telemetry=gate.history,
                                            passive_cooling=gate.cooling, safety_sample_us=gate.sample_wall_us-sample_started,
                                            workload_wall_us=(time.perf_counter_ns()-began)/1000))
                            session["case_hashes"][key] = digest(path)
                            checkpoint()
                            print(f"Phase 8A {label} {len(session['case_hashes'])}/12 {key}", flush=True)
                except SafetyAbort as exc:
                    save(root / "safety-stop.json", dict(session=label, phase=session.get("phase"),
                                                        current=session.get("current"), reason=str(exc),
                                                        lock_sha256=lock_sha, time_ns=time.time_ns()))
                    raise
    except BaseException as exc:
        errors, pending = [], [exc]
        while pending:
            current = pending.pop()
            if current is not None and current not in errors:
                errors.append(current)
                pending.extend((current.__context__, current.__cause__))
        causes = [str(error) for error in errors]
        if (not (root / "safety-stop.json").exists() and
                (any(isinstance(error, SafetyAbort) for error in errors)
                 or any("thermal stop" in c or "Hardware power brake" in c for c in causes))):
            save(root / "safety-stop.json", dict(session=label, phase=session.get("phase"),
                                                current=session.get("current"), reasons=causes,
                                                lock_sha256=lock_sha, time_ns=time.time_ns()))
        session.update(status="interrupted", error_chain=causes, recovery_pending=(STATE / "restore.json").exists(),
                       telemetry_before_failure=gate.history if gate else [],
                       cooling_before_failure=gate.cooling if gate else [], end_time_ns=time.time_ns())
        checkpoint()
        raise
    session.update(status="complete", phase="restored", recovery_pending=False, end_time_ns=time.time_ns())
    session.pop("current", None)
    checkpoint()
