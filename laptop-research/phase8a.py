"""Freeze, verify or launch the separately authorized Phase 8A development study."""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

from legion_power import ROOT, STATE, exclusive, read, save
from phase7a import digest


RAW = ROOT / "raw"
COLLECTION = RAW / "phase8a"
LEGACY_STOP = RAW / "phase7b-safety-stop.json"
LEGACY_SHA = "bd18e1a751d6b4c2fef6cdac47e5fbe51a2fd53a60767387c9b145409bc17a06"
H = ROOT / "phase7h-results"
H_SHA = "6d47c82e14c253a19291dfcaaa0738c9fb53b0271db47c0f8c9ad96b53b9ea5f"
H_RUN_SHA = "5eddc2909aedf87d62285920846f125685e053daefa2e4d998cc098cc6152a43"
D_MODEL = ROOT / "phase7g-results/ranker-D.ubj"
PROTOCOL = ROOT / "PHASE8A_PROTOCOL.md"
ORIGINAL_LOCK = ROOT / "phase8a-lock.json"
ORIGINAL_LOCK_SHA = "558ee352bd12bec63ee741795efc70bb0f1cebff8f30ab28e06418b470469621"
PREPARATION = ROOT / "phase8a-preparation-verification.json"
PREPARATION_SHA = "fe0f27a7598bd9bae788a4ba813d57e1241d81051a278fc7e3e52c499a5cc484"
AMENDMENT = ROOT / "PHASE8A_READINESS_AMENDMENT.md"
LOCK = ROOT / "phase8a-readiness-lock.json"
ARMS = ("vendor", "native_only", "union_native", "union_prior", "union_D", "union_full")
BUDGETS = (3, 5)
SESSION_SEEDS = {"A": 805061, "B": 805089}
DISTRIBUTIONS = {"normal": 506032, "uniform": 805021, "column_scaled_normal": 805033}
START_C, COOL_C, HARD_C = 60, 70, 80
COOL_SECONDS, SESSION_SECONDS = 120, 45 * 60
PULSES, PULSE_SECONDS = (1, 4, 8), 5
GRAPH_NODES = 16
MAX_POOL = 65 + 8
AUTH_TEXT = "I reviewed the archived 80 C stop and authorize this Phase 8A session."
SOURCES = ("phase8a.py", "phase8a_gpu.py", "phase8a_analysis.py", "test_phase8a.py")
RUNTIME_SOURCES = ("legion_power.py", "power_gemm.py", "lt_search.py", "fused_gemm.py", "transformer_shapes.py",
                   "benchmark.py", "mma_phase2.py", "transformer_tile.py",
                   "phase5.py", "phase7a.py", "phase7a_candidates.py", "phase7a_analysis.py", "phase7a_manifest.py",
                   "phase7ml_data.py", "phase7ml.py", "phase7g.py", "phase7g_profile.py", "phase7h_cache.py", "phase7g_cache.py")


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def rng_for(seed, label):
    return random.Random(hashlib.sha256(f"{seed}/{label}".encode()).digest())


def regime(shape):
    m = shape["m"]
    return "decode" if m <= 32 else "intermediate" if m <= 256 else "large"


def work(shape):
    return shape["m"] * shape["n"] * shape["k"]


def choose_shapes(manifest, validation_ids, unknowns, selections, regressions):
    validation = {s["shape_id"]: s for s in manifest if s["shape_id"] in validation_ids and s["split"] == "validation"}
    if len(validation) != 23:
        raise ValueError("Expected 23 verified validation shapes")
    reasons, unresolved = {}, {}
    for row in unknowns:
        if (row["precision"], row["source"], row["ordering"]) == ("bf16", "native+peer", "D"):
            shape = row["shape_id"]
            reasons.setdefault(shape, set()).add("unknown_D_K5")
            unresolved.setdefault(shape, []).append(dict(tag=row["tag"], position=int(row["position"])))
    if len(unresolved) != 8 or sum(map(len, unresolved.values())) != 10:
        raise ValueError("Unknown-position archive differs")
    for row in selections:
        if (row["precision"], row["source"], row["ordering"], row["requested_k"]) == ("bf16", "native+peer", "D", "5"):
            if row["within5_original"] == "False":
                reasons.setdefault(row["shape_id"], set()).add("D_K5_outside_5pct")
    for row in regressions:
        if (row["precision"], row["k"], row["comparator_source"], row["comparator_ordering"]) == (
                "bf16", "5", "native+peer", "full") and float(row["relative_slowdown"] or "0") > 0:
            reasons.setdefault(row["shape_id"], set()).add("D_K5_slower_than_full_early")
    if not set(reasons) <= validation.keys() or len(reasons) > 12:
        raise ValueError("Shape coverage input falls outside the frozen development rule")
    regime_order = ("large", "intermediate", "decode")
    while len(reasons) < 12:
        count = Counter(regime(validation[s]) for s in reasons)
        remaining = [s for name, s in validation.items() if name not in reasons]
        group = min((g for g in regime_order if any(regime(x) == g for x in remaining)),
                    key=lambda g: (count[g], regime_order.index(g)))
        candidates = [s for s in remaining if regime(s) == group]
        center = median(math.log2(work(s)) for s in candidates)
        shape = min(candidates, key=lambda s: (abs(math.log2(work(s)) - center), s["shape_id"]))
        reasons[shape["shape_id"]] = {"regime_representative"}
    return [dict(**validation[name], precision="bf16", regime=regime(validation[name]),
                 inclusion=sorted(reasons[name]), unresolved=unresolved.get(name, []))
            for name in sorted(reasons)]


def prepare(path):
    """Rebuild the lock entirely from archived data using the pinned CPU environment."""
    from phase7g import development_data
    from phase7h import verify_inputs
    from phase7ml import prior_table

    if digest(H / "reproduction-verification.json") != H_SHA or digest(H / "run.json") != H_RUN_SHA:
        raise ValueError("Phase 7H verification receipts differ")
    h_receipt = read(H / "reproduction-verification.json")
    if not h_receipt["independent_cpu_replay_verified"]:
        raise ValueError("Phase 7H replay is unverified")
    for filename, checksum in h_receipt["deterministic_outputs"].items():
        if digest(H / filename) != checksum:
            raise ValueError(f"Phase 7H artifact changed: {filename}")
    previous, _, model_artifacts = verify_inputs()
    train, validation, inputs, _, manifest = development_data()
    shapes = choose_shapes(list(manifest.values()), {w.shape_id for w in validation},
                           rows(H / "prospective-unknowns-k5.csv"), rows(H / "restricted-selections.csv"),
                           rows(H / "paired-regressions.csv"))
    original_inputs = {w.shape_id: w.input_sha256 for w in validation if w.kind == "bf16"}
    for shape in shapes:
        shape["archived_input_sha256"] = original_inputs[shape["shape_id"]]
    table, unseen = prior_table(train)
    gpu_contract = RAW / "phase7a-pilot/contract.json"
    lock = dict(version=1, protocol_sha256=digest(PROTOCOL), phase7h_sha256=H_SHA, phase7h_run_sha256=H_RUN_SHA,
                frozen_inputs=previous, phase7h_artifacts=h_receipt["deterministic_outputs"],
                model_sha256=model_artifacts["ranker-D.ubj"], device_contract_sha256=digest(gpu_contract),
                development_inputs=inputs, sources={n: digest(ROOT / n) for n in SOURCES},
                training_shapes=len({w.shape_id for w in train}), prior_unseen=unseen,
                bf16_prior={tag: score for (kind, tag), score in sorted(table.items()) if kind == "bf16"},
                shapes=shapes, anchor=min(shapes, key=lambda s: (work(s), s["shape_id"]))["shape_id"],
                session_seeds=SESSION_SEEDS, distributions=DISTRIBUTIONS,
                thermal=dict(start_c=START_C, cool_trigger_c=COOL_C, hard_stop_c=HARD_C,
                             cool_seconds=COOL_SECONDS, max_session_seconds=SESSION_SECONDS,
                             pulses=list(PULSES), pulse_seconds=PULSE_SECONDS))
    baseline = original_lock()
    compare_research(lock, baseline)
    lock.update(original_lock_sha256=ORIGINAL_LOCK_SHA, preparation_sha256=PREPARATION_SHA,
                amendment_sha256=digest(AMENDMENT),
                sources={n: digest(ROOT / n) for n in (*SOURCES, *RUNTIME_SOURCES)})
    if "torch" in sys.modules:
        raise RuntimeError("CPU preparation imported the GPU framework")
    if path.exists():
        if read(path) != lock:
            raise ValueError(f"Different preparation already exists at {path}")
    else:
        save(path, lock)
    return lock


def original_lock():
    if digest(ORIGINAL_LOCK) != ORIGINAL_LOCK_SHA or digest(PREPARATION) != PREPARATION_SHA:
        raise ValueError("Original Phase 8A preparation differs")
    receipt = read(PREPARATION)
    baseline = read(ORIGINAL_LOCK)
    if (receipt["lock_sha256"], receipt["protocol_sha256"], receipt["saved_D_model_sha256"]) != (
            ORIGINAL_LOCK_SHA, digest(PROTOCOL), baseline["model_sha256"]):
        raise ValueError("Original Phase 8A provenance differs")
    return baseline


def compare_research(lock, baseline):
    implementation = {"sources", "original_lock_sha256", "preparation_sha256", "amendment_sha256"}
    if ({k: v for k, v in lock.items() if k not in implementation} !=
            {k: v for k, v in baseline.items() if k not in implementation}):
        raise ValueError("Frozen Phase 8A research inputs differ")


def verify_lock(path=LOCK):
    lock = read(path)
    compare_research(lock, original_lock())
    if (lock["original_lock_sha256"] != ORIGINAL_LOCK_SHA or lock["preparation_sha256"] != PREPARATION_SHA
            or lock["amendment_sha256"] != digest(AMENDMENT)
            or set(lock["sources"]) != set((*SOURCES, *RUNTIME_SOURCES))):
        raise ValueError("Readiness update provenance or source coverage differs")
    required = {PROTOCOL: lock["protocol_sha256"], LEGACY_STOP: LEGACY_SHA, D_MODEL: lock["model_sha256"],
                H / "reproduction-verification.json": H_SHA, H / "run.json": H_RUN_SHA,
                RAW / "phase7a-pilot/contract.json": lock["device_contract_sha256"]}
    for group in ("frozen_inputs", "sources"):
        required.update({ROOT / n: value for n, value in lock[group].items()})
    required.update({H / n: value for n, value in lock["phase7h_artifacts"].items()})
    for item, sha in required.items():
        if digest(item) != sha:
            raise ValueError(f"Frozen input changed: {item}")
    master = {r["shape_id"]: r for r in read(RAW / "phase7b-manifest.json")}
    shapes = lock["shapes"]
    if (len(shapes) != 12 or len({s["shape_id"] for s in shapes}) != 12
            or any(s["precision"] != "bf16" or s["split"] != "validation" or
                   any(s[key] != master[s["shape_id"]][key] for key in ("m", "n", "k", "split")) for s in shapes)):
        raise ValueError("Invalid phase 8A development shape set")
    if lock["anchor"] != min(shapes, key=lambda s: (work(s), s["shape_id"]))["shape_id"]:
        raise ValueError("Frozen preflight anchor differs")
    return lock


def authorize(path, session, lock_path, collection, journal):
    if (collection / "safety-stop.json").exists():
        raise RuntimeError("The Phase 8A stop latch is active")
    if journal.exists():
        raise RuntimeError("A previous LLT restoration journal requires separate review")
    approval = read(path)
    expected = dict(phase="8A", session=session, protocol_lock_sha256=digest(lock_path),
                    thermal_stop_sha256=LEGACY_SHA, acknowledgment=AUTH_TEXT)
    operator = approval.get("operator")
    if (any(approval.get(k) != v for k, v in expected.items()) or not isinstance(operator, str)
            or not operator.strip() or operator.strip().startswith("<")):
        raise ValueError("Authorization does not match the reviewed protocol, stop marker and session")
    if (collection / session).exists():
        raise RuntimeError(f"Session {session} was already attempted")
    if session == "B":
        from phase8a_analysis import verified_session
        verified_session(collection / "A", "A", verify_lock(lock_path), digest(lock_path))
    return digest(path)


class SafetyAbort(RuntimeError):
    pass


class ThermalGate:
    """Outside the GPU backend so the complete submission gate can be CPU tested."""

    def __init__(self, sample, *, clock=time.monotonic, sleep=time.sleep, seconds=SESSION_SECONDS):
        self.read_sample = sample
        self.clock = clock
        self.sleep = sleep
        self.deadline = clock() + seconds
        self.history, self.cooling = [], []
        self.sample_wall_us = 0.

    def require_time(self, pulse_deadline=None):
        if self.clock() >= self.deadline:
            raise SafetyAbort("Session submission deadline reached")
        if pulse_deadline is not None and self.clock() >= pulse_deadline:
            raise SafetyAbort("Preflight pulse deadline reached")

    def sample(self, watts):
        self.require_time()
        captured = time.perf_counter_ns()
        try:
            row = self.read_sample(watts)
        except Exception as exc:
            raise SafetyAbort(f"Sensor admission failed: {exc}") from exc
        finally:
            self.sample_wall_us += (time.perf_counter_ns()-captured)/1000
        self.history.append(row)
        if (row["temperature_c"] >= HARD_C or row["state"]["ac"] != 1 or row["state"]["saver"] != 0
                or row["reasons"] & 0xe0 or watts is not None and row["limit_mw"] != watts * 1000):
            raise SafetyAbort(f"Hard thermal or operating stop: {row}")
        self.require_time()
        return row

    def wait_cool(self, watts, initial):
        start = self.clock()
        row = initial
        while row["temperature_c"] > START_C:
            if self.clock() - start >= COOL_SECONDS:
                raise SafetyAbort("Passive cooling failed to reach 60 C in 120 seconds")
            self.sleep(.25)
            row = self.sample(watts)
        if self.clock() - start >= COOL_SECONDS:
            raise SafetyAbort("Passive cooling failed to reach 60 C in 120 seconds")
        self.cooling.append(dict(elapsed_s=self.clock()-start, initial_c=initial["temperature_c"],
                                 final_c=row["temperature_c"]))
        return row

    def start_samples(self, watts, *, preflight=False):
        samples = []
        for i in range(3):
            if i:
                self.sleep(.25)
            row = self.checked(watts, preflight=True) if preflight else self.sample(watts)
            if row["temperature_c"] > START_C:
                raise SafetyAbort("Session start requires three consecutive samples at or below 60 C")
            samples.append(row)
        return samples

    def checked(self, watts, *, preflight=False):
        row = self.sample(watts)
        if row["temperature_c"] >= COOL_C:
            row = self.wait_cool(watts, row)
            if preflight:
                raise SafetyAbort("Preflight reached the 70 C cooling trigger")
        return row

    def run(self, operation, *, preflight=False, deadline=None, on_error=None):
        self.checked(105, preflight=preflight)
        self.require_time(deadline)
        start = time.perf_counter_ns()
        try:
            result = operation()
        except BaseException:
            try:
                if on_error is not None:
                    on_error()
            finally:
                self.sample(105)
            raise
        elapsed_us = (time.perf_counter_ns() - start) / 1000
        self.checked(105, preflight=preflight)
        self.require_time(deadline)
        return result, elapsed_us


def pulse_preflight(gate, burst, *, on_error=None):
    deadline = gate.clock() + PULSE_SECONDS
    samples = []
    for i, count in enumerate(PULSES):
        if i:
            gate.sleep(.25)
        result, elapsed = gate.run(lambda: burst(count), preflight=True, deadline=deadline, on_error=on_error)
        samples.append(dict(calls=count, event_us=result, operation_wall_us=elapsed))
    return samples


def select_policy(prefix, measurements):
    """Use only early rounds to pick from the frozen API-compatible prefix."""
    eligible = [(key, measurements[key]) for key in prefix if measurements[key]["eligible"]]
    if not eligible:
        return None
    return min(eligible, key=lambda pair: (median(pair[1]["graph_round_us"][:3]), pair[1]["tag"], pair[0]))[0]


def identity(blob):
    return hashlib.sha256(blob).hexdigest()


def historical_positions(shape, preparation=None, orders=None, measurements=None):
    positions = []
    if not shape.get("unresolved"):
        return positions
    proposals = {row["tag"]: row for row in preparation["union_full"]["outcomes"]} if preparation else {}
    ranked = {key: index for index, key in enumerate(orders["union_D"], 1)} if orders else {}
    for source in shape.get("unresolved", ()):
        row = dict(phase7h_position=source["position"], tag=source["tag"],
                   status="unresolved", detail="proposal search incomplete",
                   live_d_position=None, blob_sha256=None, completed_rounds=0, retimed_us=None)
        positions.append(row)
        if preparation is None:
            continue
        proposal = proposals.get(source["tag"])
        if proposal is None:
            row.update(status="absent", detail="not proposed by the live restricted union")
            continue
        if proposal["status"] != "checked":
            row.update(status="rejected", detail=proposal["status"])
            continue
        key = identity(bytes.fromhex(proposal["blob"]))
        evidence = measurements.get(key, {}) if measurements is not None else {}
        rounds = len(evidence.get("graph_round_us", ()))
        failed = next((check["status"] for group in evidence.get("validation", {}).values()
                       for check in group if check["status"] != "passed"), None)
        row.update(blob_sha256=key, live_d_position=ranked.get(key), completed_rounds=rounds)
        if failed or evidence.get("bind_failed"):
            row.update(status="rejected", detail=failed or "bind_check_failed")
        elif evidence.get("eligible") and rounds == 5:
            row.update(status="measured", detail="all validation checks and five timing rounds completed",
                       retimed_us=median(evidence["graph_round_us"][3:]))
        else:
            row["detail"] = ("awaiting complete timing" if evidence.get("eligible")
                             else "awaiting complete numerical validation")
    return positions


def timing_terms(prefix, measurements, preparations, vendor=False):
    result = dict(preparations)
    result["bind_us"] = sum(measurements[k]["bind_us"] for k in prefix)
    result["validation_us"] = sum(measurements[k]["validation_us"] for k in prefix)
    result["capture_us"] = 0. if vendor else sum(measurements[k].get("capture_us", 0.) for k in prefix)
    result["early_benchmark_us"] = 0. if vendor else sum(sum(measurements[k].get("round_wall_us", [])[:3]) for k in prefix)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="Rebuild the frozen assets from the verified archives on CPU")
    freeze.add_argument("--output", type=Path, default=LOCK)
    sub.add_parser("verify", help="Verify the frozen plan without querying the device")
    live = sub.add_parser("collect", help="Requires a separate, explicit operator authorization")
    live.add_argument("--session", choices=SESSION_SEEDS, required=True)
    live.add_argument("--authorization", type=Path, required=True)
    results = sub.add_parser("summarize", help="Verify and summarize the two restored prospective receipts on CPU")
    results.add_argument("--output", type=Path, required=True)
    positions = sub.add_parser("positions", help="Export historical position status even if collection is partial")
    positions.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        out = args.output.resolve()
        if out.is_relative_to(RAW) or out.is_relative_to(H) or out.is_relative_to(D_MODEL.parent):
            raise ValueError("Choose a new preparation output outside prior artifact roots")
        lock = prepare(out)
        print(f"Frozen {len(lock['shapes'])} BF16 development shapes at {out}; anchor {lock['anchor']}")
        return
    lock = verify_lock()
    if args.command == "verify":
        print(f"Verified {len(lock['shapes'])} BF16 development shapes, source hashes and preserved stop marker.")
        return
    if args.command == "summarize":
        from phase8a_analysis import summarize
        summarize(COLLECTION, lock, digest(LOCK), args.output)
        return
    if args.command == "positions":
        from phase8a_analysis import export_positions
        export_positions(COLLECTION, lock, digest(LOCK), args.output)
        return
    journal = STATE / "restore.json"
    authorize(args.authorization, args.session, LOCK, COLLECTION, journal)
    # The pre-existing collector lock and shared device lock both precede GPU imports.
    with exclusive(RAW / "phase7b.lock"), exclusive(STATE / "device.lock"):
        lock = verify_lock()
        approval_sha = authorize(args.authorization, args.session, LOCK, COLLECTION, journal)
        from phase8a_gpu import collect
        collect(COLLECTION, args.session, lock, digest(LOCK), approval_sha)


if __name__ == "__main__":
    main()
