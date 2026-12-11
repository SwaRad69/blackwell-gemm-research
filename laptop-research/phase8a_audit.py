"""Replay the two-session Phase 8A analysis and audit saved evidence on CPU."""

import argparse
import hashlib
import math
import subprocess
import sys
from collections import Counter
from os.path import lexists
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from phase7a_analysis import features
from phase7a_candidates import FIELDS, signature
from phase8a import AUTH_TEXT, D_MODEL, DISTRIBUTIONS, LEGACY_SHA, RAW, ROOT, STATE
from phase8a import digest, read, rng_for, save, verify_lock
from phase8a_analysis import require, write_table
from phase8a_session_a_replacement import READINESS_SHA, REPLACEMENT, replacement_review
from phase8a_session_b_replacement import BINDING


def input_hashes(shapes, torch):
    hashes = {}
    for shape in shapes:
        width = shape["k"]
        for name, seed in DISTRIBUTIONS.items():
            generator = torch.Generator(device="cpu").manual_seed(seed)
            operands = []
            for height in (shape["m"], shape["n"]):
                dims = (height, width)
                if name == "uniform":
                    value = (torch.rand(dims, generator=generator, device="cpu") * 2 - 1) * math.sqrt(3)
                else:
                    value = torch.randn(dims, generator=generator, device="cpu")
                    if name == "column_scaled_normal":
                        scales = torch.tensor([.25, .5, 1., 2., 4.], device="cpu")
                        value = value * scales[torch.arange(width, device="cpu") % 5]
                operands.append(value.to(torch.bfloat16).view(torch.uint8).numpy().tobytes())
            hashes[shape["shape_id"], name] = hashlib.sha256(b"".join(operands)).hexdigest()
    return hashes


def rank_candidates(arm, preparation, shape, lock, contract, model, np, feature_names):
    outcomes = preparation["outcomes"]
    require(len({r["tag"] for r in outcomes}) == len(outcomes), "Duplicate public tuple")
    for source in ("native_ranks", "peer_ranks"):
        ranks = sorted(i for row in outcomes for i in row[source])
        require(ranks == list(range(len(ranks))), f"Invalid {source} coverage")
        if source == "peer_ranks":
            require(len(ranks) == (8 if arm.startswith("union") else 0), "Invalid peer contribution bound")
    for row in outcomes:
        require(row["tag"] == signature(row["config"]), "Public tuple tag differs")
        require(row["strict"] == (row["config"]["split"] <= 1 or row["config"]["reduction"] == 2),
                "Public tuple strictness differs")
    candidates = {hashlib.sha256(bytes.fromhex(r["blob"])).hexdigest(): r for r in outcomes if r["status"] == "checked"}
    require(all(0 <= r["workspace"] <= 8 * 1024**2 and (r["strict"] or arm == "vendor")
                for r in candidates.values()), "Target workspace or strict contract differs")

    def fixed(key):
        cfg = candidates[key]["config"]
        return (max(1, cfg["split"]), candidates[key]["workspace"], tuple(cfg[f] for f in FIELDS), key)

    order = sorted(candidates, key=lambda key: (candidates[key]["tag"], key))
    if arm == "union_D":
        records = [{**shape, **r["config"], **features(shape, r["config"], contract), "bf16": True,
                    "workspace": r["workspace"]} for r in (candidates[key] for key in order)]
        predictions = model.inplace_predict(np.array([[r[f] for f in feature_names] for r in records], dtype=np.float32))
        require(np.isfinite(predictions).all(), "Nonfinite D prediction")
        return [key for key, _ in sorted(zip(order, predictions, strict=True), key=lambda pair: -pair[1])]
    if arm == "union_prior":
        return sorted(order, key=lambda key: (lock["bf16_prior"].get(candidates[key]["tag"], lock["prior_unseen"]), fixed(key)))
    if arm in ("native_only", "union_native"):
        return sorted(order, key=lambda key: (min(candidates[key]["native_ranks"], default=2**31-1), fixed(key)))
    return order


def check_authorization(label, session):
    path = ROOT.parent / ".venv" / f"phase8a-{label}-replacement-authorization.json"
    auth = read(path)
    expected = dict(phase="8A", session=label, protocol_lock_sha256=READINESS_SHA,
                    thermal_stop_sha256=LEGACY_SHA, acknowledgment=AUTH_TEXT,
                    replacement=replacement_review() if label == "A" else BINDING)
    require(digest(path) == session["approval_sha256"] and all(auth.get(k) == v for k, v in expected.items())
            and isinstance(auth["operator"], str) and auth["operator"].strip() and not auth["operator"].startswith("<"),
            f"Session {label} authorization binding differs")


def inspect_cases(label, session, cases, hashes, lock, contract, model, np, feature_names):
    check_authorization(label, session)
    require(session["phase"] == "restored" and session["original"]["contract"] == contract["digest"]
            and session["original"]["uuid"] == contract["software"]["uuid"]
            and session["original"]["mode"] == "performance" and session["original"]["preset"] == "GPU100"
            and session["original"]["limits"] == {"current_w": 115, "requested_w": 115}, "Original power state differs")
    environment = session["environment"]
    require(environment["scheme"] == contract["scheme"] and environment["torch"] == contract["software"]["torch"]
            and environment["sm_count"] == contract["sm_count"] and
            environment["readings"][0]["gpu"]["driver_version"] == contract["software"]["driver"],
            "Recorded stack differs")
    shapes = list(lock["shapes"])
    rng_for(session["seed"], "shapes").shuffle(shapes)
    require(session["workload_order"] == [s["shape_id"] for s in shapes], "Seeded workload order differs")
    start_samples = session["start_temperature_samples"]
    preset_samples = session["preset_temperature_samples"]
    preflight = session["preflight"]
    checks = Counter()
    blocks = [start_samples, preflight["telemetry"]]
    for shape in shapes:
        key = shape["shape_id"]
        case = cases[key]
        blocks.append(case["telemetry"])
        seed = rng_for(session["seed"], key).getrandbits(64)
        arm_order = ["vendor", "native_only", "union_native", "union_prior", "union_D", "union_full"]
        rng_for(seed, "arm_order").shuffle(arm_order)
        require(arm_order == case["prepare_order"], "Seeded preparation order differs")
        require(all(case["inputs"][name]["input_sha256"] == hashes[key, name] for name in DISTRIBUTIONS),
                "Regenerated BF16 input hash differs")
        for arm in arm_order:
            order = rank_candidates(arm, case["preparation"][arm], shape, lock, contract, model, np, feature_names)
            require(order == case["api_order"][arm], f"Saved ordering differs for {label} {key} {arm}")
        measurements = case["measurements"]
        for trial in range(5):
            order = sorted(blob for blob, r in measurements.items() if r["eligible"])
            rng_for(seed, f"round/{trial}").shuffle(order)
            require(all(measurements[blob]["rounds"][trial]["position"] == i for i, blob in enumerate(order)),
                    "Seeded candidate order differs")
        for row in measurements.values():
            checks.update(c["status"] for group in row["validation"].values() for c in group)
            require(math.isclose(row["validation_us"], sum(c["wall_us"] for group in row["validation"].values() for c in group)),
                    "Candidate validation wall intervals differ")
            for timing, measured in zip(row["rounds"], row["round_wall_us"], strict=True):
                require(math.isclose(measured, timing["eager_wall_us"] + timing["warm_wall_us"] + sum(timing["replay_wall_us"])),
                        "Candidate timed wall intervals differ")
        selected = {r["selected"] for r in case["policy_results"] if r["selected"]}
        require(selected == case["prepared_dispatch"].keys(), "Dispatch coverage differs")
        for blob, dispatch in case["prepared_dispatch"].items():
            modes = ["direct", "cached"]
            rng_for(seed, f"dispatch/{blob}").shuffle(modes)
            require(modes == dispatch["order"], "Seeded dispatch order differs")
        for policy in case["policy_results"]:
            if policy["selected"]:
                require(all(math.isfinite(v) and v > 0 for v in policy["dispatch_preparation"].values())
                        and set(policy["dispatch_preparation"]) == {"key_build_us", "prepared_lookup_us"},
                        "Prepared dispatch cost evidence differs")
    times = [sample["time_ns"] for block in blocks for sample in block]
    require(times == sorted(times) and session["start_time_ns"] < times[0] <= times[-1] < session["end_time_ns"],
            "Telemetry time ordering differs")
    for samples in (start_samples, preset_samples):
        require(all(b["time_ns"] - a["time_ns"] >= 250_000_000 for a, b in zip(samples, samples[1:])),
                "Cool admission sample spacing differs")
    active = [sample for block in blocks[1:] for sample in block]
    return dict(authorization_verified=True, input_hash_matches=len(cases)*len(DISTRIBUTIONS),
                preparation_orders_replayed=len(cases)*len(arm_order), round_orders_replayed=5*len(cases),
                numerical_outcomes=checks, start_temperatures_c=[r["temperature_c"] for r in start_samples],
                preset_temperatures_c=[r["temperature_c"] for r in preset_samples],
                preflight_peak_c=max(r["temperature_c"] for r in preflight["telemetry"]),
                active_clock_reason_counts=Counter(r["reasons"] for r in active),
                active_sampled_draw_w=[min(r["power_mw"] for r in active)/1000, max(r["power_mw"] for r in active)/1000])


def candidate_timings(a, b):
    for shape, case in a.items():
        paired = b[shape]["measurements"]
        for blob, row in sorted(case["measurements"].items()):
            other = paired[blob]
            evidence = lambda r: {name: [{k: v for k, v in check.items() if k != "wall_us"} for check in checks]
                                  for name, checks in r["validation"].items()}
            early_a, early_b = (median(r["graph_round_us"][:3]) for r in (row, other))
            retimed_a, retimed_b = (median(r["graph_round_us"][3:]) for r in (row, other))
            yield dict(shape_id=shape, blob_sha256=blob, tag=row["tag"], strict=row["strict"],
                       in_strict_union=blob in case["api_order"]["union_full"], numerical_evidence_equal=evidence(row) == evidence(other),
                       early_a_us=early_a, early_b_us=early_b, retimed_a_us=retimed_a, retimed_b_us=retimed_b,
                       retimed_b_over_a=retimed_b/retimed_a)


def dispatch_pairs(label, cases):
    for shape, case in cases.items():
        for blob, dispatch in sorted(case["prepared_dispatch"].items()):
            direct, cached = [dispatch[mode]["synchronized_wall_total_us"]/4 for mode in ("direct", "cached")]
            yield dict(session=label, shape_id=shape, blob_sha256=blob, mode_first=dispatch["order"][0],
                       direct_us=direct, cached_us=cached, cached_minus_direct_us=cached-direct,
                       direct_event_us=dispatch["direct"]["cuda_event_total_us"]/4,
                       cached_event_us=dispatch["cached"]["cuda_event_total_us"]/4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory produced by the frozen two-session reproducer")
    results = parser.parse_args().results.resolve()
    require(results.is_relative_to(ROOT.parent) and not results.is_relative_to(RAW), "Audit outputs must stay in the workspace")
    require(not any(lexists(p) for p in (REPLACEMENT / "safety-stop.json", STATE / "restore.json", STATE / "restore.json.tmp")),
            "Stop latch or restoration journal is present")
    verification = read(results / "verification.json")
    require(verification["scope"] == "frozen_two_session", "Expected a two-session verification receipt")
    with TemporaryDirectory(dir=results.parent, prefix="phase8a-replay-") as scratch:
        replay = Path(scratch) / "results"
        subprocess.run([sys.executable, "-B", str(ROOT / "phase8a_reproduce.py"), "--output", str(replay)], check=True)
        canonical = {**verification["outputs_sha256"], "verification.json": digest(results / "verification.json")}
        require(set(canonical) == {p.name for p in replay.iterdir()}
                and all(digest(results / name) == digest(replay / name) == sha for name, sha in canonical.items()),
                "Independent process replay differs from the original output")

    import numpy as np
    import torch
    import xgboost
    from phase7g_profile import load_model
    from phase7ml_data import FEATURE_NAMES

    lock = verify_lock()
    contract = read(RAW / "phase7a-pilot" / "contract.json")
    hashes = input_hashes(lock["shapes"], torch)
    model = load_model(D_MODEL.parent, "D")
    sessions = {label: read(REPLACEMENT / label / "session.json") for label in ("A", "B")}
    require(sessions["A"]["process_id"] != sessions["B"]["process_id"], "Expected separate process receipts")
    cases = {label: {s["shape_id"]: read(REPLACEMENT / label / "cases" / (s["shape_id"] + ".json")) for s in lock["shapes"]}
             for label in sessions}
    evidence = {label: inspect_cases(label, session, cases[label], hashes, lock, contract, model, np, FEATURE_NAMES["D"])
                for label, session in sessions.items()}
    generated = {
        "matched-candidate-timing.csv": list(candidate_timings(cases["A"], cases["B"])),
        "dispatch-pairs.csv": [r for label in sessions for r in dispatch_pairs(label, cases[label])],
    }
    require(not torch.cuda.is_initialized(), "The audit must not initialize CUDA")
    for name, table in generated.items():
        write_table(results / name, table)
    save(results / "reproduction-verification.json", dict(
        analysis_reproduced_byte_for_byte=canonical, supplemental_outputs_sha256={n: digest(results / n) for n in generated},
        audit_source_sha256=digest(Path(__file__)), model_sha256=digest(D_MODEL), model_rounds=model.num_boosted_rounds(),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__, xgboost=xgboost.__version__),
        cuda_initialized=False, sessions=evidence))
    print(f"Verified the frozen replay, saved candidate orders, and CPU input hashes in {results}")


if __name__ == "__main__":
    main()
