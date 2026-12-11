"""Freeze and authorize the protected Phase 8B BF16 evaluation."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from os.path import lexists
from pathlib import Path

from phase8a import DISTRIBUTIONS, GRAPH_NODES, LEGACY_SHA, LOCK as A_LOCK, RAW, ROOT, STATE
from phase8a import digest, exclusive, read, rng_for, verify_lock as verify_a_lock
from phase8a_analysis import require


LOCK = ROOT / "phase8b-lock.json"
COLLECTION = RAW / "phase8b-protected"
OUTPUT = ROOT / "phase8b-protected-results"
FINAL = RAW / "phase7b-final"
ARMS = ("vendor", "union_prior", "union_full")
STRICT_NATIVE = "strict_native"
K = 5
DISPATCH_CALLS = 8
DISPATCH_PAIRS = 12
SEEDS = {"A": 806061, "B": 806089}
ORDER_SEED = 806031
BOOT_SEED, BOOT_DRAWS = 806079, 10_000
SUCCESS, REGRESSION, TARGET, REUSE = 1.05, 1.20, 32, 10_000
AUTH_TEXT = ("I reviewed the frozen Phase 8B protocol, the archived 80 C stop, and the Phase 8A restoration evidence. "
             "I authorize one protected Phase 8B session.")
PINNED = {
    "raw/phase7b-final/manifest.json": "063cc25c1bacfb106e69f23518b3b03152ad828944c38588283b29b4d940d349",
    "raw/phase7b-final/design.json": "7c53e22088066f2c450901ae558eec9775b8de285ff6b814491ad2ffdbd3782d",
    "raw/phase7b-manifest.json": "2d0434eb4ceb5dc67d51902e1ca8eef52ca5ec43be69613e6920fc68e1926270",
    "raw/phase7a-pilot/manifest.json": "d94b2cd945214417318faaad0ea384d0c10892653b84e3a6e2da2bf16268eb53",
    "phase8a-readiness-lock.json": "3544ce17b62c3e9d2f2c75d9f877e6e6b2a0e9402f1691c1b76aa9d5b95be254",
    "PHASE8A_RESULTS.md": "ddcc512de57cca88709524dd572dacb1e4d319beb31939c2168ff4729dd60959",
    "phase8a-results/acceptance.json": "3a50f2665ffcfbf32d526f7a938832f246642bf6227a1c3e20b4df0ce826a45a",
    "phase8a-results/reproduction-verification.json": "73ebaf088436f90d04204e2a21c392b841c8f175a07918f5a76ed35f75ab234c",
    "phase8a-results/verification.json": "f0455a86346e05683f1017cd44758bde04796f5e58085ba4e727e1a270ce0fd0",
}
SOURCES = ("phase8b.py", "phase8b_gpu.py", "phase8b_analysis.py", "test_phase8b.py",
           "phase8a_audit.py", "phase8a_reproduce.py", "phase8a_session_a_replacement.py",
           "phase8a_session_b_replacement.py", "PHASE8B_PROTOCOL.md", "PHASE8B_PLAN.md")


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def preparation_schedule(shape_ids):
    """Near-balance the six permutations, then reverse them on the same shape in B."""
    ids = sorted(shape_ids)
    rng_for(ORDER_SEED, "assignment").shuffle(ids)
    orders = list(itertools.permutations(ARMS))
    rng_for(ORDER_SEED, "permutations").shuffle(orders)
    cycles, remainder = divmod(len(ids), len(orders))
    first = orders[0]
    extra = [o for o in orders if o not in (first, first[1:] + first[:1])]
    assignments = orders * cycles + extra[:remainder]
    require(len(assignments) == len(ids), "Invalid reserved workload count")
    return {key: list(order) for key, order in zip(ids, assignments, strict=True)}


def preparation_order(lock, label, shape_id):
    order = lock["preparation_A"][shape_id]
    return order if label == "A" else order[::-1]


def workload_order(lock, label):
    shapes = sorted(lock["input_sha256"])
    rng_for(SEEDS[label], "workloads").shuffle(shapes)
    return shapes


def dispatch_schedule(seed, blobs):
    """Each blob has six direct-first and six cached-first pairs."""
    orders = {}
    for blob in sorted(blobs):
        first = ["direct", "cached"] * (DISPATCH_PAIRS // 2)
        rng_for(seed, f"dispatch/{blob}").shuffle(first)
        orders[blob] = first
    for trial in range(DISPATCH_PAIRS):
        visit = sorted(blobs)
        rng_for(seed, f"dispatch/round/{trial}").shuffle(visit)
        for position, blob in enumerate(visit):
            first = orders[blob][trial]
            yield trial, position, blob, (first, "cached" if first == "direct" else "direct")


def metadata():
    require(all(digest(ROOT / path) == sha for path, sha in PINNED.items()), "Reviewed Phase 8A or manifest evidence differs")
    previous = verify_a_lock(A_LOCK)
    acceptance = read(ROOT / "phase8a-results/acceptance.json")
    replay = read(ROOT / "phase8a-results/reproduction-verification.json")
    evidence = read(ROOT / "phase8a-results/verification.json")
    require(acceptance["operationally_completed"] and acceptance["stable_inputs_and_pools"]
            and not acceptance["prefer_D_threshold_met"] and not replay["cuda_initialized"]
            and replay["analysis_reproduced_byte_for_byte"]["acceptance.json"] == PINNED["phase8a-results/acceptance.json"]
            and all(row["original"] == row["restored"] and not row["recovery_pending"] for row in evidence["sessions"].values()),
            "Phase 8A continuation evidence differs")
    final = read(FINAL / "manifest.json")
    design = read(FINAL / "design.json")
    master = {r["shape_id"]: r for r in read(RAW / "phase7b-manifest.json") if r["split"] == "test"}
    legacy = {r["shape_id"] for r in read(RAW / "phase7a-pilot/manifest.json") if r["split"] == "test"}
    expected = {key: dict(row, broad=True) for key, row in master.items()}
    require(len(final) == len(master) == 40 and {r["shape_id"]: r for r in final} == expected
            and len(legacy) == 12 and legacy <= master.keys()
            and design["manifest_sha256"] == PINNED["raw/phase7b-final/manifest.json"],
            "Reserved shape manifest differs")
    anchor = next(row for row in previous["shapes"] if row["shape_id"] == previous["anchor"])
    contract = read(RAW / "phase7a-pilot/contract.json")
    return final, legacy, anchor, previous, contract


def static_lock():
    final, legacy, anchor, previous, contract = metadata()
    prior = dict(bf16_prior=previous["bf16_prior"], prior_unseen=previous["prior_unseen"])
    design = dict(arms=list(ARMS), strict_comparator=STRICT_NATIVE, k=K, seeds=SEEDS,
                  distributions=DISTRIBUTIONS, workspace_bytes=8*1024**2, relative_l2=.004,
                  graph_nodes=GRAPH_NODES, dispatch_calls=DISPATCH_CALLS, dispatch_pairs=DISPATCH_PAIRS,
                  order_seed=ORDER_SEED, bootstrap_seed=BOOT_SEED, bootstrap_draws=BOOT_DRAWS,
                  success_ratio=SUCCESS, review_ratio=REGRESSION, target_per_session=TARGET, reuse_calls=REUSE,
                  thermal=previous["thermal"])
    lock = dict(version=1, phase="8B", pinned_inputs=PINNED, sources={p: digest(ROOT / p) for p in SOURCES},
                final_n=len(final), legacy_shape_ids=sorted(legacy), preflight_anchor=anchor,
                prior_sha256=hash_json(prior), **prior, design=design,
                preparation_A=preparation_schedule(r["shape_id"] for r in final),
                operating_contract_sha256=previous["device_contract_sha256"])
    return lock, final, contract


def save_once(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, allow_nan=False, separators=(",", ":"), sort_keys=True)
        stream.write("\n")


def freeze(output):
    import torch
    from phase8a_audit import input_hashes

    lock, final, contract = static_lock()
    require(str(torch.__version__) == contract["software"]["torch"], "CPU input generator must match the pinned PyTorch build")
    torch.set_num_threads(contract["threads"])
    hashes = input_hashes(final, torch)
    require(not torch.cuda.is_initialized(), "CPU freeze initialized CUDA")
    lock["input_sha256"] = {r["shape_id"]: {d: hashes[r["shape_id"], d] for d in DISTRIBUTIONS} for r in final}
    require_in_workspace(output)
    save_once(output, lock)
    return digest(output)


def verify():
    baseline, final, contract = static_lock()
    lock = read(LOCK)
    hashes = lock["input_sha256"]
    require({k: v for k, v in lock.items() if k != "input_sha256"} == baseline and set(hashes) == set(baseline["preparation_A"])
            and all(set(row) == set(DISTRIBUTIONS)
                    and all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in row.values())
                    for row in hashes.values()), "Frozen Phase 8B design differs")
    for label in SEEDS:
        orders = [preparation_order(lock, label, r["shape_id"]) for r in final]
        require(all(set(Counter(order[i] for order in orders).values()) <= {13, 14} for i in range(3)),
                "Preparation positions are not counterbalanced")
    shapes = {s["shape_id"]: dict(s, archived_input_sha256=hashes[s["shape_id"]]["normal"]) for s in final}
    return lock, digest(LOCK), shapes, contract


def require_in_workspace(path):
    resolved = path.resolve()
    require(resolved.is_relative_to(ROOT.parent) and not resolved.is_relative_to(RAW),
            "Write this output outside the raw archives and inside the workspace")


def no_stop_or_journal():
    require(not any(lexists(path) for path in (COLLECTION / "safety-stop.json", STATE / "restore.json",
                                                STATE / "restore.json.tmp")), "Stop latch or pending restoration journal")


def approval_path(label):
    return ROOT.parent / ".venv" / f"phase8b-{label}-authorization.json"


def admission(label, verified):
    from phase8b_analysis import verify_session

    no_stop_or_journal()
    require(not lexists(COLLECTION / label), f"Session {label} was already attempted")
    lock, lock_sha, _, _ = verified
    a_sha = None
    if label == "A":
        require(not lexists(COLLECTION / "B"), "Session B already exists")
    else:
        verify_session("A", verified)
        a_sha = digest(COLLECTION / "A" / "session.json")
    return dict(phase="8B", session=label, acknowledgment=AUTH_TEXT, lock_sha256=lock_sha,
                archived_thermal_stop_sha256=LEGACY_SHA, phase8a_verification_sha256=PINNED["phase8a-results/verification.json"],
                final_manifest_sha256=lock["pinned_inputs"]["raw/phase7b-final/manifest.json"], session_a_sha256=a_sha)


def approve(label, operator, acknowledgment, verified):
    require(operator.strip() and not operator.strip().startswith("<") and acknowledgment == AUTH_TEXT,
            "Enter a named operator and the exact review acknowledgment")
    record = admission(label, verified)
    save_once(approval_path(label), dict(record, operator=operator.strip()))


def authorization_record(label, saved, verified, a_sha=None):
    lock, lock_sha, _, _ = verified
    expected = dict(phase="8B", session=label, acknowledgment=AUTH_TEXT, lock_sha256=lock_sha,
                    archived_thermal_stop_sha256=LEGACY_SHA, phase8a_verification_sha256=PINNED["phase8a-results/verification.json"],
                    final_manifest_sha256=lock["pinned_inputs"]["raw/phase7b-final/manifest.json"], session_a_sha256=a_sha)
    operator = saved.get("operator")
    require(isinstance(operator, str) and operator.strip() and not operator.startswith("<")
            and saved == dict(expected, operator=operator), "Saved authorization differs from the reviewed session")


def collect_authorized(label):
    with exclusive(RAW / "phase7b.lock"), exclusive(STATE / "device.lock"):
        verified = verify()
        expected = admission(label, verified)
        payload = approval_path(label).read_bytes()
        authorization_record(label, json.loads(payload), verified, expected["session_a_sha256"])
        from phase8b_gpu import collect

        collect(label, verified, hashlib.sha256(payload).hexdigest(), expected["session_a_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify the design without reading protected receipts or initializing CUDA")
    freezer = commands.add_parser("freeze", help="Freeze input hashes using only CPU tensor generation")
    freezer.add_argument("--output", type=Path, default=LOCK)
    for name in ("authorize", "collect", "verify-session"):
        command = commands.add_parser(name)
        command.add_argument("session", choices=SEEDS)
        if name == "authorize":
            command.add_argument("--operator", required=True)
            command.add_argument("--acknowledgment", required=True)
    analysis = commands.add_parser("analyze", help="Verify and analyze the two new protected sessions on CPU")
    analysis.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.command == "freeze":
        print(f"Phase 8B freeze SHA-256 {freeze(args.output)}")
    elif args.command == "collect":
        collect_authorized(args.session)
    else:
        verified = verify()
        if args.command == "verify":
            print(f"Verified Phase 8B design for 40 reserved BF16 shapes. Lock SHA-256 {verified[1]}")
        elif args.command == "authorize":
            approve(args.session, args.operator, args.acknowledgment, verified)
            print(f"Saved authorization for Session {args.session}")
        elif args.command == "verify-session":
            from phase8b_analysis import verify_session

            no_stop_or_journal()
            verify_session(args.session, verified)
            print(f"Verified 40 checkpoints and restoration for Session {args.session}")
        else:
            from phase8b_analysis import analyze

            analyze(verified, args.output)


if __name__ == "__main__":
    main()
