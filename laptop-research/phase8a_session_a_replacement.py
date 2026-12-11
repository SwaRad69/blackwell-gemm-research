"""Authorize one replacement for the reviewed Phase 8A Session A startup failure."""

import argparse
import hashlib
import json
from os.path import lexists
from pathlib import Path

from phase8a import AUTH_TEXT, COLLECTION, LEGACY_SHA, LOCK, RAW, STATE, authorize, digest, exclusive, verify_lock


FAILED_ID = "1796059261218420000"
FAILED_RECEIPT_SHA = "d2c08e6e410894aef05f518257ab511009ee713028d89b7c48dca2e6d488c00f"
STARTUP_LATCH_SHA = "01239bd496de14d78dd78e2bebe60c67470135f1fd11ecf6d74146db5f5de533"
READINESS_SHA = "3544ce17b62c3e9d2f2c75d9f877e6e6b2a0e9402f1691c1b76aa9d5b95be254"
REPLACEMENT = RAW / f"phase8a-replacement-{FAILED_ID}"
REPLACEMENT_ACK = (
    "I reviewed the archived 80 C stop and the LLT startup failure and authorize one replacement for Phase 8A Session A."
)


def replacement_review():
    return dict(failed_session_id=FAILED_ID, failed_receipt_sha256=FAILED_RECEIPT_SHA,
                startup_latch_sha256=STARTUP_LATCH_SHA, runner_sha256=digest(Path(__file__)),
                acknowledgment=REPLACEMENT_ACK)


def verify_ready():
    journal = STATE / "restore.json"
    if lexists(journal) or lexists(journal.with_suffix(".json.tmp")):
        raise RuntimeError("The shared restoration journal requires separate review")
    if lexists(REPLACEMENT / "safety-stop.json"):
        raise RuntimeError("The replacement safety stop latch is active")
    if lexists(REPLACEMENT):
        raise RuntimeError("The replacement collection directory already exists")
    if (set(p.name for p in COLLECTION.iterdir()) != {"A", "safety-stop.json"}
            or set(p.name for p in (COLLECTION / "A").iterdir()) != {"session.json"}
            or digest(COLLECTION / "A" / "session.json") != FAILED_RECEIPT_SHA
            or digest(COLLECTION / "safety-stop.json") != STARTUP_LATCH_SHA):
        raise RuntimeError("Original Session A evidence differs from the reviewed startup failure")
    # Only this read-only snapshot failure is eligible. Any other stop requires a separate review.
    if digest(LOCK) != READINESS_SHA:
        raise RuntimeError("The reviewed readiness lock differs")
    return verify_lock(LOCK)


def issue_authorization(path, operator, acknowledgment):
    if not operator.strip() or operator.strip().startswith("<") or acknowledgment != REPLACEMENT_ACK:
        raise ValueError("The replacement requires a named operator and the explicit replacement acknowledgment")
    verify_ready()
    approval = dict(phase="8A", session="A", protocol_lock_sha256=READINESS_SHA, thermal_stop_sha256=LEGACY_SHA,
                    operator=operator.strip(), acknowledgment=AUTH_TEXT, replacement=replacement_review())
    with path.open("x", encoding="utf-8") as handle:
        json.dump(approval, handle, indent=2)
        handle.write("\n")


def collect_replacement(authorization):
    with exclusive(RAW / "phase7b.lock"), exclusive(STATE / "device.lock"):
        lock = verify_ready()
        journal = STATE / "restore.json"
        contents = authorization.read_bytes()
        recorded_sha = hashlib.sha256(contents).hexdigest()
        approval = json.loads(contents.decode("utf-8-sig"))
        if (approval.get("replacement") != replacement_review()
                or authorize(authorization, "A", LOCK, REPLACEMENT, journal) != recorded_sha):
            raise ValueError("Authorization does not match the reviewed Session A replacement")
        from phase8a_gpu import collect

        collect(REPLACEMENT, "A", lock, READINESS_SHA, recorded_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify the readiness lock and startup records on CPU")
    approval = commands.add_parser("authorize", help="Write a fresh local record of the operator's authorization")
    approval.add_argument("--operator", required=True)
    approval.add_argument("--acknowledgment", required=True)
    approval.add_argument("--output", type=Path, required=True)
    live = commands.add_parser("collect", help="Run the replacement with the operator's authorization")
    live.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        lock = verify_ready()
        print(f"Verified the startup records and readiness lock for {len(lock['shapes'])} BF16 development shapes.")
        print(f"Replacement collection directory: {REPLACEMENT}")
    elif args.command == "authorize":
        issue_authorization(args.output, args.operator, args.acknowledgment)
        print(f"Recorded replacement authorization at {args.output}")
    else:
        collect_replacement(args.authorization)


if __name__ == "__main__":
    main()
