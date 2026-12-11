"""Verify, authorize or run Phase 8A Session B beside the reviewed replacement A."""

import argparse
import hashlib
import json
from os.path import lexists

from phase8a import AUTH_TEXT, COLLECTION, LEGACY_SHA, LOCK, RAW, ROOT, STATE
from phase8a import authorize, digest, exclusive, verify_lock
from phase8a_analysis import verified_session
from phase8a_session_a_replacement import FAILED_RECEIPT_SHA, READINESS_SHA, REPLACEMENT, STARTUP_LATCH_SHA


A_SHA = "2232c77ead094d3a2d28c13ae793f49be687b709bb11e0b78373c61194c23e2e"
ACK = (
    "I reviewed the archived 80 C stop, the original LLT startup failure, "
    "and the verified replacement Session A and authorize one Phase 8A Session B."
)
APPROVAL = ROOT.parent / ".venv/phase8a-B-replacement-authorization.json"
JOURNAL = STATE / "restore.json"
BINDING = dict(session_a_receipt_sha256=A_SHA,
               original_session_a_receipt_sha256=FAILED_RECEIPT_SHA,
               original_startup_latch_sha256=STARTUP_LATCH_SHA,
               acknowledgment=ACK)


def verify_ready():
    if lexists(JOURNAL) or lexists(JOURNAL.with_suffix(".json.tmp")):
        raise RuntimeError("The shared restoration journal requires separate review")
    if lexists(REPLACEMENT / "safety-stop.json"):
        raise RuntimeError("The replacement safety stop latch is active")
    if lexists(REPLACEMENT / "B"):
        raise RuntimeError("Session B was already attempted")
    expected = {
        LOCK: READINESS_SHA,
        COLLECTION / "A/session.json": FAILED_RECEIPT_SHA,
        COLLECTION / "safety-stop.json": STARTUP_LATCH_SHA,
        REPLACEMENT / "A/session.json": A_SHA,
    }
    for path, sha in expected.items():
        if digest(path) != sha:
            raise RuntimeError(f"The reviewed Phase 8A artifact differs: {path}")
    lock = verify_lock(LOCK)
    verified_session(REPLACEMENT / "A", "A", lock, READINESS_SHA)
    return lock


def issue_authorization(operator, acknowledgment):
    operator = operator.strip()
    if not operator or operator.startswith("<") or acknowledgment != ACK:
        raise ValueError("Session B requires a named operator and the exact Session B acknowledgment")
    verify_ready()
    record = dict(phase="8A", session="B", protocol_lock_sha256=READINESS_SHA,
                  thermal_stop_sha256=LEGACY_SHA, operator=operator, acknowledgment=AUTH_TEXT,
                  replacement=BINDING)
    with APPROVAL.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def collect_session_b():
    with exclusive(RAW / "phase7b.lock"), exclusive(STATE / "device.lock"):
        lock = verify_ready()
        contents = APPROVAL.read_bytes()
        approval_sha = hashlib.sha256(contents).hexdigest()
        if (json.loads(contents).get("replacement") != BINDING
                or authorize(APPROVAL, "B", LOCK, REPLACEMENT, JOURNAL) != approval_sha):
            raise ValueError("Authorization does not bind the reviewed replacement Session A")
        from phase8a_gpu import collect

        collect(REPLACEMENT, "B", lock, READINESS_SHA, approval_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Verify the locked inputs and restored replacement A on CPU")
    approval = commands.add_parser("authorize", help="Write one explicit operator authorization for B")
    approval.add_argument("--operator", required=True)
    approval.add_argument("--acknowledgment", required=True)
    commands.add_parser("collect", help="Run live Session B using the saved authorization")
    args = parser.parse_args()
    if args.command == "verify":
        lock = verify_ready()
        print(f"Verified replacement Session A for {len(lock['shapes'])} BF16 workloads and preserved history.")
        print(f"Session B collection directory: {REPLACEMENT / 'B'}")
    elif args.command == "authorize":
        issue_authorization(args.operator, args.acknowledgment)
        print(f"Recorded Session B authorization at {APPROVAL}")
    else:
        collect_session_b()


if __name__ == "__main__":
    main()
