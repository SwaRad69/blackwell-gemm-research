"""Verify release payload checksums and the public portion of the frozen 8B design."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Also reject unlisted files in a clean distribution")
    args = parser.parse_args()
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    seen = set()
    for line in entries:
        expected, filename = line.split("  ", 1)
        path = ROOT / filename
        if filename in seen or path.is_symlink() or not path.resolve().is_relative_to(ROOT) or checksum(path) != expected:
            raise ValueError(f"Invalid or modified release entry: {filename}")
        seen.add(filename)
    if args.strict:
        actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                  if p.is_file() and ".git" not in p.relative_to(ROOT).parts}
        if actual != seen | {"SHA256SUMS"}:
            raise ValueError("Unlisted or missing distribution file")
    lib = ROOT / "laptop-research"
    lock_path = lib / "phase8b-lock.json"
    lock = json.loads(lock_path.read_text())
    prep = json.loads((lib / "phase8b-preparation-verification.json").read_text())
    if checksum(lock_path) != prep["lock_sha256"]:
        raise ValueError("Phase 8B lock changed")
    for name, sha in lock["sources"].items():
        path = ROOT / "data/frozen" / (Path(name).stem + ".txt") if name.endswith(".md") else lib / name
        if checksum(path) != sha:
            raise ValueError(f"Frozen implementation mismatch: {name}")
    for name in ("design", "manifest"):
        path = ROOT / "data/frozen" / f"final-{name}.json"
        if checksum(path) != lock["pinned_inputs"][f"raw/phase7b-final/{name}.json"]:
            raise ValueError(f"Reserved {name} changed")
    manifest = json.loads((ROOT / "data/frozen/final-manifest.json").read_text())
    ids = {s["shape_id"] for s in manifest}
    if len(ids) != 40 or ids != set(lock["input_sha256"]) or len(lock["legacy_shape_ids"]) != 12:
        raise ValueError("Reserved cohort mismatch")
    print(f"Verified {len(seen)} release files, frozen sources and 40-shape design. CPU only.")


if __name__ == "__main__":
    main()
