"""Repeat one original CPU analysis on sanitized development receipts."""
import argparse
import json
from pathlib import Path

from replay import SRC, development


def main():
    from phase7ml import ablation, baselines, learning, protocol, transfer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices="C D E F".split())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frozen = json.loads((SRC / "phase7ml-lock.json").read_text())
    if json.loads(json.dumps(protocol())) != frozen:
        raise ValueError("Use the pinned Windows CPU environment and unchanged analysis sources")
    groups = development()
    args.output.mkdir(exist_ok=False, parents=True)
    train, validation = groups["train"], groups["validation"]
    if args.phase == "D":
        ablation(train, validation, [], args.output)
    else:
        {"C": baselines, "E": learning, "F": transfer}[args.phase](train, validation, args.output)


if __name__ == "__main__":
    main()
