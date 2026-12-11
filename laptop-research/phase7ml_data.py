"""Shape-disjoint development inputs for the Phase 7 cuBLASLt experiments."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from legion_power import ROOT, read
from phase7a import digest
from phase7a_analysis import audit_case, features


PILOT = ROOT / "raw" / "phase7a-pilot"
DEVELOPMENT = ROOT / "raw" / "phase7b-development"
REPEAT = ROOT / "raw" / "phase7b-repeat"
PRECISIONS = ("fp16", "bf16")
CONFIG = ("id", "tile", "split", "reduction", "swizzle", "custom", "stages", "inner", "cluster")
RAW = ("m", "n", "k", "bf16", *CONFIG, "workspace")
B = (*RAW, "tile_utilization")
C = (*B, "output_tiles", "wave_efficiency_1cta")
FEATURE_NAMES = {
    "A": RAW, "B": B, "C": C,
    "D": (*C, "intensity_flop_byte", "operands_l2", "rotated_operands_l2",
          "x_tile_reuse", "w_tile_reuse"),
}
WIDTH = {key: len(names) for key, names in FEATURE_NAMES.items()}


@dataclass(frozen=True)
class Candidate:
    tag: str
    strict: bool
    status: str
    cohort: str
    native_rank: int
    key: tuple
    select_us: float | None
    retime_us: float | None


@dataclass(frozen=True)
class Workload:
    shape_id: str
    kind: str
    split: str
    category: str
    session: str
    input_sha256: str
    candidates: tuple
    descriptors: np.ndarray
    limited: tuple
    default: int
    api_count: int
    catalog_count: int
    proposal_status: dict

    @property
    def id(self):
        return self.shape_id, self.kind


def workload(raw, shape, design, contract):
    samples = defaultdict(dict)
    for entry in raw["samples"]:
        samples[entry["tag"]][entry["trial"]] = median(entry["graph_us"]) / design["graph_nodes"]
    candidates, rows, limited = [], [], []
    default = None
    api_count = 0
    ordered = sorted(raw["candidates"].items())
    for tag, record in ordered:
        status = record["status"]
        if status not in {"measured", "checked", "rejected"} and tag != raw["default"]:
            continue
        cfg = record["config"]
        strict = cfg["split"] <= 1 or cfg["reduction"] == 2
        if not strict and tag != raw["default"]:
            continue
        api_count += 1
        # Retain checked native/peer/fixed tuples and unmeasured capability proposals.
        # Rejected means a previously successful API check failed later validation.
        index = len(candidates)
        if tag == raw["default"]:
            default = index
            if not record.get("native_default") or status != "measured":
                raise ValueError(f"Missing measured exact default for {shape['shape_id']}")
        if strict and status == "measured" and record["cohort"] == "limited":
            limited.append(index)
        native = [int(s.split(":")[1]) for s in record["sources"] if s.startswith("native:")]
        timing = samples[tag]
        if status == "measured" and (set(timing) != set(range(5)) or
                                     not all(isfinite(t) and t > 0 for t in timing.values())):
            raise ValueError(f"Bad timing rounds for {shape['shape_id']} {tag}")
        workspace = record.get("workspace", np.nan)
        if not isfinite(workspace):
            raise ValueError(f"Missing API workspace for {shape['shape_id']} {tag}")
        candidates.append(Candidate(
            tag, strict, status, record.get("cohort", ""), min(native, default=2**31 - 1),
            (max(1, cfg["split"]), workspace, *[cfg[name] for name in CONFIG]),
            median(timing[t] for t in range(3)) if timing else None,
            median(timing[t] for t in (3, 4)) if timing else None,
        ))
        derived = features(shape, cfg, contract)
        values = {**shape, **cfg, **derived, "bf16": raw["dtype"] == "bf16", "workspace": workspace}
        rows.append([values[name] for name in FEATURE_NAMES["D"]])
    measured_limited = len(limited) + (default is not None and not candidates[default].strict)
    if default is None or not limited or measured_limited > design["limited_budget"]:
        raise ValueError(f"Invalid limited candidate set for {shape['shape_id']}")
    return Workload(shape["shape_id"], raw["dtype"], shape["split"], shape["category"], raw["session_id"],
                    raw["input_sha256"], tuple(candidates), np.asarray(rows, dtype=np.float32),
                    tuple(limited), default, api_count, len(raw["candidates"]),
                    {tag: record["status"] for tag, record in raw["candidates"].items()})


def load(root, allow_partial=False, allowed_splits=("train", "validation")):
    """Open only paired development receipts named by the manifest and progress."""
    if not set(allowed_splits) <= {"train", "validation"}:
        raise ValueError("Development loader accepts train/validation only")
    root = Path(root)
    shape_file = root / "manifest.json"
    design_file = root / "design.json"
    shapes, design, progress, contract = (
        read(path) for path in (shape_file, design_file, root / "progress.json", root / "contract.json")
    )
    if digest(shape_file) != design["manifest_sha256"] or design["watts"] != 105 or design["rounds"] != 5:
        raise ValueError(f"Unexpected operating contract or hash in {root}")
    if not allow_partial and progress["status"] != "complete":
        raise ValueError(f"Collection is incomplete in {root}")
    workloads, sessions, source_hashes = [], {}, {}
    expected = Counter()
    incomplete = []
    plan_hash = digest(design_file)
    for shape in shapes:
        if shape["split"] not in allowed_splits:
            continue
        expected[shape["split"]] += 1
        keys = [f"{shape['shape_id']}-{kind}" for kind in PRECISIONS]
        if any(key not in progress["receipts"] for key in keys):
            if not allow_partial:
                raise ValueError(f"Incomplete precision pair {shape['shape_id']}")
            incomplete.append(shape["shape_id"])
            continue
        for kind, key in zip(PRECISIONS, keys):
            path = root / "cases" / (key + ".json")
            checksum = digest(path)
            if checksum != progress["receipts"][key]:
                raise ValueError(f"Receipt hash mismatch {path}")
            raw = read(path)
            session_id = raw["session_id"]
            if session_id not in sessions:
                sessions[session_id] = read(root / "sessions" / (session_id + ".json"))
            session = sessions[session_id]
            if session.get("original") is None or session.get("restored") != session["original"]:
                raise ValueError(f"Session restoration lacks a matching receipt in {root}, {session_id}")
            audit_case(raw, shape, kind, session, design, plan_hash, [])
            workloads.append(workload(raw, shape, design, contract))
            source_hashes[key] = checksum
    return workloads, dict(root=str(root), manifest_sha256=digest(shape_file), design_sha256=plan_hash,
                           expected_shapes=expected, incomplete_shape_ids=incomplete,
                           included_receipt_sha256=source_hashes,
                           sessions=sorted(sessions),
                           device={field: contract[field] for field in
                                   ("sm_count", "l2_bytes", "software", "scheme", "cache_capacity")})


def splits(workloads):
    by_shape = defaultdict(list)
    for item in workloads:
        by_shape[item.shape_id].append(item)
    for items in by_shape.values():
        if sorted(w.kind for w in items) != sorted(PRECISIONS) or len({w.split for w in items}) != 1:
            raise ValueError(f"Duplicate, missing or leaking precision pair for {items[0].shape_id}")
    return {split: sorted((w for w in workloads if w.split == split), key=lambda w: w.id)
            for split in ("train", "validation")}
