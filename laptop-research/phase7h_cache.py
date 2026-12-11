"""Versioned CPU-only execution cache with per-input validation evidence."""

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from phase7g_cache import CONFIG_FIELDS, encode


VERSION = 2
ALIGNMENT_FIELDS = ("x", "w0", "w1", "y", "workspace")
STRICT = "strict_fp32"
VENDOR = "vendor_default"
MISS = "miss"
INCOMPATIBLE = "incompatible_execution"
UNVERIFIED = "compatible_unverified_input"
FAILED = "known_validation_failure"
EXACT = "exact_input_validated"


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def alignment(values):
    if len(values) != len(ALIGNMENT_FIELDS) or any(
            type(v) is not int or v < 0 or (v == 0 and i != len(ALIGNMENT_FIELDS)-1) or v & (v-1)
            for i, v in enumerate(values)):
        raise ValueError("Expected power-of-two alignments in X/W0/W1/Y/workspace order")
    return tuple(values)


@dataclass(frozen=True)
class ExecutionKey:
    contract: str
    digest: str
    compatible_digest: str = field(compare=False)
    stack_digest: str = field(compare=False)
    required_alignment: tuple = field(compare=False)
    workspace_bytes: int = field(compare=False)
    arithmetic: str = field(compare=False)

    @classmethod
    def build(cls, *, dimensions, operation, required_alignment, workspace_bytes, device, software,
              operating, arithmetic, selector):
        if (set(dimensions) != {"m", "n", "k"} or any(type(v) is not int or v <= 0 for v in dimensions.values())
                or type(workspace_bytes) is not int or workspace_bytes < 0
                or arithmetic not in (STRICT, VENDOR)):
            raise ValueError("Invalid execution contract")
        operation_fields = {"types", "matrices", "transpose_a", "transpose_b", "batch_count", "epilogue",
                            "scaling", "c_alias_d", "weight_rotation"}
        if not operation_fields <= operation.keys() or not {"policy", "version", "model_sha256"} <= selector.keys():
            raise ValueError("Incomplete operation or selector contract")
        if (set(operation["types"]) != {"a", "b", "c", "d", "compute", "scale"}
                or set(operation["matrices"]) != {"a", "b", "c", "d"}
                or any(not {"shape", "layout", "leading_dimension", "stride_elements", "batch_stride_elements"}
                       <= d.keys() for d in operation["matrices"].values())):
            raise ValueError("Incomplete matrix descriptors")
        if not {"uuid", "compute_capability"} <= device.keys() or not {"driver", "lt_version", "cuda_build"} <= software.keys():
            raise ValueError("Incomplete device or software identity")
        if arithmetic == STRICT and operation["types"]["compute"] != "fp32":
            raise ValueError("Strict policy requires FP32 compute")
        requirements = alignment(required_alignment)
        contract = dict(dimensions=dimensions, operation=operation, required_alignment=requirements,
                        workspace_bytes=workspace_bytes, device=device, software=software,
                        operating=operating, arithmetic=arithmetic)
        compatible = fingerprint(encode(contract))
        stack = fingerprint(encode(dict(device=device, software=software, descriptor_format="cublaslt-64-byte-v1")))
        canonical = encode(dict(**contract, selector=selector))
        return cls(canonical, fingerprint(canonical), compatible, stack, requirements, workspace_bytes, arithmetic)


@dataclass(frozen=True)
class Configuration:
    public_tuple: tuple
    workspace_bytes: int
    required_alignment: tuple
    opaque_hex: str
    stack_digest: str

    @classmethod
    def bind(cls, key, *, public_tuple, workspace_bytes, required_alignment, opaque_hex):
        return cls(tuple(public_tuple), workspace_bytes, alignment(required_alignment), opaque_hex, key.stack_digest)

    def check(self, key):
        if (len(self.public_tuple) != len(CONFIG_FIELDS)
                or any(type(value) is not int or value < 0 for value in self.public_tuple)
                or type(self.workspace_bytes) is not int or not 0 <= self.workspace_bytes <= key.workspace_bytes
                or len(self.opaque_hex) != 128 or len(bytes.fromhex(self.opaque_hex)) != 64
                or self.stack_digest != key.stack_digest):
            raise ValueError("Invalid stack-bound configuration")
        alignment(self.required_alignment)
        if key.arithmetic == STRICT and self.public_tuple[2] > 1 and self.public_tuple[3] != 2:
            raise ValueError("Configuration violates strict FP32 split-K reduction")


@dataclass(frozen=True)
class ValidationEvidence:
    input_sha256: str
    distribution: str
    reference: str
    relative_l2: float | None
    max_abs: float | None
    tolerance: float
    graph_round_us: tuple = ()
    failure: str | None = None

    def __post_init__(self):
        if (len(self.input_sha256) != 64 or len(bytes.fromhex(self.input_sha256)) != 32
                or not self.distribution or not self.reference or not math.isfinite(self.tolerance)
                or self.tolerance <= 0):
            raise ValueError("Invalid evidence identity or tolerance")
        if self.failure is None and (self.relative_l2 is None or self.max_abs is None):
            raise ValueError("Missing validation errors")
        if self.failure is not None and not self.failure:
            raise ValueError("Missing validation failure reason")
        if any(v is not None and (not math.isfinite(v) or v < 0) for v in (self.relative_l2, self.max_abs)):
            raise ValueError("Invalid numerical evidence")
        if len(self.graph_round_us) not in (0, 5) or any(not math.isfinite(v) or v <= 0 for v in self.graph_round_us):
            raise ValueError("Invalid benchmark evidence")


@dataclass(frozen=True)
class Lookup:
    status: str
    configuration: Configuration | None = None
    evidence: ValidationEvidence | None = None


@dataclass
class Entry:
    configuration: Configuration
    evidence: dict


class ExecutionCache:
    """Process-local, unbounded store with atomic, single-writer snapshots."""

    def __init__(self):
        self._entries = {}

    def put(self, key, configuration):
        configuration.check(key)
        existing = self._entries.get(key)
        if existing is None or existing.configuration != configuration:
            self._entries[key] = Entry(configuration, {})

    def record(self, key, configuration, evidence):
        entry = self._entries[key]
        if entry.configuration != configuration:
            raise ValueError("Evidence belongs to a different configuration")
        entry.evidence[evidence.input_sha256] = evidence

    def lookup(self, key, actual_alignment, available_workspace_bytes, input_sha256, tolerance):
        entry = self._entries.get(key)
        if entry is None:
            return Lookup(MISS)
        cfg = entry.configuration
        if (type(available_workspace_bytes) is not int or available_workspace_bytes < cfg.workspace_bytes
                or any(a < max(required, configured) for a, required, configured in
                       zip(alignment(actual_alignment), key.required_alignment, cfg.required_alignment, strict=True))):
            return Lookup(INCOMPATIBLE)
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Invalid requested validation tolerance")
        evidence = entry.evidence.get(input_sha256)
        if evidence is None:
            return Lookup(UNVERIFIED, cfg)
        failed = evidence.failure or evidence.relative_l2 > min(tolerance, evidence.tolerance)
        return Lookup(FAILED if failed else EXACT, cfg, evidence)

    def strict_fallback(self, request, alternative, actual_alignment, available_workspace_bytes, input_sha256, tolerance):
        if request.arithmetic != STRICT or request.compatible_digest != alternative.compatible_digest:
            return Lookup(INCOMPATIBLE)
        # The returned status carries the exact-input gate for dispatchers.
        result = self.lookup(alternative, actual_alignment, available_workspace_bytes, input_sha256, tolerance)
        return result if result.status == EXACT else Lookup(result.status)

    def invalidate(self, key):
        return self._entries.pop(key, None) is not None

    def save(self, path):
        path = Path(path)
        rows = [dict(contract=key.contract, digest=key.digest, configuration=asdict(entry.configuration),
                     evidence=[asdict(v) for _, v in sorted(entry.evidence.items())])
                for key, entry in sorted(self._entries.items(), key=lambda kv: kv[0].digest)]
        payload = dict(version=VERSION, entries=rows)
        body = encode(dict(payload=payload, sha256=fingerprint(encode(payload))))
        handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temp = Path(handle.name)
        try:
            with handle:
                handle.write(body + "\n")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        cache = cls()
        try:
            snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
            payload = snapshot["payload"]
            if payload["version"] != VERSION or snapshot["sha256"] != fingerprint(encode(payload)):
                raise ValueError("Stale or corrupt cache snapshot")
            for row in payload["entries"]:
                key = ExecutionKey.build(**json.loads(row["contract"]))
                if key.contract != row["contract"] or key.digest != row["digest"] or key in cache._entries:
                    raise ValueError("Invalid or duplicate execution key")
                fields = row["configuration"]
                cfg = Configuration(**{**fields, "public_tuple": tuple(fields["public_tuple"]),
                                       "required_alignment": tuple(fields["required_alignment"])})
                cache.put(key, cfg)
                for fields in row["evidence"]:
                    evidence = ValidationEvidence(**{**fields, "graph_round_us": tuple(fields["graph_round_us"])})
                    if evidence.input_sha256 in cache._entries[key].evidence:
                        raise ValueError("Duplicate validation evidence")
                    cache.record(key, cfg, evidence)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("Malformed cache snapshot") from error
        return cache
