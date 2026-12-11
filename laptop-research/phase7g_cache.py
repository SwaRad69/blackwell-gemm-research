"""CPU-only exact-contract configuration cache for the Phase 7G prototype."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path


VERSION = 1
CONFIG_FIELDS = ("id", "tile", "split", "reduction", "swizzle", "custom", "stages", "inner", "cluster")


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class CacheKey:
    contract: str
    fingerprint: str

    @classmethod
    def build(cls, *, dimensions, operation, workspace_bytes, device, software, operating,
              validation, policy):
        # Operation includes all operand types, layout/stride/alignment and scalar descriptors.
        contract = encode(dict(dimensions=dimensions, operation=operation, workspace_bytes=workspace_bytes,
                               device=device, software=software, operating=operating,
                               validation=validation, policy=policy))
        return cls(contract, hashlib.sha256(contract.encode("utf-8")).hexdigest())


@dataclass(frozen=True)
class Configuration:
    public_tuple: tuple
    workspace_bytes: int
    blob: str

    def __post_init__(self):
        if (len(self.public_tuple) != len(CONFIG_FIELDS)
                or any(type(value) is not int or value < 0 for value in self.public_tuple)
                or type(self.workspace_bytes) is not int or self.workspace_bytes < 0
                or not bytes.fromhex(self.blob)):
            raise ValueError("Invalid configuration")


class ConfigurationCache:
    """Process-local lookup with atomic single-writer snapshot serialization."""

    def __init__(self):
        self.entries = {}

    def get(self, key):
        return self.entries.get(key)

    def put(self, key, configuration):
        if configuration.workspace_bytes > json.loads(key.contract)["workspace_bytes"]:
            raise ValueError("Configuration exceeds the key's workspace budget")
        self.entries[key] = configuration

    def invalidate(self, key):
        return self.entries.pop(key, None) is not None

    def save(self, path):
        path = Path(path)
        records = [dict(contract=key.contract, fingerprint=key.fingerprint,
                        public_tuple=cfg.public_tuple, workspace_bytes=cfg.workspace_bytes, blob=cfg.blob)
                   for key, cfg in sorted(self.entries.items(), key=lambda pair: pair[0].fingerprint)]
        data = encode(dict(version=VERSION, entries=records))
        handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(data + "\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        cache = cls()
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if payload["version"] != VERSION:
                raise ValueError("Stale configuration cache version")
            for row in payload["entries"]:
                key = CacheKey.build(**json.loads(row["contract"]))
                if (row["contract"] != key.contract or row["fingerprint"] != key.fingerprint
                        or cache.get(key) is not None):
                    raise ValueError("Invalid or duplicate configuration key")
                cache.put(key, Configuration(tuple(row["public_tuple"]), row["workspace_bytes"], row["blob"]))
        except (TypeError, KeyError) as error:
            raise ValueError("Malformed configuration cache") from error
        return cache
