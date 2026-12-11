"""CPU tests for source replay, amortization and the execution-evidence cache."""

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from phase7h import describe_api_prefix, measured_choice, membership
from phase7h_cache import (EXACT, FAILED, INCOMPATIBLE, MISS, STRICT, UNVERIFIED, VENDOR,
                           Configuration, ExecutionCache, ExecutionKey, ValidationEvidence, fingerprint)
from phase7g_cache import encode
from phase7h_costs import access_counts, affordable_generation


class CacheTests(unittest.TestCase):
    def setUp(self):
        matrix = dict(shape=[32, 64], layout="COL", leading_dimension=32,
                      stride_elements=[1, 32], batch_stride_elements=0)
        operation = dict(types=dict(a="bf16", b="bf16", c="bf16", d="bf16", compute="fp32", scale="fp32"),
                         matrices={buffer: copy.deepcopy(matrix) for buffer in "abcd"},
                         transpose_a="T", transpose_b="N", batch_count=1, epilogue="default",
                         scaling=dict(alpha=1, beta=0, pointer_mode="host"), c_alias_d=True,
                         weight_rotation="two identical buffers")
        self.fields = dict(dimensions=dict(m=32, n=32, k=64), operation=operation, required_alignment=[256]*5,
                           workspace_bytes=8388608, device=dict(uuid="one", compute_capability=[12, 0]),
                           software=dict(driver="582.05", lt_version=120804, cuda_build="12.8"),
                           operating=dict(power_w=105, ac=1), arithmetic=STRICT,
                           selector=dict(policy="restricted", version=1, model_sha256="d"*64))
        self.key = ExecutionKey.build(**self.fields)
        self.actual = [512]*5
        self.config = Configuration.bind(self.key, public_tuple=(21, 11, 2, 2, 0, 0, 13, 0, 0),
                                         workspace_bytes=4096, required_alignment=self.actual, opaque_hex="ab"*64)
        self.evidence = ValidationEvidence("a"*64, "standard normal", "CPu FP64", .001, .3, .004,
                                           (6., 5.9, 6., 6.1, 6.))
        self.cache = ExecutionCache()
        self.cache.put(self.key, self.config)

    def lookup(self, key=None, actual=None, available=8388608, input_hash=None, tolerance=.004):
        return self.cache.lookup(key or self.key, actual or self.actual, available, input_hash or "a"*64, tolerance)

    def test_structural_hits_for_different_inputs_remain_uncertified(self):
        self.assertEqual(self.lookup().status, UNVERIFIED)
        self.cache.record(self.key, self.config, self.evidence)
        self.assertEqual(self.lookup().status, EXACT)
        novel = self.lookup(input_hash="b"*64)
        self.assertEqual(novel.status, UNVERIFIED)
        self.assertEqual(novel.configuration, self.config)
        self.assertIsNone(novel.evidence)
        self.assertEqual(self.lookup(tolerance=.0005).status, FAILED)
        failed = replace(self.evidence, input_sha256="b"*64, relative_l2=None, max_abs=None, failure="launch")
        self.cache.record(self.key, self.config, failed)
        self.assertEqual(self.lookup(input_hash="b"*64).status, FAILED)

    def test_execution_contract_changes_and_actual_resource_checks(self):
        changes = (
            (("dimensions", "m"), 48), (("operation", "batch_count"), 2),
            (("operation", "types", "a"), "fp16"), (("operation", "transpose_a"), "N"),
            (("operation", "matrices", "a", "layout"), "ROW"),
            (("operation", "matrices", "a", "stride_elements"), [64, 1]),
            (("operation", "epilogue"), "relu"), (("operation", "scaling", "beta"), 1),
            (("required_alignment",), [512]*5), (("workspace_bytes",), 4*1024**2),
            (("software", "driver"), "other"), (("software", "lt_version"), 120900),
            (("device", "uuid"), "another"), (("operating", "power_w"), 100),
            (("selector", "version"), 2), (("selector", "model_sha256"), "e"*64),
        )
        for path, value in changes:
            with self.subTest(path=path):
                contract = copy.deepcopy(self.fields)
                target = contract
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                self.assertEqual(self.lookup(key=ExecutionKey.build(**contract)).status, MISS)
        self.assertEqual(self.lookup(actual=[256]*5).status, INCOMPATIBLE)
        self.assertEqual(self.lookup(actual=[1024]*5).status, UNVERIFIED)
        self.assertEqual(self.lookup(available=1024).status, INCOMPATIBLE)
        foreign = ExecutionKey.build(**{**self.fields, "software": {**self.fields["software"], "driver": "x"}})
        with self.assertRaises(ValueError):
            self.cache.put(foreign, self.config)

    def test_replacement_invalidation_and_strict_fallback(self):
        args = self.actual, self.key.workspace_bytes, self.evidence.input_sha256, self.evidence.tolerance
        alternate = ExecutionKey.build(**{**self.fields, "selector": dict(policy="native", version=1, model_sha256=None)})
        self.cache.put(alternate, self.config)
        self.assertEqual(self.cache.strict_fallback(self.key, alternate, *args).status, UNVERIFIED)
        self.assertIsNone(self.cache.strict_fallback(self.key, alternate, *args).configuration)
        self.cache.record(alternate, self.config, self.evidence)
        self.assertEqual(self.cache.strict_fallback(self.key, alternate, *args).status, EXACT)
        vendor = ExecutionKey.build(**{**self.fields, "arithmetic": VENDOR})
        self.assertEqual(self.cache.strict_fallback(self.key, vendor, *args).status, INCOMPATIBLE)
        relaxed = replace(self.config, public_tuple=(21, 11, 2, 1, 0, 0, 13, 0, 0))
        with self.assertRaises(ValueError):
            self.cache.put(self.key, relaxed)
        self.cache.record(self.key, self.config, self.evidence)
        new = replace(self.config, opaque_hex="cd"*64)
        self.cache.put(self.key, new)
        self.assertEqual(self.lookup().status, UNVERIFIED)
        with self.assertRaises(ValueError):
            self.cache.record(self.key, self.config, self.evidence)
        self.assertTrue(self.cache.invalidate(self.key))
        self.assertFalse(self.cache.invalidate(self.key))
        self.assertEqual(self.lookup().status, MISS)

    def test_snapshots_validate_evidence_and_version(self):
        self.cache.record(self.key, self.config, self.evidence)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache-v2.json"
            self.cache.save(path)
            restored = ExecutionCache.load(path)
            hit = restored.lookup(self.key, self.actual, self.key.workspace_bytes, "a"*64, .004)
            self.assertEqual((hit.status, hit.configuration, hit.evidence), (EXACT, self.config, self.evidence))
            data = json.loads(path.read_text())
            for mutation in ("stale", "corrupt", "duplicate"):
                changed = copy.deepcopy(data)
                if mutation == "stale":
                    changed["payload"]["version"] = 1
                elif mutation == "corrupt":
                    changed["payload"]["entries"][0]["configuration"]["opaque_hex"] = "cd"*64
                else:
                    changed["payload"]["entries"].append(changed["payload"]["entries"][0])
                    changed["sha256"] = fingerprint(encode(changed["payload"]))
                path.write_text(json.dumps(changed))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    ExecutionCache.load(path)


class AnalysisTests(unittest.TestCase):
    def test_empty_pools_and_early_winner(self):
        empty = measured_choice((), {}, {}, 1., None)
        self.assertFalse(empty["within5_original"])
        self.assertIsNone(empty["regret_original"])
        selected = measured_choice(("b", "a"), {"a": 2., "b": 2.}, {"a": 4., "b": 3.}, 1., 3.)
        self.assertEqual(selected["selected"], "a")
        self.assertEqual(selected["regret_original"], 3.)
        self.assertAlmostEqual(selected["regret_restricted"], 1/3)
        self.assertEqual(selected["best_in_prefix_us"], 3.)

    def test_membership_and_api_unknowns_are_not_backfilled(self):
        origins = membership(dict(sources=["native:0", "peer:5", "peer:7", "capabilities"]))
        self.assertEqual(origins, ("native", "peer", "enumeration"))
        cfg = {"x": {"status": "checked"}, "y": {"status": "rejected", "rejected": "relative L2"},
               "z": {"status": "measured"}}
        row = describe_api_prefix(("x", "y"), cfg, {"z": 1.}, 1.)
        self.assertEqual((row["known_n"], row["unknown_n"], row["numeric_failures"]), (0, 1, 1))
        self.assertFalse(row["lower_hit"])
        self.assertTrue(row["upper_hit"])
        self.assertFalse(describe_api_prefix(("y",), cfg, {"z": 1.}, 1.)["upper_hit"])

    def test_hit_count_rounding_and_affordable_cost(self):
        self.assertEqual(access_counts(100, 0, 0), (1, 99, 0))
        self.assertEqual(access_counts(100, 1, 10), (2, 88, 10))
        self.assertEqual(access_counts(100, 10, 100), (11, 0, 89))
        self.assertEqual(affordable_generation(100, 70, 2), 15)
        self.assertEqual(affordable_generation(100, 110, 2), -5)


if __name__ == "__main__":
    unittest.main()
