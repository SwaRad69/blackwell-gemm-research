"""CPU-only regression tests for Phase 7G replay, proposal accounting and cache."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from phase7g import NO_NATIVE, Proposal, evaluate_prefix, native_order, prior_order, random_order, rank_predictions
from phase7g_audit import checker_counts, crossover
from phase7g_cache import CacheKey, Configuration, ConfigurationCache


class ReplayTests(unittest.TestCase):
    def test_selection_uses_only_early_timings_and_ties_use_tag(self):
        early = {"a": 4, "b": 4, "c": 5}
        retimed = {"a": 8, "b": 5, "c": 4}
        self.assertEqual(evaluate_prefix(("c", "b", "a"), early, retimed), ("a", 8, 4))
        self.assertEqual(evaluate_prefix(("c",), early, retimed), ("c", 4, 4))

    def test_native_prior_and_rank_ties(self):
        items = (Proposal("a", NO_NATIVE, (0,)), Proposal("b", 2, (1,)),
                 Proposal("c", 1, (7,)), Proposal("d", NO_NATIVE, (2,)))
        self.assertEqual(native_order(items), (2, 1, 0, 3))
        self.assertEqual(prior_order(items, "bf16", {("bf16", "d"): 0}, 1), (3, 0, 1, 2))
        np.testing.assert_array_equal(rank_predictions(np.array([2, 3, 3, 0, 2])), [1, 2, 0, 4, 3])
        order = random_order(items, 2797, "shape", "bf16")
        self.assertEqual(order, random_order(items, 2797, "shape", "bf16"))
        self.assertEqual(sorted(order), list(range(len(items))))

    def test_api_count_distinguishes_failed_reconstruction_check_and_bind(self):
        records = {
            "first": dict(status="measured", reconstructed_status="checked", native_default=True, attempt_position=0),
            "init": dict(status="AlgoInit"),
            "set": dict(status="ConfigSet", field="tile"),
            "readback": dict(status="readback_mismatch"),
            "check": dict(status="AlgoCheck"),
            "reject": dict(status="rejected", attempt_position=1),
            "workspace": dict(status="workspace"),
        }
        result = checker_counts(records, [dict(init_rc=0), dict(init_rc=1)])
        self.assertEqual(result["reconstruction_algo_check"], 4)
        self.assertEqual(result["vendor_blob_algo_check"], 1)
        self.assertEqual(result["bind_algo_check"], 2)
        self.assertEqual(result["all_algo_check"], 7)
        self.assertEqual(result["capability_queries_upper"], 8)

    def test_crossover_first_strict_win_and_equal_slopes(self):
        self.assertEqual(crossover(10, 1, 0, 2), ("left", 11))
        self.assertEqual(crossover(0, 2, 10, 1), ("right", 11))
        self.assertEqual(crossover(1, 2, 2, 2), ("left", 1))
        self.assertEqual(crossover(2, 2, 2, 2), ("tie", None))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.fields = dict(dimensions=dict(m=12, n=32, k=48),
                           operation=dict(input="bf16", output="bf16", accumulation="fp32", order="COL",
                                          stride=[48, 1], alignment=256, epilogue="default",
                                          scale="fp32", alpha=1, beta=0),
                           workspace_bytes=8 * 1024**2, device=dict(uuid="gpu-a"), software=dict(driver="582.05"),
                           operating=dict(power_w=105, ac=1), validation=dict(input_sha256="example", tolerance=.004),
                           policy="ML-top5-A")
        self.key = CacheKey.build(**self.fields)
        self.cfg = Configuration((21, 11, 1, 0, 0, 0, 13, 0, 0), 4096, "aabb")

    def test_contract_changes_miss_and_explicit_invalidation(self):
        cache = ConfigurationCache()
        self.assertIsNone(cache.get(self.key))
        cache.put(self.key, self.cfg)
        self.assertEqual(cache.get(CacheKey.build(**dict(reversed(list(self.fields.items()))))), self.cfg)
        for group, field, value in (
            ("dimensions", "m", 13), ("operation", "input", "fp16"), ("operation", "output", "fp32"),
            ("operation", "accumulation", "fp16"), ("operation", "stride", [64, 1]),
            ("operation", "order", "ROW"), ("operation", "alignment", 512),
            ("operation", "epilogue", "relu"), ("operation", "scale", "fp16"),
            ("operation", "alpha", 2), ("device", "uuid", "gpu-b"), ("software", "driver", "582.06"),
            ("operating", "power_w", 115), ("operating", "ac", 0), ("validation", "tolerance", .001),
            ("validation", "input_sha256", "different"),
        ):
            with self.subTest(group=group, field=field):
                changed = copy.deepcopy(self.fields)
                changed[group][field] = value
                self.assertIsNone(cache.get(CacheKey.build(**changed)))
        self.assertIsNone(cache.get(CacheKey.build(**{**self.fields, "policy": "native"})))
        small = CacheKey.build(**{**self.fields, "workspace_bytes": 0})
        self.assertIsNone(cache.get(small))
        with self.assertRaises(ValueError):
            cache.put(small, self.cfg)
        self.assertTrue(cache.invalidate(self.key))
        self.assertFalse(cache.invalidate(self.key))
        self.assertIsNone(cache.get(self.key))

    def test_snapshot_round_trip_rejects_stale_corrupt_and_duplicate_records(self):
        cache = ConfigurationCache()
        cache.put(self.key, self.cfg)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.json"
            cache.save(path)
            self.assertEqual(ConfigurationCache.load(path).get(self.key), self.cfg)
            original = json.loads(path.read_text(encoding="utf-8"))
            for change in ("version", "fingerprint", "duplicate"):
                altered = copy.deepcopy(original)
                if change == "version":
                    altered["version"] += 1
                elif change == "fingerprint":
                    altered["entries"][0]["fingerprint"] = "bad"
                else:
                    altered["entries"].append(altered["entries"][0])
                path.write_text(json.dumps(altered), encoding="utf-8")
                with self.subTest(change=change), self.assertRaises(ValueError):
                    ConfigurationCache.load(path)
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                ConfigurationCache.load(path)


if __name__ == "__main__":
    unittest.main()
