"""Offline tests for the design, sealed verification and repeat alignment."""

import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from legion_power import read, save
from phase7a import DATA, digest
from phase7a_manifest import KINDS
from phase7b_analysis import checked_receipts, verify_manifest, verify_repeats
from phase7b_manifest import cohorts


class DesignTests(unittest.TestCase):
    def test_cohorts_preserve_splits_and_repeat_only_development(self):
        manifest = verify_manifest()
        design = cohorts()
        tuples = {label: {s["shape_id"] for s in rows} for label, rows in design.items()}
        self.assertEqual([len(design[label]) for label in ("development", "final", "repeat")], [112, 40, 12])
        self.assertTrue(tuples["repeat"] <= tuples["development"])
        self.assertFalse(tuples["final"] & tuples["development"])
        self.assertEqual(tuples["final"], {s["shape_id"] for s in manifest if s["split"] == "test"})
        self.assertTrue(all(s["broad"] for s in design["final"]))
        self.assertEqual(sum(s["broad"] for s in design["development"]), 18)
        self.assertEqual(Counter(s["split"] for s in design["repeat"]), {"train":9, "validation":3})

    def test_final_mode_verifies_raw_without_candidate_export(self):
        shape = next(s for s in read(DATA / "manifest.json") if s["split"] == "train" and not s["broad"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for file in ("manifest.json", "design.json", "contract.json"):
                shutil.copyfile(DATA / file, root / file)
            (root / "cases").mkdir()
            (root / "sessions").mkdir()
            receipts = {}
            for kind in KINDS:
                key = f"{shape['shape_id']}-{kind}"
                destination = root / "cases" / f"{key}.json"
                shutil.copyfile(DATA / "cases" / destination.name, destination)
                receipts[key] = digest(destination)
                session = read(destination)["session_id"] + ".json"
                shutil.copyfile(DATA / "sessions" / session, root / "sessions" / session)
            save(root / "progress.json", dict(status="complete", receipts=receipts))
            with patch("phase7b_analysis.candidate_rows", side_effect=AssertionError("sealed export")):
                result, candidates, workloads, budget = checked_receipts(root, [shape], sealed=True)
                self.assertEqual(result["workloads"], 2)
                self.assertTrue(result["restoration_verified"])
                self.assertEqual((candidates, workloads, budget), ({}, [], []))
                self.assertNotIn("measured", result)
                self.assertEqual(result["candidate_receipts"], 40)
                self.assertFalse(any("latency" in key or "regret" in key for key in result))
            save(root / "progress.json", dict(status="interrupted", receipts=receipts))
            with self.assertRaisesRegex(ValueError, "collection incomplete"):
                checked_receipts(root, [shape], sealed=True, allow_partial=True)
            summary, _, _, _ = checked_receipts(root, [shape], allow_partial=True)
            self.assertEqual(summary["collection_status"], "interrupted")
            self.assertEqual(summary["complete_shapes_by_split"], {"train": 1})

    def test_repeat_reports_an_unmeasured_counterpart_as_unknown(self):
        key = ("m32-n32-k32", "bf16")
        identity = dict(session_id="one", split="train", seed=1, timing_seed=3, input_sha256="same")
        repeat = dict(identity, session_id="two", timing_seed=5)
        a = dict(tag="a", strict=True, cohort="limited", select_us=1, retime_us=1, graph_us=1)
        b = dict(a, tag="b", select_us=2, retime_us=2, graph_us=2)
        report = verify_repeats({key:(identity, [a, b])}, {key:(repeat, [b])})[0]
        self.assertEqual(report["matched"], 1)
        self.assertIsNone(report["primary_pick_repeat_penalty_pct"])
        self.assertIsNone(report["primary_pick_abs_change_pct"])


if __name__ == "__main__":
    unittest.main()
