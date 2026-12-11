"""CPU checks of the Phase 7 development protocol and all model interfaces."""

from dataclasses import replace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import phase7ml as ml
import phase7ml_data as data


class DevelopmentProtocolTests(TestCase):
    @classmethod
    def setUpClass(cls):
        opened = []
        actual_read = data.read

        def tracked_read(path):
            opened.append(path)
            return actual_read(path)

        with patch.object(data, "read", tracked_read):
            cls.items, _ = data.load(data.PILOT, allowed_splits=("train",))
        cls.receipt_names = [p.name for p in opened if p.parent.name == "cases"]

    def test_loader_opens_only_training_receipts(self):
        manifest = data.read(data.PILOT / "manifest.json")
        permitted = {f"{row['shape_id']}-{kind}.json" for row in manifest if row["split"] == "train"
                     for kind in data.PRECISIONS}
        self.assertEqual(set(self.receipt_names), permitted)
        self.assertEqual(len(self.receipt_names), len(permitted))
        with self.assertRaisesRegex(ValueError, "train/validation"):
            data.load(data.PILOT, allowed_splits=("test",))

    def test_grouped_folds_and_nested_budgets_preserve_shape_pairs(self):
        all_test = set()
        for train, held in ml.grouped_folds(self.items):
            train_ids = {w.shape_id for w in train}
            held_ids = {w.shape_id for w in held}
            self.assertFalse(train_ids & held_ids)
            self.assertFalse(all_test & held_ids)
            self.assertEqual(len(held), 2 * len(held_ids))
            all_test.update(held_ids)
        self.assertEqual(all_test, {w.shape_id for w in self.items})
        previous = set()
        for budget, sample in ml.nested_shapes(self.items, 42, (10, 25, 50)):
            ids = {w.shape_id for w in sample}
            self.assertLessEqual(previous, ids)
            self.assertEqual(len(sample), 2 * budget)
            previous = ids

    def test_targets_ignore_retime_and_unspecified_geometry_stays_missing(self):
        item = next(w for w in self.items if np.isnan(w.descriptors[list(w.limited), data.WIDTH["A"]]).any())
        changed = replace(item, candidates=tuple(replace(c, retime_us=9999) for c in item.candidates))
        np.testing.assert_array_equal(ml.early_ratios(item), ml.early_ratios(changed))
        unknown = np.isnan(item.descriptors[:, data.WIDTH["A"]])
        reuse = [data.FEATURE_NAMES["D"].index(name) for name in ("x_tile_reuse", "w_tile_reuse")]
        self.assertTrue(np.isnan(item.descriptors[unknown][:, reuse]).all())
        self.assertNotIn("retime_us", data.FEATURE_NAMES["D"])
        self.assertNotIn("relative_l2", data.FEATURE_NAMES["D"])

    def test_all_models_choose_from_supplied_candidates(self):
        train, evaluation = next(ml.grouped_folds(self.items))
        for method in ml.MODELS:
            model = ml.fit(method, train[:18], "D", n_estimators=3)
            pick = ml.model_selector(method, model, "D")
            for workload in evaluation[:3]:
                self.assertIn(pick(workload, workload.limited), workload.limited)
        src = ml.fit("xgb_regression", train[:18], "D", n_estimators=3)
        adapted = ml.fit("xgb_regression", train[18:36], "D", n_estimators=2, initial=src.get_booster())
        self.assertEqual(src.get_booster().num_boosted_rounds(), 3)
        self.assertEqual(adapted.get_booster().num_boosted_rounds(), 5)

    def test_exact_vendor_can_be_ineligible_and_missing_transfer_stays_unknown(self):
        item = next(w for w in self.items if not w.candidates[w.default].strict)
        index = ml.fixed_selector("vendor_default", [])(item, item.limited)
        self.assertEqual(index, item.default)
        self.assertNotIn(index, item.limited)
        known = ml.eligible_winner(item)
        self.assertEqual(ml.direct_choice(item, known), (known, "measured"))
        unknown = replace(known, tag="nonexistent")
        match, status = ml.direct_choice(item, unknown)
        self.assertEqual(status, "unproposed")
        self.assertIsNone(match)
        self.assertIsNone(ml.evaluation(item, match)["regret"])


if __name__ == "__main__":
    main()
