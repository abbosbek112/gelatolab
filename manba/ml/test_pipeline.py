"""Leakage and sanity checks.  .venv/Scripts/python -m unittest discover -s ml"""
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from preprocessing import (FEATURES, SEED, TARGET, OutlierRule, fix_mixed_types,
                           leakage_free_folds, load_raw, parse_rain)
from train_and_export import CSV, OUT, poly_pipeline

raw = load_raw(CSV)
parsed = fix_mixed_types(raw)
data = parsed.drop_duplicates(subset=list(raw.columns)).dropna(subset=[TARGET])
train, test = train_test_split(data, test_size=0.2, random_state=SEED)
results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))


class MixedTypes(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse_rain("12.3mm"), 12.3)
        self.assertEqual(parse_rain("None"), 0.0)
        self.assertEqual(parse_rain("Extreme"), 45.0)
        self.assertTrue(np.isnan(parse_rain("???")))

    def test_none_is_not_missing(self):
        self.assertEqual(int(raw["Rainfall_Intensity"].isna().sum()), 0)
        self.assertEqual(int(parsed["Rain_mm"].isna().sum()), 0)


class Leakage(unittest.TestCase):
    def test_split_shares_no_rows(self):
        columns = list(raw.columns)
        both = pd.concat([train[columns], test[columns]])
        self.assertEqual(int(both.duplicated().sum()), 0)

    def test_fences_ignore_validation_targets(self):
        splitter = KFold(5, shuffle=True, random_state=SEED)
        before = leakage_free_folds(train, splitter)
        train_idx, valid_idx = next(splitter.split(train))
        poisoned = train.copy()
        poisoned.iloc[valid_idx, poisoned.columns.get_loc(TARGET)] = 1e9
        after = leakage_free_folds(poisoned, splitter)
        np.testing.assert_array_equal(before[0][0], after[0][0])

    def test_model_ignores_test_rows(self):
        """Corrupting the test set must not change anything learned from train."""
        poisoned = data.copy()
        poisoned.loc[test.index, TARGET] = 1e9
        poisoned.loc[test.index, "Temperature"] = 0.0
        other_train = poisoned.loc[train.index]
        a, b = OutlierRule().fit(train), OutlierRule().fit(other_train)
        np.testing.assert_array_equal(a.high_, b.high_)
        clean = a.clean(train)
        pipe = poly_pipeline(2).fit(clean[FEATURES], clean[TARGET])
        np.testing.assert_allclose(pipe["impute"].statistics_,
                                   clean[FEATURES].median().to_numpy())
        np.testing.assert_allclose(pipe["impute"].statistics_,
                                   results["regression"]["params"]["poly2"]["medians"], atol=1e-6)

    def test_thresholds_come_from_train(self):
        clean = OutlierRule().fit(train).clean(train)
        np.testing.assert_allclose(results["classification"]["thresholds"],
                                   clean[TARGET].quantile([1 / 3, 2 / 3]), atol=1e-5)


class Results(unittest.TestCase):
    def test_every_injected_train_outlier_removed(self):
        c = results["cleaning"]
        self.assertEqual(c["train_removed_injected"], c["train_injected"])

    def test_rmse_is_root_of_mse(self):
        for model in results["regression"]["models"]:
            self.assertAlmostEqual(model["test"]["rmse"] ** 2, model["test"]["mse"], delta=0.01)
            self.assertGreaterEqual(model["test"]["rmse"], model["test"]["mae"])

    def test_classifiers_beat_baseline_without_overfitting(self):
        c = results["classification"]
        for model in c["models"]:
            self.assertGreater(model["test"]["accuracy"], c["baseline"]["accuracy"] + 0.3)
            self.assertLess(abs(model["cv"]["f1"]["mean"] - model["test"]["f1"]), 0.03)
            self.assertEqual(int(np.sum(model["test"]["confusion"])), results["cleaning"]["test_clean"])

    def test_doctor_states(self):
        states = results["doctor"]["states"]
        self.assertEqual(len(states), 16)
        self.assertLess(states["1111"]["multi"]["own"]["rmse"], states["0000"]["multi"]["own"]["rmse"])
        # Fully fixed Data Doctor line equals the lab's clean line (apart from imputation).
        self.assertAlmostEqual(states["1111"]["line"]["w"], results["lab"]["clean"]["fit"]["w"], delta=0.5)


if __name__ == "__main__":
    unittest.main()
