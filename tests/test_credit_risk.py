import unittest

import numpy as np

from src.data import add_features, generate_applicants, stratified_split
from src.model import (GradientBoostedStumps, approval_rates,
                       calibration_table, expected_calibration_error, roc_auc)


class TestData(unittest.TestCase):
    def test_group_is_not_a_feature(self):
        feats = add_features(generate_applicants(400, seed=1))
        self.assertNotIn("group", feats.columns)
        self.assertIn("loan_to_income", feats.columns)

    def test_split_preserves_default_rate(self):
        frame = generate_applicants(4000, seed=2)
        train, test = stratified_split(frame)
        self.assertAlmostEqual(train["default"].mean(), test["default"].mean(), delta=0.02)


class TestBoosting(unittest.TestCase):
    def test_learns_and_loss_decreases(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(800, 3))
        y = (X[:, 0] + 0.8 * X[:, 1] + rng.normal(0, 0.7, 800) > 0).astype(int)
        model = GradientBoostedStumps(n_estimators=80, learning_rate=0.1).fit(X, y)
        self.assertLess(model.train_log_loss_[-1], model.train_log_loss_[0])
        self.assertGreater(roc_auc(y, model.predict_proba(X)), 0.85)
        probs = model.predict_proba(X)
        self.assertTrue(((probs > 0) & (probs < 1)).all())

    def test_stumps_use_valid_features(self):
        rng = np.random.default_rng(1)
        X, y = rng.normal(size=(300, 2)), (rng.random(300) < 0.4).astype(int)
        model = GradientBoostedStumps(n_estimators=10).fit(X, y)
        self.assertTrue(all(s.feature in (0, 1) for s in model.stumps_))


class TestMetrics(unittest.TestCase):
    def test_perfect_calibration_has_low_ece(self):
        rng = np.random.default_rng(0)
        probs = rng.uniform(0.05, 0.95, 20000)
        y = (rng.random(20000) < probs).astype(int)
        self.assertLess(expected_calibration_error(y, probs), 0.02)
        table = calibration_table(y, probs)
        self.assertEqual(sum(r["count"] for r in table), 20000)

    def test_approval_rates(self):
        groups = np.array(["A", "A", "B", "B"])
        probs = np.array([0.1, 0.2, 0.1, 0.9])
        out = approval_rates(groups, probs, threshold=0.3)
        self.assertEqual(out["by_group"]["A"]["approval_rate"], 1.0)
        self.assertEqual(out["by_group"]["B"]["approval_rate"], 0.5)
        self.assertAlmostEqual(out["approval_rate_ratio_min_over_max"], 0.5)


if __name__ == "__main__":
    unittest.main()
