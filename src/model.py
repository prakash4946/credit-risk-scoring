"""Gradient-boosted decision stumps, calibration and fairness metrics.

Boosting for log loss, from scratch: start from the base log-odds, then
repeatedly fit a one-split stump to the residuals ``y - p`` and set leaf
values with a Newton step ``sum(r) / sum(p(1-p))``, shrunk by the
learning rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


@dataclass
class Stump:
    feature: int
    threshold: float
    left_value: float
    right_value: float

    def predict(self, X):
        return np.where(X[:, self.feature] <= self.threshold,
                        self.left_value, self.right_value)


class GradientBoostedStumps:
    def __init__(self, n_estimators=220, learning_rate=0.06, min_leaf=40,
                 n_thresholds=24, subsample=0.8, seed=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.min_leaf = min_leaf
        self.n_thresholds = n_thresholds
        self.subsample = subsample
        self.seed = seed

    def _best_stump(self, X, residuals, p):
        """Exhaustively search feature/threshold splits minimising SSE."""
        best = None  # (sse, feature, threshold, left_idx, right_idx)
        n, n_features = X.shape
        for j in range(n_features):
            column = X[:, j]
            thresholds = np.unique(np.quantile(
                column, np.linspace(0.04, 0.96, self.n_thresholds)))
            for t in thresholds:
                left = column <= t
                n_left = int(left.sum())
                if n_left < self.min_leaf or n - n_left < self.min_leaf:
                    continue
                r_left, r_right = residuals[left], residuals[~left]
                sse = float(((r_left - r_left.mean()) ** 2).sum()
                            + ((r_right - r_right.mean()) ** 2).sum())
                if best is None or sse < best[0]:
                    best = (sse, j, float(t), left)
        if best is None:
            raise ValueError("no valid stump split found")
        _, feature, threshold, left = best
        # Newton leaf values for log loss, with a small ridge for safety.
        def leaf(mask):
            denom = float(np.sum(p[mask] * (1 - p[mask]))) + 1.0
            return float(np.sum(residuals[mask]) / denom)
        return Stump(feature, threshold, leaf(left), leaf(~left))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        base_rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        self.init_log_odds_ = float(np.log(base_rate / (1 - base_rate)))
        scores = np.full(len(y), self.init_log_odds_)
        rng = np.random.default_rng(self.seed)
        self.stumps_ = []
        self.train_log_loss_ = []
        for _ in range(self.n_estimators):
            p = sigmoid(scores)
            residuals = y - p
            if self.subsample < 1.0:
                idx = rng.choice(len(y), size=int(self.subsample * len(y)),
                                 replace=False)
                stump = self._best_stump(X[idx], residuals[idx], p[idx])
            else:
                stump = self._best_stump(X, residuals, p)
            scores = scores + self.learning_rate * stump.predict(X)
            self.stumps_.append(stump)
            p_new = np.clip(sigmoid(scores), 1e-12, 1 - 1e-12)
            self.train_log_loss_.append(
                float(-np.mean(y * np.log(p_new) + (1 - y) * np.log(1 - p_new))))
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        scores = np.full(len(X), self.init_log_odds_)
        for stump in self.stumps_:
            scores = scores + self.learning_rate * stump.predict(X)
        return scores

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))

    def feature_importance(self, feature_names):
        """Total absolute leaf contribution per feature, normalised."""
        totals = np.zeros(len(feature_names))
        for stump in self.stumps_:
            totals[stump.feature] += abs(stump.left_value) + abs(stump.right_value)
        if totals.sum() > 0:
            totals = totals / totals.sum()
        return sorted(
            ({"feature": n, "importance": round(float(v), 4)}
             for n, v in zip(feature_names, totals)),
            key=lambda r: r["importance"], reverse=True)


def roc_auc(y_true, scores) -> float:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    n_pos, n_neg = int((y_true == 1).sum()), int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for ties.
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def calibration_table(y_true, probs, n_bins=10):
    """Equal-width probability bins: mean prediction vs observed rate."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for b in range(n_bins):
        mask = (probs >= edges[b]) & (probs < edges[b + 1] if b < n_bins - 1
                                       else probs <= edges[b + 1])
        if mask.sum() == 0:
            continue
        rows.append({
            "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
            "count": int(mask.sum()),
            "mean_predicted": round(float(probs[mask].mean()), 4),
            "observed_default_rate": round(float(y_true[mask].mean()), 4),
        })
    return rows


def expected_calibration_error(y_true, probs, n_bins=10) -> float:
    """ECE: count-weighted mean |predicted - observed| across bins."""
    table = calibration_table(y_true, probs, n_bins)
    total = sum(r["count"] for r in table)
    return float(sum(r["count"] / total
                     * abs(r["mean_predicted"] - r["observed_default_rate"])
                     for r in table))


def approval_rates(groups, probs, threshold):
    """Approval = predicted default risk below ``threshold``, per group."""
    groups = np.asarray(groups)
    approved = np.asarray(probs) < threshold
    rates = {}
    for g in sorted(set(groups.tolist())):
        mask = groups == g
        rates[g] = {"n": int(mask.sum()),
                    "approval_rate": round(float(approved[mask].mean()), 4)}
    values = [r["approval_rate"] for r in rates.values()]
    return {
        "threshold": threshold, "by_group": rates,
        "approval_rate_difference": round(max(values) - min(values), 4),
        "approval_rate_ratio_min_over_max":
            round(min(values) / max(values), 4) if max(values) else None,
    }
