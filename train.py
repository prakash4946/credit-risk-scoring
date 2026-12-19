"""Train boosted stumps; report AUC, calibration and group approval rates.

Usage:  python3 train.py   (writes results.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data import add_features, generate_applicants, stratified_split
from src.model import (GradientBoostedStumps, approval_rates, calibration_table,
                       expected_calibration_error, roc_auc)

APPROVAL_THRESHOLD = 0.30  # approve if predicted default risk < 30%


def main() -> dict:
    frame = generate_applicants(n=6000, seed=42)
    train, test = stratified_split(frame)
    X_train_df = add_features(train)
    feature_names = list(X_train_df.columns)
    assert "group" not in feature_names  # protected attribute never a feature
    X_train, X_test = X_train_df.to_numpy(), add_features(test).to_numpy()
    y_train, y_test = train["default"].to_numpy(), test["default"].to_numpy()

    model = GradientBoostedStumps(n_estimators=220, learning_rate=0.06)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)

    # Actual default rate among approved/declined, for context.
    approved = probs < APPROVAL_THRESHOLD
    results = {
        "data": "synthetic (generated in src/data.py, seed=42); group is not a model feature",
        "n_total": int(len(frame)), "n_train": int(len(train)), "n_test": int(len(test)),
        "default_rate_test": round(float(y_test.mean()), 4),
        "features": feature_names,
        "n_stumps": len(model.stumps_),
        "train_log_loss_first": round(model.train_log_loss_[0], 4),
        "train_log_loss_last": round(model.train_log_loss_[-1], 4),
        "test_roc_auc": round(roc_auc(y_test, probs), 4),
        "test_brier_score": round(float(np.mean((probs - y_test) ** 2)), 4),
        "test_ece_10_bins": round(expected_calibration_error(y_test, probs), 4),
        "calibration_bins": calibration_table(y_test, probs),
        "fairness_approval": approval_rates(test["group"].to_numpy(), probs,
                                            APPROVAL_THRESHOLD),
        "actual_default_rate_approved": round(float(y_test[approved].mean()), 4),
        "actual_default_rate_declined": round(float(y_test[~approved].mean()), 4),
        "feature_importance": model.feature_importance(feature_names)[:6],
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    fair = results["fairness_approval"]
    print(f"AUC={results['test_roc_auc']:.4f} Brier={results['test_brier_score']:.4f} "
          f"ECE={results['test_ece_10_bins']:.4f}")
    for g, r in fair["by_group"].items():
        print(f"group {g}: approval {r['approval_rate']:.1%} (n={r['n']})")
    print(f"approval-rate difference={fair['approval_rate_difference']:.4f} "
          f"ratio={fair['approval_rate_ratio_min_over_max']:.4f}")
    print(f"wrote {out.name}")
    return results


if __name__ == "__main__":
    main()
