"""Synthetic loan-applicant data with a protected group attribute.

Default risk follows a known logit in financial features. The ``group``
column (A/B) is *not* a model feature; it exists only so approval rates
can be audited. Group B applicants have, on average, somewhat lower
incomes and thinner credit histories in the simulation, which is exactly
the kind of upstream disparity a fairness check should surface.
Synthetic data only -- no real applicants.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "annual_income_k", "debt_to_income", "credit_history_years",
    "utilization", "past_delinquencies", "employment_years",
    "loan_amount_k", "savings_k", "age",
]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def generate_applicants(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    if n < 300:
        raise ValueError("n must be at least 300")
    rng = np.random.default_rng(seed)
    group_b = rng.random(n) < 0.42
    income = rng.lognormal(mean=4.05, sigma=0.52, size=n)  # $k
    income = np.where(group_b, income * 0.86, income).clip(12, 420)
    history = rng.gamma(shape=2.0, scale=4.2, size=n)
    history = np.where(group_b, history * 0.82, history).clip(0, 35)
    dti = rng.beta(2.2, 4.5, n).clip(0.02, 0.85)
    utilization = rng.beta(2.0, 3.4, n)
    delinquencies = rng.poisson(lam=0.45 + 1.1 * utilization, size=n).clip(0, 7)
    employment = rng.gamma(shape=1.8, scale=3.4, size=n).clip(0, 40)
    loan = (income * rng.uniform(0.15, 1.5, n)).clip(2, 260)
    savings = rng.lognormal(mean=2.2, sigma=1.0, size=n).clip(0, 300)
    age = rng.normal(41, 12, n).clip(19, 78)

    logit = (
        -2.35
        - 0.011 * income
        + 2.6 * dti
        - 0.075 * history
        + 1.9 * utilization
        + 0.52 * delinquencies
        - 0.055 * employment
        + 0.0045 * loan
        - 0.006 * savings
        + 0.9 * np.maximum(dti - 0.45, 0) * utilization * 4  # interaction
        + rng.normal(0, 0.30, n)
    )
    default = (rng.random(n) < _sigmoid(logit)).astype(int)
    return pd.DataFrame({
        "annual_income_k": income.round(1), "debt_to_income": dti.round(3),
        "credit_history_years": history.round(1),
        "utilization": utilization.round(3),
        "past_delinquencies": delinquencies.astype(float),
        "employment_years": employment.round(1),
        "loan_amount_k": loan.round(1), "savings_k": savings.round(1),
        "age": age.round(0), "group": np.where(group_b, "B", "A"),
        "default": default,
    })


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Affordability ratios a stump can split on directly.

    ``group`` is deliberately excluded: the model never sees it.
    """
    out = frame[FEATURES].copy().astype(float)
    out["loan_to_income"] = out["loan_amount_k"] / out["annual_income_k"]
    out["savings_months_of_income"] = 12 * out["savings_k"] / out["annual_income_k"]
    out["dti_x_utilization"] = out["debt_to_income"] * out["utilization"]
    out["thin_file"] = (out["credit_history_years"] < 2).astype(float)
    out["log_income"] = np.log(out["annual_income_k"])
    return out


def stratified_split(frame, label="default", test_frac=0.25, seed=11):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for _, group in frame.groupby(label):
        idx = rng.permutation(group.index.to_numpy())
        cut = int(len(idx) * test_frac)
        test_idx.extend(idx[:cut]); train_idx.extend(idx[cut:])
    train = frame.loc[train_idx].sample(frac=1, random_state=seed).reset_index(drop=True)
    test = frame.loc[test_idx].sample(frac=1, random_state=seed).reset_index(drop=True)
    return train, test
