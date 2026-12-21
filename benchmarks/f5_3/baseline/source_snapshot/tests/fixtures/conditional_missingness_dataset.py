"""Independent fictional fixture for probabilistic missingness generalization."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_conditional_missingness_dataset(seed: int = 1701, rows: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cohort = rng.choice(["common-a", "common-b", "sparse"], size=rows, p=[0.49, 0.4975, 0.0125])
    secondary_group = cohort.copy()
    flip = rng.random(rows) < 0.07
    secondary_group[flip] = rng.choice(["common-a", "common-b"], size=int(flip.sum()))
    lifecycle = rng.choice(["ready", "paused"], size=rows, p=[0.72, 0.28])

    metric_missing_probability = np.select(
        [cohort == "common-a", cohort == "common-b", cohort == "sparse"],
        [0.12, 0.68, 0.82],
        default=0.3,
    )
    metric_missing = rng.random(rows) < metric_missing_probability
    shared_missing_probability = np.where(lifecycle == "paused", 0.72, 0.08)
    shared_missing = rng.random(rows) < shared_missing_probability
    date_missing_probability = np.select(
        [cohort == "common-a", cohort == "common-b", cohort == "sparse"],
        [0.18, 0.56, 0.74],
        default=0.3,
    )
    date_missing = rng.random(rows) < date_missing_probability

    base = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 400, size=rows), unit="D")
    elapsed = rng.integers(2, 181, size=rows)
    event_dates = [None if date_missing[index] else (base[index] + pd.Timedelta(days=int(elapsed[index]))).strftime("%Y-%m-%d") for index in range(rows)]
    dispatch_dates = [None if shared_missing[index] else (base[index] + pd.Timedelta(days=int(elapsed[index]))).strftime("%Y-%m-%d") for index in range(rows)]
    campaign_codes = [None if shared_missing[index] else f"campaign-{int(rng.integers(1, 5))}" for index in range(rows)]

    return pd.DataFrame({
        "record_key": [f"FICTIVE-{index:05d}" for index in range(rows)],
        "cohort": cohort,
        "secondary_group": secondary_group,
        "lifecycle": lifecycle,
        "optional_metric": [None if metric_missing[index] else float(rng.normal(50 + (cohort[index] == "common-b") * 25, 8)) for index in range(rows)],
        "reference_date": [value.strftime("%Y-%m-%d") for value in base],
        "conditional_date": event_dates,
        "dispatch_date": dispatch_dates,
        "campaign_code": campaign_codes,
        "independent_score": rng.normal(100, 15, size=rows).round(3),
    })
