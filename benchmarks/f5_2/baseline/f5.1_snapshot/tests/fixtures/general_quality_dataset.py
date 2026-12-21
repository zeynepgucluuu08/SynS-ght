"""Seeded fictional fixture for profile-driven synthesis quality regression tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_general_quality_dataset(seed: int = 811, rows: int = 600) -> pd.DataFrame:
    """Generate synthetic-but-source rows with independent, conditional, and derived patterns."""
    rng = np.random.default_rng(seed)
    segments = np.array(["standard", "advanced", "premier"])
    segment = rng.choice(segments, size=rows, p=[0.48, 0.34, 0.18])
    facility_by_segment = {
        "standard": "Hub-North",
        "advanced": "Hub-Central",
        "premier": "Hub-South",
    }
    base_spend = {"standard": 35.0, "advanced": 90.0, "premier": 180.0}
    spend = np.array([base_spend[item] for item in segment]) + rng.normal(0, 5, rows)
    unit_price = np.array([base_spend[item] / 3 for item in segment]) + rng.normal(0, 1, rows)
    units = rng.integers(1, 7, size=rows)
    total_value = np.round(units * unit_price, 2)
    state = rng.choice(["open", "closed"], size=rows, p=[0.28, 0.72])
    start = np.datetime64("2025-01-01") + rng.integers(0, 320, size=rows).astype("timedelta64[D]")
    elapsed = rng.integers(1, 15, size=rows).astype("timedelta64[D]")
    completion = pd.Series(start + elapsed)
    completion.loc[state == "open"] = pd.NaT

    return pd.DataFrame({
        "segment": segment,
        "facility": [facility_by_segment[item] for item in segment],
        "monthly_spend": np.round(spend, 2),
        "units": units.astype(int),
        "unit_price": np.round(unit_price, 2),
        "total_value": total_value,
        "state": state,
        "completion_date": completion,
        "independent_score": rng.normal(50, 12, rows).round(3),
    })
