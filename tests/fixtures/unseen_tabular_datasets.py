"""Fictional data for schema-independent acceptance tests; no external inputs."""

import numpy as np
import pandas as pd


def banking() -> pd.DataFrame:
    rng = np.random.default_rng(283)
    ages = np.r_[np.tile([36, 37, 38, 39, 40], 4), np.tile([41, 42, 43, 45, 48, 50, 51, 54], 10)]
    owning = np.r_[np.arange(20) < 6, rng.permutation(80) < 52]
    return pd.DataFrame({
        "müşteri_kodu": [f"FICT-BANK-{i // 2:03d}" for i in range(100)],
        "işlem_kodu": [f"FICT-TRANSACTION-{i:03d}" for i in range(100)],
        "yaş": ages,
        "konut": np.where(owning, "ev_sahibi", "kiracı"),
        "borç_durumu": np.where(rng.random(100) < 0.4, "borçlu", "borçsuz"),
        "işlem_tutarı": np.round(rng.lognormal(6, 0.6, 100), 2),
    })


def energy() -> pd.DataFrame:
    rng = np.random.default_rng(911)
    rows = 120
    zone = np.where(np.arange(rows) % 3, "offshore", "inland")
    generation = np.round(rng.normal(np.where(zone == "offshore", 550, 150), 35), 2)
    return pd.DataFrame({
        "array_token": [f"FICT-ARRAY-{i // 3:03d}" for i in range(rows)],
        "terrain": zone,
        "gross_yield": generation,
        "net_yield": np.round(generation * 0.8, 2),
        "telemetry": np.where((np.arange(rows) % 10 == 0) | ((zone == "inland") & (np.arange(rows) % 4 == 0)), np.nan, np.round(rng.normal(100, 12, rows))),
        "observations": [f"Fictional maintenance inspection recorded a routine operation at checkpoint {i:03d}." for i in range(rows)],
    })
