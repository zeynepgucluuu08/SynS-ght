"""Recalculate frozen F5.2 privacy screens with consistent datetime units."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "benchmarks/f5_3/baseline/source_snapshot"
HARNESS_PATH = ROOT / "benchmarks/f5_3/baseline/harness_snapshot/run_benchmark.py"
sys.path.insert(0, str(SNAPSHOT))
os.environ["DATASYNTH_BENCHMARK_ROOT"] = str(SNAPSHOT)

spec = importlib.util.spec_from_file_location("frozen_f52_privacy_harness", HARNESS_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("Frozen F5.2 benchmark harness could not be loaded.")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


def _normalize_datetime_units_during_screen() -> None:
    original = pd.to_datetime

    def to_datetime_ns(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if isinstance(result, (pd.Series, pd.DatetimeIndex)) and pd.api.types.is_datetime64_any_dtype(result.dtype):
            return result.astype("datetime64[ns]")
        return result

    pd.to_datetime = to_datetime_ns  # type: ignore[assignment]
    try:
        records = {case: harness._privacy_holdout(case, 2026) for case in ("employee", "orders", "generalization")}
    finally:
        pd.to_datetime = original  # type: ignore[assignment]

    output = {
        "baseline": "Frozen F5.2 implementation and harness; only evaluator date-unit normalization corrected",
        "distance_definition": "F5.2 mixed normalized Manhattan; numeric/date scaled by training IQR, categorical mismatch=1, missing pairs omitted; threshold 0.01",
        "date_unit_correction": "Normalize datetime series to datetime64[ns] before extracting epoch values; preserve the same feature set, scaling, and threshold.",
        "privacy_holdout": records,
        "contains_row_data": False,
        "export_authorized": False,
    }
    path = ROOT / "benchmarks/f5_3/baseline/f5_2_corrected_privacy_results.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path), "privacy": records}, indent=2))


if __name__ == "__main__":
    _normalize_datetime_units_during_screen()
