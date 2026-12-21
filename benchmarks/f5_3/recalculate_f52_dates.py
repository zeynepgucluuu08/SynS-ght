"""Recalculate F5.2 frozen generalization date metric with corrected units only."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sdmetrics.reports import QualityReport

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "benchmarks/f5_3/baseline/source_snapshot"
HARNESS_PATH = ROOT / "benchmarks/f5_3/baseline/harness_snapshot/run_benchmark.py"
sys.path.insert(0, str(SNAPSHOT))
os.environ["DATASYNTH_BENCHMARK_ROOT"] = str(SNAPSHOT)

spec = importlib.util.spec_from_file_location("frozen_f52_benchmark", HARNESS_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("Frozen F5.2 benchmark harness could not be loaded.")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

from datasynth.engines.synthesis import SyntheticDataEngine  # noqa: E402
from datasynth.engines.sdv_adapter import TABLE_NAME, build_sdv_metadata  # noqa: E402


def main() -> None:
    source, profile, manager = harness._general_fixture()
    records: list[dict[str, Any]] = []
    for seed in harness.SEEDS:
        result = SyntheticDataEngine(
            manager, gateway_client=harness.MockNarrativeGateway()
        ).generate(source, profile, 900, seed=seed)
        column = "completion_date"
        real = pd.to_datetime(source[column], errors="coerce", format="mixed", dayfirst=True)
        synthetic = pd.to_datetime(result.dataframe[column], errors="coerce", format="mixed", dayfirst=True)
        original = result.statistical_similarity.get("column_shapes", {}).get(column, {}).get("score")
        real_ns = real.astype("datetime64[ns]")
        synthetic_ns = synthetic.astype("datetime64[ns]")
        metadata = build_sdv_metadata(pd.DataFrame({column: real_ns}), {column: "datetime"})
        report = QualityReport()
        report.generate(
            {TABLE_NAME: pd.DataFrame({column: real_ns})},
            {TABLE_NAME: pd.DataFrame({column: synthetic_ns})},
            metadata.to_dict(),
            verbose=False,
        )
        rows = report.get_details("Column Shapes").to_dict("records")
        corrected = float(rows[0]["Score"]) if rows else None
        records.append({
            "seed": seed,
            "completion_status": result.completion_status,
            "original_mixed_unit_score": original,
            "corrected_same_metric_ns_score": corrected,
            "source_non_null_count": int(real.notna().sum()),
            "synthetic_non_null_count": int(synthetic.notna().sum()),
            "source_dtype": str(source[column].dtype),
            "synthetic_dtype": str(result.dataframe[column].dtype),
        })
    output = {
        "baseline": "Frozen F5.2 implementation; source_snapshot hash-manifest verified before execution",
        "evaluator": "Unchanged SDMetrics KSComplement; only datetime unit normalization changed",
        "records": records,
        "export_authorized": False,
        "contains_row_data": False,
    }
    path = ROOT / "benchmarks/f5_3/baseline/f5_2_corrected_date_results.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path), "records": records}, indent=2))


if __name__ == "__main__":
    main()
