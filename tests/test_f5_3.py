"""Focused F5.3 tests for the benchmark-only adapters and unseen fixture."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.f5_3.backend_adapters import BenchmarkBackendAdapter
from benchmarks.f5_3 import run_benchmark
from benchmarks.f5_2.run_benchmark import _general_fixture
from datasynth.engines.sdv_adapter import build_sdv_metadata
from datasynth.engines.synthesis import SyntheticDataEngine
from datasynth.evaluation import EvaluationPolicy, QualityAndPrivacyEvaluator
from tests.fixtures.unseen_urban_forestry_dataset import generate_unseen_urban_forestry_dataset
from tests.test_synthesis import _profile_with_semantics


def _tiny_training_data() -> tuple[pd.DataFrame, object]:
    frame = pd.DataFrame({
        "amount": np.linspace(1.0, 20.0, 80),
        "group": np.resize(np.array(["a", "b", "c", "d"]), 80),
    })
    metadata = build_sdv_metadata(frame, {"amount": "numerical", "group": "categorical"})
    return frame, metadata


@pytest.mark.parametrize("backend", ["gaussian_copula", "ctgan", "tvae"])
def test_f5_3_adapter_fit_sample_and_capture_raw_output(backend: str) -> None:
    frame, metadata = _tiny_training_data()
    overrides = None
    if backend == "ctgan":
        overrides = {"epochs": 2, "batch_size": 20, "pac": 10}
    elif backend == "tvae":
        overrides = {"epochs": 2, "batch_size": 20}
    adapter = BenchmarkBackendAdapter(backend, overrides=overrides)

    sampled, timings = adapter.fit_sample(frame, metadata, 24, seed=13)

    assert sampled.shape == (24, 2)
    assert adapter.last_raw_sample is not None
    assert adapter.last_raw_sample.equals(sampled)
    assert timings.fit_seconds >= 0
    assert timings.sample_seconds >= 0


def test_f5_3_adapter_rejects_unknown_backends_and_parameters() -> None:
    with pytest.raises(ValueError, match="Unsupported F5.3 backend"):
        BenchmarkBackendAdapter("automatic")
    with pytest.raises(ValueError, match="training parameter override"):
        BenchmarkBackendAdapter("ctgan", overrides={"not_a_sdv_parameter": 1})


def test_unseen_fixture_relationships_and_source_immutability() -> None:
    frame = generate_unseen_urban_forestry_dataset(seed=1709, rows=600)
    original = frame.copy(deep=True)
    assert frame.equals(generate_unseen_urban_forestry_dataset(seed=1709, rows=600))
    assert frame.equals(original)
    assert frame["work_order_id"].is_unique
    assert frame.loc[frame["status"].eq("completed"), "completion_date"].notna().all()
    assert frame.loc[~frame["status"].eq("completed"), "completion_date"].isna().all()
    assert (frame.loc[frame["completion_date"].notna(), "completion_date"].reset_index(drop=True)
            >= frame.loc[frame["completion_date"].notna(), "start_date"].reset_index(drop=True)).all()
    assert frame.loc[frame["requires_permit"], "permit_reference"].notna().all()
    assert frame.loc[~frame["requires_permit"], "permit_reference"].isna().all()
    assert frame.loc[frame["district"].eq("heritage_reserve"), "district"].nunique() == 1
    assert frame["weather_index"].corr(frame["labor_hours"]) < 0.15
    assert frame["canopy_area_m2"].corr(frame["labor_hours"]) > 0.5


def test_unseen_fixture_business_rules_use_condition_operators() -> None:
    _, profile, _ = run_benchmark._unseen_fixture()
    rules = {rule.rule_id: rule for rule in profile.business_rules}

    not_completed = rules["forestry-not-completed-no-date"]
    assert not_completed.condition_operator == "!="
    assert not_completed.operator is None
    assert not_completed.expected_missing is True


def test_export_authorization_stays_false_in_f5_3_benchmark_config() -> None:
    from benchmarks.f5_3.run_benchmark import EXPORT_AUTHORIZED

    assert EXPORT_AUTHORIZED is False


def test_f5_3_runner_persists_engine_failures_without_scoring_empty_output(monkeypatch: pytest.MonkeyPatch) -> None:
    source, profile, manager = _general_fixture()
    failed_result = SimpleNamespace(
        completion_status="failed",
        summary=SimpleNamespace(
            failure_code="sdv_fit_failed",
            training_columns=["state", "completion_date"],
            excluded_columns=[],
            fit_seconds=0.1,
            sample_seconds=0.0,
        ),
        validation_results={},
    )
    monkeypatch.setattr(SyntheticDataEngine, "generate", lambda *args, **kwargs: failed_result)

    record = run_benchmark._run_candidate("generalization", "gaussian_copula", source, profile, manager, 90, 47)

    assert record["completion_status"] == "failed"
    assert record["failure_code"] == "sdv_fit_failed"
    assert "raw_backend_before_repairs" not in record
    assert record["export_authorized"] is False


def test_f5_3_failed_privacy_screen_includes_export_denial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        run_benchmark,
        "_run_candidate",
        lambda *args, **kwargs: {"completion_status": "failed", "failure_code": "synthetic_test_failure"},
    )
    result = run_benchmark._privacy_screen("employee", "gaussian_copula")

    assert result["status"] == "failed"
    assert result["export_authorized"] is False


def test_unseen_privacy_screen_handles_boolean_iqr_features(monkeypatch: pytest.MonkeyPatch) -> None:
    source = generate_unseen_urban_forestry_dataset(seed=1709, rows=600)
    synthetic = source.iloc[:120].copy(deep=True)
    monkeypatch.setattr(
        run_benchmark,
        "_run_candidate",
        lambda *args, **kwargs: {
            "completion_status": "complete",
            "_in_memory_output": synthetic,
        },
    )

    result = run_benchmark._privacy_screen("unseen_urban_forestry", "gaussian_copula")

    assert result["status"] == "complete"
    assert result["export_authorized"] is False


def test_rare_category_report_excludes_temporal_strings() -> None:
    source = pd.DataFrame({
        "event_date": pd.date_range("2024-01-01", periods=40).strftime("%Y-%m-%d"),
        "kind": ["a"] * 20 + ["b"] * 20,
    })
    synthetic = pd.DataFrame({
        "event_date": pd.date_range("2025-01-01", periods=40).strftime("%Y-%m-%d"),
        "kind": ["a"] * 20 + ["b"] * 20,
    })
    profile = _profile_with_semantics(source, {
        "event_date": ("temporal", "non_sensitive", "parametric"),
        "kind": ("dimension", "non_sensitive", "categorical_resample"),
    })

    report = run_benchmark._rare_category_report(source, synthetic, profile)

    assert report["categorical_columns_evaluated"] == 1
    assert report["source_rare_category_count_support_le_10"] == 0
    assert report["synthetic_rows_containing_at_least_one_source_rare_category"] == 0
    assert report["synthetic_rows_with_unseen_category"] == 0


@pytest.mark.parametrize("backend", ["gaussian_copula", "ctgan", "tvae"])
def test_backend_pipeline_preserves_source_constraints_and_conditional_date_mask(backend: str) -> None:
    source, profile, manager = _general_fixture()
    original = source.copy(deep=True)
    overrides = None
    if backend == "ctgan":
        overrides = {"epochs": 2, "batch_size": 100, "pac": 10}
    elif backend == "tvae":
        overrides = {"epochs": 2, "batch_size": 100}
    adapter = BenchmarkBackendAdapter(backend, overrides=overrides)

    result = SyntheticDataEngine(manager, adapter=adapter).generate(source, profile, 90, seed=47)

    assert source.equals(original)
    assert result.export_authorized is False
    if backend == "tvae":
        check = result.summary.hard_rule_checks["quality-open-missing-date"]
        assert check["source_evaluated"] > 0
        assert check["output_evaluated"] == 0
        assert check["output_violations"] == 0
        assert check["passed"] is False
        assert result.completion_status == "failed"
        decision = QualityAndPrivacyEvaluator().evaluate(
            source, result, profile, "synthesis",
            EvaluationPolicy(require_nearest_neighbor=False, security_prerequisites_satisfied=True),
        )
        assert decision.release_decision.state == "BLOCKED"
    else:
        assert result.completion_status == "complete"
        assert result.summary.constraint_violations
        assert sum(result.summary.constraint_violations.values()) == 0
        assert result.dataframe.loc[result.dataframe["state"].eq("open"), "completion_date"].isna().all()
        assert result.dataframe.loc[result.dataframe["state"].eq("closed"), "completion_date"].notna().all()
