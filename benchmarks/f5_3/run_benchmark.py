"""Offline F5.3 statistical backend comparison; persists aggregate metrics only."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.f5_2.run_benchmark import (  # noqa: E402
    SEEDS,
    MockNarrativeGateway,
    _association_scores,
    _conditional_missingness,
    _date_summaries,
    _general_fixture,
    _joint_patterns,
    _source_for_case,
)
from benchmarks.f5_3.backend_adapters import (  # noqa: E402
    BenchmarkBackendAdapter,
    training_configuration,
)
from datasynth.core.contracts import BusinessRuleCandidate  # noqa: E402
from datasynth.discovery import ProfileApprovalManager  # noqa: E402
from datasynth.discovery.business_rules import evaluate_business_rule  # noqa: E402
from datasynth.engines.sdv_adapter import SDV_VERSION_PIN  # noqa: E402
from datasynth.engines.synthesis import (  # noqa: E402
    SyntheticDataEngine,
    SyntheticGenerationSummary,
)
from tests.fixtures.unseen_urban_forestry_dataset import (  # noqa: E402
    generate_unseen_urban_forestry_dataset,
)
from tests.test_synthesis import (  # noqa: E402
    _approve,
    _approved_fixture,
    _profile_with_semantics,
)


CANDIDATES = ("gaussian_copula", "ctgan", "tvae")
EXPORT_AUTHORIZED = False
PRIVACY_SPLIT_SEED = 2026
CLOSE_DISTANCE_THRESHOLD = 0.01
RARE_CATEGORY_SUPPORT = 10


class TimedMockGateway(MockNarrativeGateway):
    def __init__(self) -> None:
        super().__init__()
        self.elapsed_seconds = 0.0

    def infer_structured(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return super().infer_structured(*args, **kwargs)
        finally:
            self.elapsed_seconds += time.perf_counter() - started


def _profile_generalization(frame: pd.DataFrame) -> tuple[Any, ProfileApprovalManager]:
    rules = [
        BusinessRuleCandidate(rule_id="quality-facility-map", rule_type="functional_dependency", referenced_columns=["segment", "facility"], source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
        BusinessRuleCandidate(rule_id="quality-derived-value", rule_type="arithmetic_dependency", referenced_columns=["total_value", "units", "unit_price"], operator="*", source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
        BusinessRuleCandidate(rule_id="quality-open-missing-date", rule_type="conditional_missingness", referenced_columns=["state", "completion_date"], condition_column="state", condition_operator="==", condition_value="open", expected_missing=True, source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
        BusinessRuleCandidate(rule_id="quality-closed-has-date", rule_type="conditional_missingness", referenced_columns=["state", "completion_date"], condition_column="state", condition_operator="==", condition_value="closed", expected_missing=False, source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
    ]
    rules = [evaluate_business_rule(frame, rule) for rule in rules]
    semantics = {
        "segment": ("dimension", "non_sensitive", "categorical_resample"),
        "facility": ("dimension", "non_sensitive", "categorical_resample"),
        "monthly_spend": ("measure", "non_sensitive", "parametric"),
        "units": ("measure", "non_sensitive", "parametric"),
        "unit_price": ("measure", "non_sensitive", "parametric"),
        "total_value": ("measure", "non_sensitive", "preserve_relationship"),
        "state": ("dimension", "non_sensitive", "categorical_resample"),
        "completion_date": ("temporal", "non_sensitive", "preserve_relationship"),
        "independent_score": ("measure", "non_sensitive", "parametric"),
    }
    profile = _profile_with_semantics(frame, semantics, business_rules=rules)
    manager = ProfileApprovalManager()
    eligible = [rule.rule_id for rule in profile.business_rules if rule.status == "observed_constraint_candidate"]
    return _approve(frame, profile, manager, eligible), manager


def _unseen_fixture(frame: pd.DataFrame | None = None) -> tuple[pd.DataFrame, Any, ProfileApprovalManager]:
    frame = frame if frame is not None else generate_unseen_urban_forestry_dataset(seed=1709, rows=600)
    rule_specs = [
        ("forestry-depot-by-district", "functional_dependency", ["district", "service_depot"], None, None, None, None, None),
        ("forestry-start-before-completion", "date_ordering", ["start_date", "completion_date"], None, None, None, None, "<="),
        ("forestry-completed-has-date", "conditional_missingness", ["status", "completion_date"], "status", "completed", False, "==", None),
        ("forestry-not-completed-no-date", "conditional_missingness", ["status", "completion_date"], "status", "completed", True, "!=", None),
        ("forestry-permit-has-reference", "conditional_missingness", ["requires_permit", "permit_reference"], "requires_permit", "True", False, "==", None),
        ("forestry-no-permit-no-reference", "conditional_missingness", ["requires_permit", "permit_reference"], "requires_permit", "False", True, "==", None),
    ]
    rules: list[BusinessRuleCandidate] = []
    for rule_id, rule_type, columns, condition_column, condition_value, expected_missing, condition_operator, operator in rule_specs:
        rules.append(evaluate_business_rule(frame, BusinessRuleCandidate(
            rule_id=rule_id,
            rule_type=rule_type,
            referenced_columns=columns,
            condition_column=condition_column,
            condition_operator=condition_operator,
            condition_value=condition_value,
            expected_missing=expected_missing,
            operator=operator,
            source="user",
            status="observed_constraint_candidate",
            applicable_rows=len(frame),
            satisfied_rows=len(frame),
            observed_support=1.0,
            validation_status="validated",
        )))
    semantics = {
        "work_order_id": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "district": ("dimension", "non_sensitive", "categorical_resample"),
        "service_depot": ("dimension", "non_sensitive", "categorical_resample"),
        "tree_species": ("dimension", "non_sensitive", "categorical_resample"),
        "canopy_area_m2": ("measure", "non_sensitive", "parametric"),
        "crew_size": ("measure", "non_sensitive", "parametric"),
        "labor_hours": ("measure", "non_sensitive", "preserve_relationship"),
        "pruning_intensity": ("measure", "non_sensitive", "parametric"),
        "status": ("dimension", "non_sensitive", "categorical_resample"),
        "start_date": ("temporal", "non_sensitive", "parametric"),
        "completion_date": ("temporal", "non_sensitive", "preserve_relationship"),
        "requires_permit": ("dimension", "non_sensitive", "categorical_resample"),
        "permit_reference": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "soil_ph": ("measure", "non_sensitive", "parametric"),
        "canopy_condition": ("measure", "non_sensitive", "parametric"),
        "weather_index": ("measure", "non_sensitive", "parametric"),
        "crew_note": ("free_text", "personal_data", "generate_text"),
    }
    profile = _profile_with_semantics(frame, semantics, business_rules=rules)
    manager = ProfileApprovalManager()
    eligible = [rule.rule_id for rule in profile.business_rules if rule.status == "observed_constraint_candidate"]
    return frame, _approve(frame, profile, manager, eligible), manager


def _dataset(case: str) -> tuple[pd.DataFrame, Any, ProfileApprovalManager]:
    if case == "unseen_urban_forestry":
        return _unseen_fixture()
    if case == "generalization":
        return _general_fixture()
    return _source_for_case(case)


def _profile_for_training_split(case: str, train: pd.DataFrame) -> tuple[Any, ProfileApprovalManager]:
    if case == "employee":
        return _approved_fixture("employee", train)
    if case == "orders":
        return _approved_fixture("order", train)
    if case == "generalization":
        return _profile_generalization(train)
    _, profile, manager = _unseen_fixture(train)
    return profile, manager


def _signed_priority_associations(source: pd.DataFrame, output: pd.DataFrame, profile: Any) -> dict[str, Any]:
    baseline = _association_scores(source, output, profile)
    for relationship in profile.relationships:
        if relationship.nature != "statistical_association" or len(relationship.columns) != 2:
            continue
        left, right = relationship.columns
        if left not in source or right not in source or relationship.kind != "spearman":
            continue
        source_corr = pd.to_numeric(source[left], errors="coerce").corr(
            pd.to_numeric(source[right], errors="coerce"), method="spearman"
        )
        output_corr = pd.to_numeric(output[left], errors="coerce").corr(
            pd.to_numeric(output[right], errors="coerce"), method="spearman"
        )
        item = baseline.get(f"{left}|{right}")
        if item is not None:
            item["source_signed_association"] = float(source_corr) if pd.notna(source_corr) else None
            item["synthetic_signed_association"] = float(output_corr) if pd.notna(output_corr) else None
    for value in baseline.values():
        strength = value.get("profile_strength")
        value["importance"] = "critical" if strength is not None and strength >= 0.5 else "observed_or_weak"
    return baseline


def _schema_report(source: pd.DataFrame, output: pd.DataFrame, requested_rows: int) -> dict[str, Any]:
    same_columns = list(source.columns) == list(output.columns)
    same_row_count = len(output) == requested_rows
    same_logical_types = True
    for name in source.columns:
        if name not in output:
            same_logical_types = False
            continue
        left, right = source[name], output[name]
        if pd.api.types.is_datetime64_any_dtype(left.dtype):
            same_logical_types &= pd.api.types.is_datetime64_any_dtype(right.dtype)
        elif pd.api.types.is_numeric_dtype(left.dtype):
            same_logical_types &= pd.api.types.is_numeric_dtype(right.dtype)
        elif pd.api.types.is_bool_dtype(left.dtype):
            same_logical_types &= pd.api.types.is_bool_dtype(right.dtype)
    return {
        "same_column_names_and_order": bool(same_columns),
        "requested_row_count": requested_rows,
        "actual_row_count": int(len(output)),
        "row_count_valid": bool(same_row_count),
        "logical_types_compatible": bool(same_logical_types),
        "physical_dtypes": {name: {"source": str(source[name].dtype), "synthetic": str(output[name].dtype)} for name in source.columns if name in output},
    }


def _rare_category_report(source: pd.DataFrame, output: pd.DataFrame, profile: Any) -> dict[str, Any]:
    categorical = [
        column.name for column in profile.columns
        if column.name in source
        and column.semantic is not None
        and column.semantic.role not in {"direct_identifier", "free_text", "key", "unknown", "temporal"}
        and column.inferred.get("data_type") != "datetime"
        and not pd.api.types.is_numeric_dtype(source[column.name].dtype)
        and not pd.api.types.is_datetime64_any_dtype(source[column.name].dtype)
    ]
    rare_values: dict[str, set[str]] = {}
    for name in categorical:
        counts = source[name].astype("string").value_counts(dropna=True)
        rare_values[name] = {str(value) for value, count in counts.items() if int(count) <= RARE_CATEGORY_SUPPORT}
    rare_rows = sum(
        any(str(row[name]) in rare_values[name] for name in categorical if pd.notna(row[name]))
        for _, row in output.iterrows()
    )
    source_rare = sum(len(values) for values in rare_values.values())
    source_values = {name: set(source[name].dropna().astype(str)) for name in categorical}
    novel_rows = sum(
        any(str(row[name]) not in source_values[name] for name in categorical if pd.notna(row[name]))
        for _, row in output.iterrows()
    )
    return {
        "categorical_columns_evaluated": len(categorical),
        "source_rare_category_count_support_le_10": source_rare,
        "synthetic_rows_containing_at_least_one_source_rare_category": int(rare_rows),
        "synthetic_rows_with_unseen_category": int(novel_rows),
        "category_labels_persisted": False,
    }


def _old_date_metric(source: pd.DataFrame, output: pd.DataFrame, engine: SyntheticDataEngine, plans: dict[str, Any]) -> dict[str, float | None]:
    """Reproduce the pre-fix evaluator and pair it with the corrected same KS metric."""
    from sdmetrics.reports import QualityReport
    from datasynth.engines.sdv_adapter import TABLE_NAME, build_sdv_metadata

    result: dict[str, float | None] = {}
    for name, plan in plans.items():
        if plan.kind != "datetime" or name not in source or name not in output:
            continue
        real = pd.to_datetime(source[name], errors="coerce", format="mixed", dayfirst=True)
        synthetic = pd.to_datetime(output[name], errors="coerce", format="mixed", dayfirst=True)
        metric_metadata = build_sdv_metadata(pd.DataFrame({name: real}), {name: "datetime"})
        report = QualityReport()
        try:
            report.generate(
                {TABLE_NAME: pd.DataFrame({name: real})},
                {TABLE_NAME: pd.DataFrame({name: synthetic})},
                metric_metadata.to_dict(),
                verbose=False,
            )
            score = report.get_details("Column Shapes").to_dict("records")
            result[name] = float(score[0]["Score"]) if score else None
        except Exception:
            result[name] = None
    return result


def _date_regression_test() -> dict[str, Any]:
    """Verify same-unit evaluation gives 1 and reproduces the seconds/ns false zero."""
    from sdmetrics.reports import QualityReport
    from datasynth.engines.sdv_adapter import TABLE_NAME, build_sdv_metadata

    dates = pd.Series(pd.date_range("2025-01-01", periods=30, freq="5D"))

    def evaluate(real: pd.Series, synthetic: pd.Series) -> float:
        metadata = build_sdv_metadata(pd.DataFrame({"event_date": real}), {"event_date": "datetime"})
        report = QualityReport()
        report.generate(
            {TABLE_NAME: pd.DataFrame({"event_date": real})},
            {TABLE_NAME: pd.DataFrame({"event_date": synthetic})},
            metadata.to_dict(),
            verbose=False,
        )
        return float(report.get_details("Column Shapes").iloc[0]["Score"])

    seconds = dates.astype("datetime64[s]")
    nanoseconds = dates.astype("datetime64[ns]")
    mixed = evaluate(seconds, nanoseconds)
    corrected = evaluate(seconds.astype("datetime64[ns]"), nanoseconds)
    return {
        "mixed_seconds_ns_score": mixed,
        "normalized_ns_score": corrected,
        "test_passed": bool(mixed == 0.0 and corrected == 1.0),
    }


def _raw_evaluation_date_metric(source: pd.DataFrame, output: pd.DataFrame, plans: dict[str, Any]) -> dict[str, float | None]:
    """Score raw logical datetime values after only the evaluator unit normalization."""
    from sdmetrics.reports import QualityReport
    from datasynth.engines.sdv_adapter import TABLE_NAME, build_sdv_metadata

    result: dict[str, float | None] = {}
    for name, plan in plans.items():
        if plan.kind != "datetime" or name not in source or name not in output:
            continue
        real = pd.to_datetime(source[name], errors="coerce", format="mixed", dayfirst=True).astype("datetime64[ns]")
        synthetic = pd.to_datetime(output[name], errors="coerce", format="mixed", dayfirst=True).astype("datetime64[ns]")
        real_frame, synthetic_frame = pd.DataFrame({name: real}), pd.DataFrame({name: synthetic})
        metadata = build_sdv_metadata(real_frame, {name: "datetime"})
        report = QualityReport()
        try:
            report.generate(
                {TABLE_NAME: real_frame}, {TABLE_NAME: synthetic_frame}, metadata.to_dict(), verbose=False
            )
            rows = report.get_details("Column Shapes").to_dict("records")
            result[name] = float(rows[0]["Score"]) if rows else None
        except Exception:
            result[name] = None
    return result


def _run_candidate(
    case: str,
    backend: str,
    source: pd.DataFrame,
    profile: Any,
    manager: ProfileApprovalManager,
    requested_rows: int,
    seed: int,
    *,
    privacy_run: bool = False,
    return_output: bool = False,
) -> dict[str, Any]:
    adapter = BenchmarkBackendAdapter(backend)
    gateway = TimedMockGateway()
    engine = SyntheticDataEngine(manager, gateway_client=gateway, adapter=adapter)
    planner_summary = SyntheticGenerationSummary(requested_rows=requested_rows)
    plans, approved_rules = engine._plan_columns(source, profile, planner_summary)
    original = source.copy(deep=True)

    wall_started = time.perf_counter()
    result = engine.generate(source, profile, requested_rows, seed=seed)
    wall_seconds = time.perf_counter() - wall_started
    if result.completion_status == "failed":
        return {
            "case": case,
            "backend": backend,
            "privacy_run": privacy_run,
            "source_rows": int(len(source)),
            "requested_rows": requested_rows,
            "seed": seed,
            "completion_status": "failed",
            "failure_code": result.summary.failure_code,
            "failure_detail_persisted": False,
            "training_columns": result.summary.training_columns,
            "excluded_columns": result.summary.excluded_columns,
            "validation_results": result.validation_results,
            "source_unchanged": source.equals(original),
            "runtime": {
                "fit_seconds": float(result.summary.fit_seconds),
                "sampling_seconds": float(result.summary.sample_seconds),
                "end_to_end_wall_seconds": wall_seconds,
                "process_peak_rss_bytes_cumulative": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "memory_limitations": "Per-candidate child-process lifetime high-water RSS includes Python imports, native libraries, and model allocations.",
            },
            "training_configuration": training_configuration()[backend],
            "export_authorized": False,
        }

    raw_output: pd.DataFrame | None = None
    if adapter.last_raw_sample is not None:
        raw_output = engine._restore_schema(source, plans, adapter.last_raw_sample, requested_rows)
        engine._normalize_output_dtypes(source, raw_output, plans)
    raw_similarity: dict[str, Any] = {}
    raw_violations: dict[str, int] = {}
    if raw_output is not None:
        raw_similarity = engine._measure_similarity(source, raw_output, plans, result.summary)
        raw_violations = engine._validate_final_constraints(
            source, raw_output, profile, approved_rules, SyntheticGenerationSummary(requested_rows=requested_rows)
        )

    final = result.dataframe
    original_date_scores = _old_date_metric(source, final, engine, plans)
    raw_date_scores = _old_date_metric(source, raw_output, engine, plans) if raw_output is not None else {}
    corrected_final_date_scores = _raw_evaluation_date_metric(source, final, plans)
    corrected_raw_date_scores = _raw_evaluation_date_metric(source, raw_output, plans) if raw_output is not None else {}
    raw_record = {
        "column_shapes": raw_similarity.get("column_shapes", {}),
        "column_pair_trends": raw_similarity.get("column_pair_trends", {}),
        "priority_profile_associations": _signed_priority_associations(source, raw_output, profile) if raw_output is not None else {},
        "conditional_missingness": _conditional_missingness(source, raw_output) if raw_output is not None else {},
        "joint_missingness_patterns": _joint_patterns(source, raw_output) if raw_output is not None else {},
        "non_null_date_distributions": _date_summaries(source, raw_output) if raw_output is not None else {},
        "approved_constraint_violations": raw_violations,
        "schema": _schema_report(source, raw_output, requested_rows) if raw_output is not None else None,
    }
    final_record = {
        "column_shapes": result.statistical_similarity.get("column_shapes", {}),
        "column_pair_trends": result.statistical_similarity.get("column_pair_trends", {}),
        "priority_profile_associations": _signed_priority_associations(source, final, profile),
        "conditional_missingness": _conditional_missingness(source, final),
        "joint_missingness_patterns": _joint_patterns(source, final),
        "non_null_date_distributions": _date_summaries(source, final),
        "approved_constraint_violations": result.summary.constraint_violations,
        "schema": _schema_report(source, final, requested_rows),
        "rare_category_behavior": _rare_category_report(source, final, profile),
    }
    for phase_record in (raw_record, final_record):
        shape_scores = phase_record["column_shapes"]
        pair_scores = phase_record["column_pair_trends"]
        evaluation_columns = [
            name for name, plan in plans.items()
            if plan.kind in {"numeric", "discrete_numeric", "categorical", "datetime", "boolean", "derived"}
            and name in source and source[name].nunique(dropna=True) > 1
        ]
        expected_pairs = {
            f"{left}|{right}" for index, left in enumerate(evaluation_columns)
            for right in evaluation_columns[index + 1:]
        }
        phase_record["unscorable_column_metrics"] = [
            {"column": name, "reason": "metric absent or score unavailable", "target": 0.90}
            for name in evaluation_columns
            if name not in shape_scores or shape_scores[name].get("score") is None
        ]
        phase_record["unscorable_pair_metrics"] = [
            {"pair": name, "reason": "metric absent or score unavailable", "target": 0.85}
            for name in sorted(expected_pairs)
            if name not in pair_scores or pair_scores[name].get("score") is None
        ]
        phase_record["low_support_pair_metrics"] = [
            {
                "pair": name,
                "source_comparable_rows": metric.get("source_sample_size"),
                "synthetic_comparable_rows": metric.get("synthetic_sample_size"),
                "minimum_support": 20,
            }
            for name, metric in pair_scores.items()
            if min(metric.get("source_sample_size", 0), metric.get("synthetic_sample_size", 0)) < 20
        ]
    fit_seconds = float(result.summary.fit_seconds)
    sample_seconds = float(result.summary.sample_seconds)
    narrative_seconds = float(gateway.elapsed_seconds)
    generation_total = float(result.summary.total_seconds)
    postprocessing_seconds = max(0.0, generation_total - fit_seconds - sample_seconds - narrative_seconds)
    record = {
        "case": case,
        "backend": backend,
        "privacy_run": privacy_run,
        "source_rows": int(len(source)),
        "requested_rows": requested_rows,
        "seed": seed,
        "completion_status": result.completion_status,
        "failure_code": result.summary.failure_code,
        "failure_detail_persisted": False,
        "training_columns": result.summary.training_columns,
        "excluded_columns": result.summary.excluded_columns,
        "metadata_compatibility": {
            "shared_approved_metadata_builder": True,
            "metadata_error_reported": result.summary.preparation_warnings,
            "sdv_version": result.summary.sdv_version,
        },
        "raw_backend_before_repairs": raw_record,
        "final_postprocessed": final_record,
        "date_metric_original_pre_fix": original_date_scores,
        "raw_date_metric_original_pre_fix": raw_date_scores,
        "date_metric_corrected_ns_normalization": corrected_final_date_scores,
        "raw_date_metric_corrected_ns_normalization": corrected_raw_date_scores,
        "validation_results": result.validation_results,
        "export_authorized": result.export_authorized,
        "runtime": {
            "fit_seconds": fit_seconds,
            "sampling_seconds": sample_seconds,
            "preprocessing_postprocessing_evaluation_seconds": postprocessing_seconds,
            "mocked_narrative_seconds": narrative_seconds,
            "structured_generation_seconds": fit_seconds + sample_seconds + postprocessing_seconds,
            "end_to_end_wall_seconds": wall_seconds,
            "process_peak_rss_bytes_cumulative": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "memory_limitations": "Process RSS is a cumulative high-water mark, not isolated per run; per-run peak memory is not measurable without adding intrusive instrumentation.",
        },
        "training_configuration": training_configuration()[backend],
    }
    record["source_unchanged"] = source.equals(original)
    if return_output:
        record["_in_memory_output"] = final
    return record


def _summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    keys = sorted({f"{run['backend']}|{run['case']}|{run['requested_rows']}" for run in runs})
    for key in keys:
        backend, case, rows = key.split("|", 2)
        subset = [run for run in runs if run["backend"] == backend and run["case"] == case and str(run["requested_rows"]) == rows]
        summary: dict[str, Any] = {"run_count": len(subset), "seeds": [run["seed"] for run in subset]}
        successful = [run for run in subset if "raw_backend_before_repairs" in run and "final_postprocessed" in run]
        summary["failed_runs"] = [
            {"seed": run["seed"], "failure_code": run.get("failure_code"), "completion_status": run.get("completion_status")}
            for run in subset if run not in successful
        ]
        for phase in ("raw_backend_before_repairs", "final_postprocessed"):
            columns = [
                metric["score"] for run in successful
                for metric in run[phase]["column_shapes"].values()
                if metric.get("score") is not None
            ]
            pairs = [
                metric["score"] for run in successful
                for metric in run[phase]["column_pair_trends"].values()
                if metric.get("score") is not None
            ]
            column_meets = [metric["meets_target"] for run in successful for metric in run[phase]["column_shapes"].values()]
            pair_meets = [metric["meets_target"] for run in successful for metric in run[phase]["column_pair_trends"].values()]
            critical_conditional = [
                metric["association_similarity"]
                for run in successful for metric in run[phase]["conditional_missingness"].values()
                if metric.get("source_strength") is not None
                and metric["source_strength"] >= 0.5
                and metric.get("association_similarity") is not None
            ]
            unscorable_critical_conditional = [
                {"seed": run["seed"], "dependency": name}
                for run in successful for name, metric in run[phase]["conditional_missingness"].items()
                if metric.get("source_strength") is not None
                and metric["source_strength"] >= 0.5
                and metric.get("association_similarity") is None
            ]
            supported_probability_errors = [
                abs(metric["source_probabilities"][group] - metric["synthetic_probabilities"][group])
                for run in successful for metric in run[phase]["conditional_missingness"].values()
                if metric.get("source_strength") is not None and metric["source_strength"] >= 0.5
                for group in metric.get("supported_groups", [])
                if metric.get("source_group_support", {}).get(group, 0) >= 20
                and metric.get("synthetic_group_support", {}).get(group, 0) >= 20
                and metric.get("synthetic_probabilities", {}).get(group) is not None
            ]
            strong_joint = [
                metric["similarity"]
                for run in successful for metric in run[phase]["joint_missingness_patterns"].values()
                if metric.get("source_missingness_association") is not None
                and metric["source_missingness_association"] >= 0.5
            ]
            unscorable_strong_joint = [
                {"seed": run["seed"], "pair": name}
                for run in successful for name, metric in run[phase]["joint_missingness_patterns"].items()
                if metric.get("source_missingness_association") is not None
                and metric["source_missingness_association"] >= 0.5
                and metric.get("similarity") is None
            ]
            date_columns = [
                metric["score"] for run in successful for name, metric in run[phase]["column_shapes"].items()
                if ("date" in name.casefold() or "time" in name.casefold())
                and metric.get("score") is not None
            ]
            schemas = [run[phase].get("schema") for run in successful if run[phase].get("schema")]
            summary[phase] = {
                "column_shape_mean_min_max": [float(np.mean(columns)), float(np.min(columns)), float(np.max(columns))] if columns else None,
                "column_metrics_meet_miss": [sum(column_meets), len(column_meets) - sum(column_meets)],
                "column_metric_meet_percentage": float(np.mean(column_meets)) if column_meets else None,
                "pair_trend_mean_min_max": [float(np.mean(pairs)), float(np.min(pairs)), float(np.max(pairs))] if pairs else None,
                "pair_metrics_meet_miss": [sum(pair_meets), len(pair_meets) - sum(pair_meets)],
                "pair_metric_meet_percentage": float(np.mean(pair_meets)) if pair_meets else None,
                "critical_conditional_association_similarity_mean_min_max": [float(np.mean(critical_conditional)), float(np.min(critical_conditional)), float(np.max(critical_conditional))] if critical_conditional else None,
                "critical_conditional_association_meet_miss": [sum(value >= 0.90 for value in critical_conditional), sum(value < 0.90 for value in critical_conditional)],
                "unscorable_critical_conditional_associations": unscorable_critical_conditional,
                "supported_conditional_probability_error_mean_min_max": [float(np.mean(supported_probability_errors)), float(np.min(supported_probability_errors)), float(np.max(supported_probability_errors))] if supported_probability_errors else None,
                "supported_conditional_probability_groups_meet_miss": [sum(value <= 0.05 for value in supported_probability_errors), sum(value > 0.05 for value in supported_probability_errors)],
                "strong_joint_missingness_similarity_mean_min_max": [float(np.mean(strong_joint)), float(np.min(strong_joint)), float(np.max(strong_joint))] if strong_joint else None,
                "strong_joint_missingness_meet_miss": [sum(value >= 0.95 for value in strong_joint), sum(value < 0.95 for value in strong_joint)],
                "unscorable_strong_joint_patterns": unscorable_strong_joint,
                "date_shape_mean_min_max": [float(np.mean(date_columns)), float(np.min(date_columns)), float(np.max(date_columns))] if date_columns else None,
                "date_metrics_meet_miss": [sum(value >= 0.90 for value in date_columns), sum(value < 0.90 for value in date_columns)],
                "schema_and_row_count_valid_runs": sum(bool(item.get("same_column_names_and_order") and item.get("row_count_valid") and item.get("logical_types_compatible")) for item in schemas),
                "schema_and_row_count_run_count": len(schemas),
            }
        summary["critical_profile_relationships"] = [
            {"seed": run["seed"], "name": name, **values}
            for run in successful
            for name, values in run["final_postprocessed"]["priority_profile_associations"].items()
            if values.get("importance") == "critical"
        ]
        summary["run_statuses"] = dict(Counter(run["completion_status"] for run in subset))
        summary["approved_constraint_violations_total"] = sum(
            int(value) for run in subset
            if "final_postprocessed" in run
            for value in run["final_postprocessed"]["approved_constraint_violations"].values()
        )
        summary["runtime_seconds_sum"] = {
            name: float(sum(run.get("runtime", {}).get(name, 0.0) for run in subset))
            for name in ("fit_seconds", "sampling_seconds", "preprocessing_postprocessing_evaluation_seconds", "mocked_narrative_seconds", "structured_generation_seconds")
        }
        result[key] = summary
    return result


def _privacy_features(frame: pd.DataFrame, profile: Any) -> list[str]:
    return [
        column.name for column in profile.columns
        if column.name in frame and column.semantic is not None
        and column.semantic.sensitivity != "direct_identifier"
        and column.semantic.role != "free_text"
        and column.semantic.role not in {"unknown", "key"}
        and frame[column.name].notna().any()
        and frame[column.name].nunique(dropna=True) > 1
    ]


def _privacy_screen(case: str, backend: str, seed: int = PRIVACY_SPLIT_SEED) -> dict[str, Any]:
    source, _, _ = _dataset(case)
    permutation = np.random.default_rng(seed).permutation(len(source))
    split = max(2, int(len(source) * 0.8))
    train = source.iloc[permutation[:split]].reset_index(drop=True)
    holdout = source.iloc[permutation[split:]].reset_index(drop=True)
    profile, manager = _profile_for_training_split(case, train)
    requested = min(max(40, len(source) // 5), 250)
    generated = _run_candidate(
        case, backend, train, profile, manager, requested, seed,
        privacy_run=True, return_output=True,
    )
    if generated["completion_status"] == "failed":
        return {
            "status": "failed",
            "failure_code": generated["failure_code"],
            "training_rows": len(train),
            "holdout_rows": len(holdout),
            "backend": backend,
            "export_authorized": False,
        }
    # The frame stays in memory for the screen and is never serialized.
    synthetic = generated.pop("_in_memory_output")
    features = _privacy_features(train, profile)
    numeric: dict[str, tuple[float, float]] = {}
    date_features = {
        column.name for column in profile.columns
        if column.name in features and (
            column.inferred.get("data_type") == "datetime"
            or (column.semantic is not None and column.semantic.role == "temporal")
        )
    }
    for name in features:
        if pd.api.types.is_numeric_dtype(train[name].dtype) or pd.api.types.is_datetime64_any_dtype(train[name].dtype) or name in date_features:
            if name in date_features or pd.api.types.is_datetime64_any_dtype(train[name].dtype):
                values = pd.to_datetime(train[name], errors="coerce", format="mixed", dayfirst=True).astype("datetime64[ns]").astype("int64") / 86_400_000_000_000
            else:
                # Normalize booleans to numeric 0/1 before IQR quantiles; NumPy
                # cannot interpolate boolean quantiles in current versions.
                values = pd.to_numeric(train[name], errors="coerce").astype("float64")
            values = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
            if len(values):
                q1, q3 = values.quantile([0.25, 0.75])
                spread = float(q3 - q1)
                if not np.isfinite(spread) or spread == 0:
                    spread = float(values.max() - values.min()) or 1.0
                numeric[name] = (float(values.median()), spread)

    def encode(row: pd.Series) -> dict[str, Any]:
        encoded: dict[str, Any] = {}
        for name in features:
            value = row[name]
            if pd.isna(value):
                encoded[name] = None
            elif name in numeric:
                if name in date_features or pd.api.types.is_datetime64_any_dtype(train[name].dtype):
                    value = pd.Timestamp(value).value / 86_400_000_000_000
                else:
                    value = float(value)
                encoded[name] = (float(value) - numeric[name][0]) / numeric[name][1]
            else:
                encoded[name] = str(value)
        return encoded

    train_encoded = [encode(row) for _, row in train.iterrows()]

    def nearest(rows: pd.DataFrame) -> list[float]:
        output: list[float] = []
        for _, row in rows.iterrows():
            candidate = encode(row)
            distances = []
            for reference in train_encoded:
                differences = []
                for name in features:
                    left, right = candidate[name], reference[name]
                    if left is None or right is None:
                        continue
                    differences.append(min(1.0, abs(left - right)) if name in numeric else float(left != right))
                if differences:
                    distances.append(float(np.mean(differences)))
            if distances:
                output.append(min(distances))
        return output

    synthetic_distances = nearest(synthetic)
    holdout_distances = nearest(holdout)
    categorical = [name for name in features if name not in numeric]
    train_signatures = Counter(tuple(encode(row)[name] for name in categorical) for _, row in train.iterrows())
    singleton = {signature for signature, count in train_signatures.items() if count == 1}
    singleton_matches = sum(tuple(encode(row)[name] for name in categorical) in singleton for _, row in synthetic.iterrows())

    def exact_rows(rows: pd.DataFrame) -> int:
        def signature(row: pd.Series) -> tuple[Any, ...]:
            return tuple("<NA>" if pd.isna(row[name]) else str(row[name]) for name in features)
        known = {signature(row) for _, row in train.iterrows()}
        return sum(signature(row) in known for _, row in rows.iterrows())

    direct_ids = [
        column.name for column in profile.columns
        if column.name in train and column.semantic is not None
        and column.semantic.sensitivity == "direct_identifier"
    ]
    direct_id_matches = sum(
        int(synthetic[name].dropna().astype(str).isin(set(train[name].dropna().astype(str))).sum())
        for name in direct_ids
    )
    synth_fraction = float(np.mean(np.asarray(synthetic_distances) <= CLOSE_DISTANCE_THRESHOLD)) if synthetic_distances else 0.0
    holdout_fraction = float(np.mean(np.asarray(holdout_distances) <= CLOSE_DISTANCE_THRESHOLD)) if holdout_distances else 0.0
    close_flag = bool(synthetic_distances and min(synthetic_distances) <= CLOSE_DISTANCE_THRESHOLD and synth_fraction > holdout_fraction)
    rare_flag = singleton_matches > 0

    def distribution(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"minimum": None, "p05": None, "median": None, "p95": None, "mean": None, "fraction_le_0_01": None}
        array = np.asarray(values, dtype=float)
        return {
            "minimum": float(array.min()),
            "p05": float(np.quantile(array, 0.05)),
            "median": float(np.quantile(array, 0.5)),
            "p95": float(np.quantile(array, 0.95)),
            "mean": float(array.mean()),
            "fraction_le_0_01": float(np.mean(array <= CLOSE_DISTANCE_THRESHOLD)),
        }

    exact_synthetic = exact_rows(synthetic)
    exact_holdout = exact_rows(holdout)
    return {
        "status": "complete",
        "backend": backend,
        "split_seed": seed,
        "training_rows": len(train),
        "holdout_rows": len(holdout),
        "synthetic_rows": len(synthetic),
        "feature_count": len(features),
        "feature_names_persisted": False,
        "distance_method": "F5.2 normalized mixed Manhattan; numeric/date scaled by training IQR (range then 1 fallback), categorical mismatch=1, missing pairs omitted; threshold 0.01.",
        "synthetic_to_training_nearest_distance": distribution(synthetic_distances),
        "holdout_to_training_nearest_distance": distribution(holdout_distances),
        "unusually_close_synthetic_neighbor_flag": close_flag,
        "rare_categorical_combination_replication": {"singleton_matches": int(singleton_matches), "flag": rare_flag},
        "exact_source_business_row_matches": {"synthetic_to_training": int(exact_synthetic), "holdout_to_training": int(exact_holdout)},
        "direct_identifier_value_matches": int(direct_id_matches),
        "privacy_risk_flag": "RISKS FOUND IN TESTED SCOPE" if close_flag or rare_flag or exact_synthetic or direct_id_matches else "NO RISKS DETECTED IN TESTED SCOPE",
        "limitations": ["These are risk screens, not privacy guarantees or differential privacy."],
        "export_authorized": False,
    }


def run_pilot() -> dict[str, Any]:
    source, profile, manager = _dataset("generalization")
    runs = [_run_candidate("generalization_pilot", backend, source, profile, manager, 180, 42) for backend in CANDIDATES]
    return {
        "phase": "F5.3 compatibility/runtime pilot",
        "elapsed_seconds": float(sum(run["runtime"]["end_to_end_wall_seconds"] for run in runs)),
        "predetermined_seed": 42,
        "fixture": "existing generalization source, 600 rows; 180 generated rows",
        "candidate_configurations": training_configuration(),
        "date_metric_unit_regression": _date_regression_test(),
        "runs": runs,
        "pilot_status": {run["backend"]: run["completion_status"] for run in runs},
        "export_authorized": False,
    }


def run_full() -> dict[str, Any]:
    started = time.perf_counter()
    runs: list[dict[str, Any]] = []
    sizes = {"employee": (1000, 2000), "orders": (160, 320), "generalization": (900,), "unseen_urban_forestry": (900,)}
    for case, requested_sizes in sizes.items():
        for requested_rows in requested_sizes:
            for seed in SEEDS:
                for backend in CANDIDATES:
                    artifact = ROOT / "benchmarks/f5_3/full/run_records" / f"{backend}__{case}__{requested_rows}__{seed}.json"
                    if artifact.exists():
                        record = json.loads(artifact.read_text(encoding="utf-8"))
                        runtime = record.get("runtime", {})
                        if "process_peak_rss_bytes_cumulative" in runtime:
                            runtime["process_peak_rss_bytes"] = runtime.pop("process_peak_rss_bytes_cumulative")
                            runtime["memory_limitations"] = (
                                "Per-candidate child-process lifetime high-water RSS, including Python imports, native libraries, and model allocations; not model-only incremental memory."
                            )
                        runs.append(record)
                    else:
                        runs.append({
                            "case": case,
                            "backend": backend,
                            "requested_rows": requested_rows,
                            "seed": seed,
                            "completion_status": "failed",
                            "failure_code": "candidate_artifact_missing_or_process_failed",
                            "failure_detail_persisted": False,
                            "export_authorized": False,
                        })
    privacy: dict[str, dict[str, Any]] = {}
    for case in sizes:
        privacy[case] = {}
        for backend in CANDIDATES:
            artifact = ROOT / "benchmarks/f5_3/full/run_records" / f"privacy__{backend}__{case}.json"
            if artifact.exists():
                privacy[case][backend] = json.loads(artifact.read_text(encoding="utf-8"))
            else:
                privacy[case][backend] = {
                    "status": "failed", "failure_code": "privacy_artifact_missing_or_process_failed", "backend": backend
                }
    old_baseline = json.loads((ROOT / "benchmarks/f5_2/after/results.json").read_text(encoding="utf-8"))
    corrected_baseline_dates = json.loads(
        (ROOT / "benchmarks/f5_3/baseline/f5_2_corrected_date_results.json").read_text(encoding="utf-8")
    )
    corrected_baseline_privacy = json.loads(
        (ROOT / "benchmarks/f5_3/baseline/f5_2_corrected_privacy_results.json").read_text(encoding="utf-8")
    )
    f52_privacy_comparison: dict[str, Any] = {}
    for case in sizes:
        prior_original = old_baseline["privacy_holdout"].get(case)
        prior = corrected_baseline_privacy["privacy_holdout"].get(case)
        if prior is None or prior_original is None:
            continue
        for backend in CANDIDATES:
            candidate = privacy[case][backend]
            if candidate.get("status") != "complete":
                continue
            old_synthetic = prior.get("synthetic_to_training_nearest_distance", {})
            old_holdout = prior.get("holdout_to_training_nearest_distance", {})
            new_synthetic = candidate.get("synthetic_to_training_nearest_distance", {})
            new_holdout = candidate.get("holdout_to_training_nearest_distance", {})
            f52_privacy_comparison[f"{case}|{backend}"] = {
                "baseline_f52_original_unit_risk": prior_original.get("privacy_risk_flag"),
                "baseline_f52_corrected_unit_risk": prior.get("privacy_risk_flag"),
                "candidate_risk": candidate.get("privacy_risk_flag"),
                "baseline_rare_singleton_matches": prior.get("synthetic_to_training_rows_matching_singleton_categorical_combination"),
                "candidate_rare_singleton_matches": candidate.get("rare_categorical_combination_replication", {}).get("singleton_matches"),
                "baseline_synthetic_distance_mean_p05_min": {key: old_synthetic.get(key) for key in ("mean", "p05", "minimum")},
                "candidate_synthetic_distance_mean_p05_min": {key: new_synthetic.get(key) for key in ("mean", "p05", "minimum")},
                "baseline_holdout_distance_mean_p05_min": {key: old_holdout.get(key) for key in ("mean", "p05", "minimum")},
                "candidate_holdout_distance_mean_p05_min": {key: new_holdout.get(key) for key in ("mean", "p05", "minimum")},
            }
    return {
        "schema_version": 1,
        "suite": "F5.3 controlled statistical backend comparison",
        "sdv_version": SDV_VERSION_PIN,
        "sdmetrics_version": "0.33.1",
        "seed_set": list(SEEDS),
        "candidates": list(CANDIDATES),
        "candidate_configurations": training_configuration(),
        "model_specific_preprocessing": "Common engine-level preparation is identical: same F5.2 source filtering, approved SDV metadata, missingness indicators/model, conditional numeric sampler, schema restoration, constraint repairs, identity generation, and mocked narrative pathway. SDV synthesizers retain their own internal transformers and architectures; no extra candidate-specific preprocessing is added.",
        "date_metric_correction": {
            "confirmed_defect": "Source datetimes arrived as datetime64[s] while generated datetimes arrived as datetime64[ns]; SDMetrics KSComplement returned 0 for mixed units. Casting both to datetime64[ns] yields the same KSComplement metric without changing definition or excluding dates.",
            "original_f5_2_baseline_generalization_score": 0.0,
            "f5_2_artifact_path": "benchmarks/f5_2/after/results.json",
            "f5_2_corrected_seed_results": corrected_baseline_dates["records"],
            "f5_2_corrected_artifact_path": "benchmarks/f5_3/baseline/f5_2_corrected_date_results.json",
            "corrected_scores_are_recomputed_for_each_run": True,
        },
        "runs": runs,
        "summary": _summary(runs),
        "privacy_holdout": privacy,
        "f5_2_privacy_baseline_original_units": old_baseline["privacy_holdout"],
        "f5_2_privacy_baseline_corrected_units": corrected_baseline_privacy["privacy_holdout"],
        "f5_2_privacy_comparison": f52_privacy_comparison,
        "unseen_fixture": {
            "generator": "tests/fixtures/unseen_urban_forestry_dataset.py",
            "ground_truth": "tests/fixtures/unseen_urban_forestry_ground_truth.json",
            "source_rows": 600,
            "seed": 1709,
            "tuning_use": False,
        },
        "runtime_scope": "Fit/sample are timed directly by the adapter. Remaining structured pipeline time (preprocessing, post-processing, validation, and in-engine evaluation/privacy) is separated from mocked narrative calls. Process RSS is a cumulative high-water mark; no per-run peak memory is claimed.",
        "artifact_contains_row_data": False,
        "trained_model_artifacts_persisted": False,
        "export_authorized": EXPORT_AUTHORIZED,
        "elapsed_seconds": float(time.perf_counter() - started),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pilot", "full", "one", "privacy"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--case", choices=["employee", "orders", "generalization", "unseen_urban_forestry"])
    parser.add_argument("--backend", choices=CANDIDATES)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.phase == "pilot":
        result = run_pilot()
    elif args.phase == "full":
        result = run_full()
    elif args.phase == "one":
        if args.case is None or args.backend is None or args.rows is None or args.seed is None:
            parser.error("--phase one requires --case, --backend, --rows, and --seed")
        source, profile, manager = _dataset(args.case)
        result = _run_candidate(args.case, args.backend, source, profile, manager, args.rows, args.seed)
        result.setdefault("export_authorized", False)
    else:
        if args.case is None or args.backend is None:
            parser.error("--phase privacy requires --case and --backend")
        result = _privacy_screen(args.case, args.backend)
        result.setdefault("export_authorized", False)

    def json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating, float)):
            number = float(value)
            return number if np.isfinite(number) else None
        if isinstance(value, (np.bool_,)):
            return bool(value)
        return value

    result = json_safe(result)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "phase": args.phase,
        "output": str(output),
        "runs": len(result.get("runs", [])),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "pilot_status": result.get("pilot_status"),
        "export_authorized": result["export_authorized"],
    }, indent=2))


if __name__ == "__main__":
    main()
