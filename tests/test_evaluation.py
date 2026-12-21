"""F6 evaluator policy tests using controlled fictional data only."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from datasynth.core.contracts import (
    BusinessRuleCandidate,
    ColumnSemantics,
    ProfileApproval,
)
from datasynth.discovery import profile_dataframe
from datasynth.discovery.semantic import dataset_fingerprint, profile_version
from datasynth.evaluation import EvaluationPolicy, QualityAndPrivacyEvaluator


def _profile(source: pd.DataFrame, *, narrative: bool = False, sensitive_id: bool = False, hard_rule: bool = False):
    profile = profile_dataframe(source)
    semantics = {
        "customer_id": ("direct_identifier", "direct_identifier" if sensitive_id else "non_sensitive"),
        "segment": ("dimension", "non_sensitive"),
        "amount": ("measure", "non_sensitive"),
    }
    if "cap" in source:
        semantics["cap"] = ("measure", "non_sensitive")
    if "optional" in source:
        semantics["optional"] = ("measure", "non_sensitive")
    if narrative:
        semantics["note"] = ("free_text", "personal_data")
    for column in profile.columns:
        role, sensitivity = semantics[column.name]
        column.semantic = ColumnSemantics(
            meaning=column.name,
            role=role,
            sensitivity=sensitivity,
            recommended_anonymization_strategy="pseudonymize" if role == "direct_identifier" else "retain",
            recommended_synthesis_strategy="generate_text" if role == "free_text" else "parametric",
            validation_status="validated",
        )
    if hard_rule:
        profile.business_rules = [BusinessRuleCandidate(
            rule_id="amount-under-cap", rule_type="numeric_comparison",
            referenced_columns=["amount", "cap"], operator="<=", source="user",
            status="user_approved_hard_constraint", validation_status="validated",
        )]
    profile.profile_version = profile_version(profile)
    profile.approval = ProfileApproval(
        dataset_fingerprint=dataset_fingerprint(source),
        profile_version=profile.profile_version,
        approved_at="2026-12-16T00:00:00Z",
        approved_constraint_ids=["amount-under-cap"] if hard_rule else [],
    )
    return profile


def _fixture(*, sensitive_id: bool = False, narrative: bool = False, hard_rule: bool = False, rows: int = 40):
    frame = pd.DataFrame({
        "customer_id": ([f"person{i}@example.test" for i in range(rows)] if sensitive_id else [f"fictional-{i:04d}" for i in range(rows)]),
        "segment": ["north", "south"] * (rows // 2) + (["north"] if rows % 2 else []),
        "amount": [float(i + 1) for i in range(rows)],
    })
    if hard_rule:
        frame["cap"] = [float(i + 2) for i in range(rows)]
    if narrative:
        frame["note"] = [f"Fictional account update {i}" for i in range(rows)]
    return frame, _profile(frame, narrative=narrative, sensitive_id=sensitive_id, hard_rule=hard_rule)


def _result(source: pd.DataFrame, output: pd.DataFrame, *, status: str = "complete", text_complete: bool = True,
            shapes: bool = True, leaks: int = 0, safe_identifiers: int = 0, rules: dict | None = None):
    shape_scores = {name: {"metric": "fixture", "score": 0.97, "target": 0.90, "meets_target": True}
                    for name in output.columns if name not in {"customer_id", "note", "cap"}}
    pairs = {}
    columns = list(shape_scores)
    if len(columns) >= 2:
        left, right = columns[:2]
        pairs[f"{left}|{right}"] = {
            "columns": [left, right], "metric": "fixture", "score": 0.96,
            "source_sample_size": len(source), "synthetic_sample_size": len(output),
            "source_signed_correlation": 0.1, "synthetic_signed_correlation": 0.09,
        }
    return SimpleNamespace(
        dataframe=output,
        completion_status=status,
        validation_results={
            "schema_names_order_preserved": list(source.columns) == list(output.columns),
            "logical_dtypes_preserved": True,
            "requested_row_count_met": len(source) == len(output),
            "approved_constraints_preserved": not bool(rules),
            "known_sensitive_values_absent": leaks == 0,
            "no_unprocessed_text_cells": text_complete,
            "narrative_generation_complete": text_complete,
            "text_consistency_verified": text_complete,
            "non_sensitive_values_preserved": True,
            "missingness_preserved": True,
            "entity_replacements_consistent": True,
            "all_columns_accounted_for": True,
            "training_excludes_direct_identifiers_and_free_text": True,
            "direct_identifier_values_not_copied": True,
        },
        statistical_similarity={"column_shapes": shape_scores, "column_pair_trends": pairs},
        summary=SimpleNamespace(
            requested_rows=len(output), text_cells_total=len(source) if "note" in source else 0,
            text_cells_processed=len(source) if "note" in source and text_complete else 0,
            text_cells_unresolved=0 if text_complete else 1,
            text_cells_requested=len(source) if "note" in source else 0,
            text_cells_generated=len(source) if "note" in source and text_complete else 0,
            text_consistency_verified=len(source) if "note" in source and text_complete else 0,
            text_consistency_unresolved=0 if text_complete else 1,
            known_original_sensitive_leaks=leaks, safe_identifier_format_matches=safe_identifiers,
            generated_identifier_counts={"customer_id": len(output)}, exact_business_record_matches=0,
            exact_narrative_matches=0, suspicious_narrative_matches=0,
            constraint_violations=rules or {}, privacy_exceptions=[],
        ),
        residual_privacy_findings=[], residual_privacy_risks=[],
    )


def _policy(**updates):
    values = {"security_prerequisites_satisfied": True, "require_nearest_neighbor": False, "minimum_metric_support": 2}
    values.update(updates)
    return EvaluationPolicy(**values)


def test_f6_safe_fictional_output_can_pass_controlled_technical_policy():
    source, profile = _fixture()
    generated = _result(source, source.assign(customer_id=[f"synthetic-id-{i:04d}" for i in range(len(source))], amount=source.amount + 0.25))
    evaluated = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert evaluated.release_decision.state == "PASS"
    assert evaluated.release_decision.export_authorized is True
    assert evaluated.privacy_report.summary["differential_privacy_claimed"] is False


def test_original_sensitive_value_leak_blocks_and_cannot_be_overridden_by_quality():
    source, profile = _fixture(sensitive_id=True)
    output = source.copy()
    generated = _result(source, output, leaks=1)
    evaluated = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert all(metric.value is None or metric.value >= 0.90 for metric in evaluated.quality_report.metrics)
    assert evaluated.release_decision.state == "BLOCKED"
    assert not evaluated.release_decision.export_authorized


def test_sensitive_business_attribute_overlap_is_not_confirmed_identifier_leak():
    source = pd.DataFrame({
        "customer_id": [f"source-{i:03d}" for i in range(40)],
        "segment": ["band-a", "band-b"] * 20,
        "amount": [float(value) for value in [3, 4, 5, 4] * 10],
    })
    profile = _profile(source)
    profile.columns[1].semantic.sensitivity = "sensitive_business_attribute"
    profile.columns[2].semantic.sensitivity = "sensitive_business_attribute"
    profile.columns[0].semantic.role = "direct_identifier"
    profile.columns[0].semantic.sensitivity = "direct_identifier"
    profile.profile_version = profile_version(profile)
    profile.approval.profile_version = profile.profile_version
    output = source.copy()
    output["customer_id"] = [f"synthetic-{i:03d}" for i in range(40)]
    generated = _result(source, output)
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert result.privacy_report.assessments["known_original_sensitive_values"]["matches"] == 0
    assert not any(item["code"] == "known_original_sensitive_leak" for item in result.privacy_report.findings)


def test_approved_hard_constraint_violation_blocks():
    source, profile = _fixture(hard_rule=True)
    output = source.copy()
    output.loc[0, "amount"] = 100.0
    generated = _result(source, output, rules={"amount-under-cap": 1})
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert result.quality_report.mandatory_checks["approved_hard_constraints"]["passed"] is False
    assert result.release_decision.state == "BLOCKED"


def test_high_quality_privacy_flag_requires_review():
    source, profile = _fixture()
    output = source.assign(customer_id=[f"synthetic-id-{i:04d}" for i in range(len(source))])
    output["amount"] += 0.1
    generated = _result(source, output)
    generated.summary.exact_business_record_matches = 2
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert result.release_decision.state == "REVIEW_REQUIRED"
    assert result.release_decision.export_authorized is False


def test_critical_relationship_failure_blocks_independently_of_privacy_screen():
    source, profile = _fixture()
    profile.relationships = []
    generated = _result(source, source.assign(customer_id=[f"synthetic-id-{i:04d}" for i in range(len(source))], amount=source.amount + 0.1))
    generated.statistical_similarity["column_pair_trends"]["segment|amount"]["score"] = 0.2
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy(critical_relationships=(("segment", "amount"),)))
    assert result.release_decision.state == "BLOCKED"
    assert result.release_decision.export_authorized is False


def test_missing_required_privacy_evidence_blocks():
    source, profile = _fixture()
    generated = _result(source, source.assign(customer_id=[f"synthetic-id-{i:04d}" for i in range(len(source))], amount=source.amount + 0.1))
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", EvaluationPolicy(security_prerequisites_satisfied=True))
    assert "nearest_neighbor_holdout_assessment" in result.privacy_report.missing_evidence
    assert result.release_decision.state == "BLOCKED"


def test_nearest_neighbor_evidence_requires_genuine_holdout_and_documented_threshold():
    source, profile = _fixture()
    output = source.assign(customer_id=[f"holdout-new-{i}" for i in range(len(source))], amount=source.amount + 0.1)
    generated = _result(source, output)
    generated.summary.nearest_neighbor_privacy = {
        "available": True,
        "fit_excluded_holdout": True,
        "training_holdout_separated": True,
        "train_rows": len(source),
        "holdout_rows": 8,
        "metric": "nearest-neighbor-distance-ratio",
        "risk": "elevated",
        "risk_threshold_documentation": "Fixture-only threshold defined before holdout scoring.",
        "training_source_sha256": dataset_fingerprint(source),
        "profile_sha256": hashlib.sha256(json.dumps(profile.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "generated_output_sha256": dataset_fingerprint(output),
        "holdout_sha256": "a" * 64,
        "split_method": "deterministic permutation; fixed seed 2026",
        "sampled_output_rows": len(output),
        "feature_count": 2,
    }
    report = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy(require_nearest_neighbor=True))
    assert report.privacy_report.assessments["nearest_neighbor_holdout"]["valid_holdout"] is True
    assert "nearest_neighbor_holdout_assessment" not in report.privacy_report.missing_evidence
    assert any(item["code"] == "nearest_neighbor_proximity_risk" for item in report.privacy_report.findings)
    assert report.release_decision.state == "REVIEW_REQUIRED"


def test_holdout_evidence_cannot_be_reused_for_another_artifact():
    source, profile = _fixture()
    output = source.assign(customer_id=[f"holdout-new-{i}" for i in range(len(source))], amount=source.amount + 0.1)
    generated = _result(source, output)
    generated.summary.nearest_neighbor_privacy = {
        "available": True, "fit_excluded_holdout": True, "training_holdout_separated": True,
        "train_rows": len(source), "holdout_rows": 8, "metric": "nearest-neighbor-distance-ratio",
        "risk": "low", "risk_threshold_documentation": "Fixed before assessment.",
        "training_source_sha256": dataset_fingerprint(source),
        "profile_sha256": hashlib.sha256(json.dumps(profile.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "generated_output_sha256": "b" * 64, "holdout_sha256": "a" * 64,
        "split_method": "deterministic permutation; fixed seed 2026",
    }
    report = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy(require_nearest_neighbor=True))
    assert report.privacy_report.assessments["nearest_neighbor_holdout"]["valid_holdout"] is False
    assert "nearest_neighbor_holdout_assessment" in report.privacy_report.missing_evidence


def test_incomplete_narrative_processing_blocks():
    source, profile = _fixture(narrative=True)
    generated = _result(source, source.assign(customer_id=[f"new-{i}" for i in range(len(source))], amount=source.amount + 0.1), text_complete=False)
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert result.quality_report.mandatory_checks["required_text_processing"]["passed"] is False
    assert result.release_decision.state == "BLOCKED"


def test_decision_binding_invalidates_changed_source_profile_or_artifact():
    source, profile = _fixture()
    generated = _result(source, source.assign(customer_id=[f"new-{i}" for i in range(len(source))], amount=source.amount + 0.1))
    evaluator = QualityAndPrivacyEvaluator()
    decision = evaluator.evaluate(source, generated, profile, "synthesis", _policy()).release_decision
    assert evaluator.decision_is_current(decision, source, generated, profile)
    changed_source = source.copy()
    changed_source.loc[0, "amount"] += 1
    assert not evaluator.decision_is_current(decision, changed_source, generated, profile)
    changed_profile = profile.model_copy(deep=True)
    changed_profile.warnings.append("changed")
    assert not evaluator.decision_is_current(decision, source, generated, changed_profile)
    generated.dataframe.loc[0, "amount"] += 1
    assert not evaluator.decision_is_current(decision, source, generated, profile)
    generated.dataframe.loc[0, "amount"] -= 1
    assert evaluator.decision_is_current(decision, source, generated, profile)
    generated.completion_status = "incomplete"
    assert not evaluator.decision_is_current(decision, source, generated, profile)


def test_engine_marked_fictional_identifier_format_is_informational_not_source_leak():
    source, profile = _fixture()
    output = source.assign(customer_id=[f"+1 555 012 {i:04d}" for i in range(len(source))], amount=source.amount + 0.1)
    generated = _result(source, output, safe_identifiers=len(output))
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert any(item["code"] == "recognized_safe_fictional_identifier_format" for item in result.privacy_report.findings)
    assert result.privacy_report.summary["confirmed_leak_count"] == 0


def test_unsupported_metrics_and_small_sample_limits_are_explicit():
    source, profile = _fixture(rows=8)
    output = source.assign(customer_id=[f"new-{i}" for i in range(len(source))], amount=source.amount + 0.1)
    generated = _result(source, output, shapes=False)
    generated.statistical_similarity = {"column_shapes": {}, "column_pair_trends": {}}
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy(minimum_metric_support=20))
    assert any(item.status == "unscorable" for item in result.quality_report.metrics)
    assert result.release_decision.state in {"REVIEW_REQUIRED", "BLOCKED"}
    assert not result.release_decision.export_authorized


def test_conditional_missingness_reports_use_separate_source_and_generated_group_denominators():
    source = pd.DataFrame({
        "segment": ["north"] * 20 + ["south"] * 20,
        "amount": [float(i) for i in range(40)],
        "optional": [None] * 10 + list(range(10)) + [None] * 10 + list(range(10)),
    })
    generated = pd.DataFrame({
        "segment": ["north"] * 30 + ["south"] * 10,
        "amount": [float(i) + 0.1 for i in range(40)],
        "optional": [None] * 20 + list(range(10)) + [None] * 5 + list(range(5)),
    })
    profile = _profile(source)
    result = _result(source, generated)
    evaluated = QualityAndPrivacyEvaluator().evaluate(source, result, profile, "synthesis", _policy())
    groups = evaluated.quality_report.aggregate_comparisons["conditional_missingness"]["optional_missing|segment"]["groups"]
    assert [(group["source_rows"], group["generated_rows"]) for group in groups] == [(20, 30), (20, 10)]
    assert [(group["source_missing"], group["generated_missing"]) for group in groups] == [(10, 20), (10, 5)]
    assert sum(group["source_rows"] for group in groups) == 40
    assert sum(group["generated_rows"] for group in groups) == 40
    histogram = evaluated.quality_report.aggregate_comparisons["numeric_histograms"]["amount"]
    assert sum(histogram["source_counts"]) == histogram["source_denominator"] == 40
    assert sum(histogram["generated_counts"]) == histogram["generated_denominator"] == 40


def test_synthesis_privacy_report_screens_near_duplicate_business_rows():
    source, profile = _fixture()
    output = source.copy()
    output["customer_id"] = [f"screened-{i:04d}" for i in range(len(output))]
    output.loc[0, "amount"] = source.loc[0, "amount"] + 100
    generated = _result(source, output)
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    screen = result.privacy_report.assessments["near_duplicate_business_rows"]
    assert screen["near_duplicate_generated_rows"] >= 1
    assert screen["minimum_similarity_threshold"] == 0.90
    assert any(item["code"] == "near_duplicate_business_row" for item in result.privacy_report.findings)


def test_anonymization_operation_reports_preservation_and_equivalence_classes():
    source, profile = _fixture()
    output = source.assign(customer_id=[f"replacement-{i}" for i in range(len(source))])
    generated = _result(source, output)
    generated.residual_privacy_risks = []
    result = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "anonymization", _policy())
    assert "approved_non_sensitive_preservation" in result.quality_report.mandatory_checks
    assert "quasi_identifier_equivalence_classes" in result.privacy_report.assessments


def test_review_and_blocked_states_never_authorize_export():
    source, profile = _fixture()
    generated = _result(source, source.assign(customer_id=[f"synthetic-id-{i:04d}" for i in range(len(source))], amount=source.amount + 0.1))
    generated.summary.exact_business_record_matches = 1
    review = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy())
    assert review.release_decision.state == "REVIEW_REQUIRED"
    assert review.release_decision.export_authorized is False
    blocked = QualityAndPrivacyEvaluator().evaluate(source, generated, profile, "synthesis", _policy(security_prerequisites_satisfied=False))
    assert blocked.release_decision.state == "BLOCKED"
    assert blocked.release_decision.export_authorized is False
