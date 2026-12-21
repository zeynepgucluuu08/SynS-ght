"""Bound, aggregate-only quality, privacy, and release evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from datasynth.core.contracts import BusinessRuleCandidate, DatasetProfile
from datasynth.discovery.business_rules import evaluate_business_rule
from datasynth.discovery.semantic import dataset_fingerprint, profile_version
from datasynth.discovery.sensitive import detect_sensitive_spans

Operation = Literal["anonymization", "synthesis"]
DecisionState = Literal["PASS", "REVIEW_REQUIRED", "BLOCKED"]


@dataclass(frozen=True)
class EvaluationPolicy:
    """Fail-closed technical policy. Security verification must come from the operator."""

    column_shape_target: float = 0.90
    pair_trend_target: float = 0.85
    conditional_missingness_target: float = 0.90
    supported_probability_error: float = 0.05
    joint_missingness_target: float = 0.95
    minimum_metric_support: int = 20
    report_category_min_support: int = 5
    require_nearest_neighbor: bool = True
    security_prerequisites_satisfied: bool = False
    critical_relationships: tuple[tuple[str, str], ...] = ()
    approved_utility_exceptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("column_shape_target", "pair_trend_target", "conditional_missingness_target", "joint_missingness_target"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1].")
        if not 0 <= self.supported_probability_error <= 1:
            raise ValueError("supported_probability_error must be in [0, 1].")
        if self.minimum_metric_support < 2 or self.report_category_min_support < 2:
            raise ValueError("Support thresholds must be at least 2.")


@dataclass
class MetricResult:
    name: str
    status: Literal["scored", "unscorable", "unsupported", "failed"]
    value: float | None = None
    target: float | None = None
    meets_target: bool | None = None
    support: int | None = None
    denominator: int | None = None
    details: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)


@dataclass
class QualityReport:
    metrics: list[MetricResult] = field(default_factory=list)
    mandatory_checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    aggregate_comparisons: dict[str, Any] = field(default_factory=dict)
    critical_relationships: list[dict[str, Any]] = field(default_factory=list)
    failed_metrics: list[str] = field(default_factory=list)
    unsupported_metrics: list[str] = field(default_factory=list)
    unscorable_metrics: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class PrivacyReport:
    findings: list[dict[str, Any]] = field(default_factory=list)
    assessments: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_evidence: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReleaseDecision:
    state: DecisionState
    export_authorized: bool
    reasons: list[str]
    evaluation_id: str
    binding: dict[str, str]
    legal_or_operational_prerequisites: list[str] = field(default_factory=list)


@dataclass
class EvaluationResult:
    operation: Operation
    output_size: int
    generation_status: str
    quality_report: QualityReport
    privacy_report: PrivacyReport
    release_decision: ReleaseDecision

    def to_dict(self) -> dict[str, Any]:
        """Return compact JSON-ready reports without source values or narratives."""
        return {
            "operation": self.operation,
            "output_size": self.output_size,
            "generation_status": self.generation_status,
            "quality": asdict(self.quality_report),
            "privacy": asdict(self.privacy_report),
            "release": asdict(self.release_decision),
        }


class QualityAndPrivacyEvaluator:
    """Evaluate engine output and bind the decision to source, profile, and artifact."""

    def evaluate(
        self,
        source: pd.DataFrame,
        generated: Any,
        profile: DatasetProfile,
        operation: Operation,
        policy: EvaluationPolicy | None = None,
    ) -> EvaluationResult:
        if operation not in ("anonymization", "synthesis"):
            raise ValueError("operation must be 'anonymization' or 'synthesis'.")
        policy = policy or EvaluationPolicy()
        output = _output_frame(generated)
        status = str(getattr(generated, "completion_status", "unknown"))
        summary = getattr(generated, "summary", None)
        validation = getattr(generated, "validation_results", {}) or {}
        binding = {
            "source_sha256": dataset_fingerprint(source),
            "profile_sha256": _profile_digest(profile),
            "generated_sha256": _generated_fingerprint(generated, output),
        }
        evaluation_id = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        quality = self._quality(source, output, profile, generated, operation, policy, status, summary, validation)
        privacy = self._privacy(source, output, profile, generated, operation, policy, summary)
        decision = self._decision(source, profile, generated, operation, policy, quality, privacy, status, binding, evaluation_id)
        return EvaluationResult(operation, len(output), status, quality, privacy, decision)

    def decision_is_current(
        self, decision: ReleaseDecision, source: pd.DataFrame, generated: Any, profile: DatasetProfile
    ) -> bool:
        """Detect mutation of any bound input/artifact after evaluation."""
        output = _output_frame(generated)
        current = {
            "source_sha256": dataset_fingerprint(source),
            "profile_sha256": _profile_digest(profile),
            "generated_sha256": _generated_fingerprint(generated, output),
        }
        expected = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
        return current == decision.binding and expected == decision.evaluation_id

    def _quality(
        self, source: pd.DataFrame, output: pd.DataFrame, profile: DatasetProfile,
        generated: Any, operation: Operation, policy: EvaluationPolicy, status: str,
        summary: Any, validation: Mapping[str, Any],
    ) -> QualityReport:
        report = QualityReport()
        expected_rows = len(source) if operation == "anonymization" else getattr(summary, "requested_rows", None)
        expected_schema = list(source.columns)
        checks = {
            "generation_complete": (status == "complete", status),
            "expected_row_count": (expected_rows is not None and len(output) == expected_rows, {"expected": expected_rows, "actual": len(output)}),
            "schema_integrity": (list(output.columns) == expected_schema, {"expected_columns": len(expected_schema), "actual_columns": len(output.columns)}),
            "logical_type_integrity": (_logical_types_match(source, output), None),
            "approved_hard_constraints": (True, {}),
            "required_transformation_coverage": (True, "No required transformations were identified."),
            "required_text_processing": (True, "No required text processing was identified."),
            "unresolved_sensitive_content": (True, "No unresolved content detected by available local screens."),
        }
        for key, value in (validation or {}).items():
            if key in {"schema_names_order_preserved", "logical_dtypes_preserved", "requested_row_count_met", "row_count_preserved", "approved_constraints_preserved", "known_sensitive_values_absent", "no_unprocessed_text_cells", "narrative_generation_complete", "text_consistency_verified", "all_columns_accounted_for", "direct_identifier_values_not_copied"}:
                if key == "schema_names_order_preserved":
                    checks["schema_integrity"] = (bool(value), {"engine_check": key})
                elif key == "logical_dtypes_preserved":
                    checks["logical_type_integrity"] = (bool(value), {"engine_check": key})
                elif key in {"requested_row_count_met", "row_count_preserved"}:
                    checks["expected_row_count"] = (bool(value), {"engine_check": key})
                elif key == "approved_constraints_preserved":
                    checks["approved_hard_constraints"] = (bool(value), {"engine_check": key})
                elif key in {"no_unprocessed_text_cells", "narrative_generation_complete", "text_consistency_verified"} and not bool(value):
                    checks["required_text_processing"] = (False, {"engine_check": key})
                elif key in {"known_sensitive_values_absent", "direct_identifier_values_not_copied"} and not bool(value):
                    checks["unresolved_sensitive_content"] = (False, {"engine_check": key})

        hard_rules = [rule for rule in profile.business_rules if rule.status == "user_approved_hard_constraint"]
        violations: dict[str, int | None] = {}
        for rule in hard_rules:
            evaluated = _evaluate_rule(output, rule, source)
            violations[rule.rule_id] = evaluated
        checks["approved_hard_constraints"] = (all(count == 0 for count in violations.values()), violations)

        text_columns = [c.name for c in profile.columns if c.semantic and c.semantic.role == "free_text"]
        if text_columns:
            if operation == "anonymization":
                total = sum(
                    int(source[name].dropna().astype(str).str.strip().ne("").sum())
                    for name in text_columns if name in source
                )
                reported_total = int(getattr(summary, "text_cells_total", 0))
                processed = int(getattr(summary, "text_cells_processed", 0))
                unresolved = int(getattr(summary, "text_cells_unresolved", 0))
                covered = unresolved == 0 and reported_total >= total and processed >= total
            else:
                requested = int(getattr(summary, "text_cells_requested", 0))
                generated_count = int(getattr(summary, "text_cells_generated", 0))
                unresolved = int(getattr(summary, "text_cells_unresolved", 0))
                expected_nonempty = sum(
                    int(output[name].dropna().astype(str).str.strip().ne("").sum())
                    for name in text_columns if name in output
                )
                covered = unresolved == 0 and requested == expected_nonempty and generated_count >= requested
            checks["required_text_processing"] = (covered, {"text_columns": len(text_columns), "unresolved_cells": unresolved})
        if operation == "anonymization":
            retained = [c.name for c in profile.columns if c.semantic and c.semantic.recommended_anonymization_strategy == "retain"]
            checks["approved_retention"] = (
                source.index.equals(output.index) and all(name in output and source[name].equals(output[name]) for name in retained),
                {"retained_columns": len(retained)},
            )
            required_transform_names = {
                column.name for column in profile.columns
                if column.semantic
                and column.semantic.sensitivity != "non_sensitive"
                and column.semantic.recommended_anonymization_strategy in {"pseudonymize", "generalize", "suppress", "redact_entities"}
            }
            transformed = getattr(summary, "columns_transformed", {}) or {}
            missing_transforms = sorted(name for name in required_transform_names if name not in transformed or transformed[name] == "preserve")
            checks["required_transformation_coverage"] = (not missing_transforms, {"missing_columns": missing_transforms})
            checks["approved_non_sensitive_preservation"] = (
                bool(validation.get("non_sensitive_values_preserved", False)),
                {"engine_evidence_present": "non_sensitive_values_preserved" in validation},
            )
            checks["missingness_preservation"] = (
                bool(validation.get("missingness_preserved", False)),
                {"engine_evidence_present": "missingness_preserved" in validation},
            )
            checks["entity_replacement_consistency"] = (
                bool(validation.get("entity_replacements_consistent", False)),
                {"engine_evidence_present": "entity_replacements_consistent" in validation},
            )
        else:
            coverage_present = "all_columns_accounted_for" in validation and "training_excludes_direct_identifiers_and_free_text" in validation
            direct_columns = [c.name for c in profile.columns if c.semantic and c.semantic.role == "direct_identifier"]
            identifier_evidence_present = not direct_columns or "direct_identifier_values_not_copied" in validation
            checks["required_transformation_coverage"] = (
                coverage_present and bool(validation.get("all_columns_accounted_for"))
                and bool(validation.get("training_excludes_direct_identifiers_and_free_text"))
                and identifier_evidence_present
                and (not direct_columns or bool(validation.get("direct_identifier_values_not_copied"))),
                {"engine_evidence_present": coverage_present and identifier_evidence_present, "direct_identifier_columns": len(direct_columns)},
            )
        if operation == "anonymization":
            checks["approved_transformation_compliance"] = (
                bool(validation.get("approved_constraints_preserved", False)),
                {"engine_evidence_present": "approved_constraints_preserved" in validation},
            )
            exceptions = list(getattr(summary, "privacy_exceptions", []) or [])
            report.summary["utility_schema_exceptions"] = exceptions
        else:
            self._synthesis_metrics(source, output, profile, generated, policy, report)
            if profile.fidelity_targets:
                from datasynth.evaluation.fidelity import report_target

                target_output = output.reindex(columns=source.columns)
                items = [report_target(source, target_output, target) for target in profile.fidelity_targets]
                checks["approved_fidelity_targets"] = (all(item["status"] == "met" for item in items), items)
                for item in items:
                    status = item["status"]
                    report.metrics.append(MetricResult(
                        name=f"fidelity:{item['target_id']}", status="unscorable" if status == "unmeasurable" else "scored",
                        value=item["output"]["value"], target=item["target"],
                        meets_target=None if status == "unmeasurable" else status == "met",
                        support=item["source"]["denominator"], denominator=item["output"]["denominator"], details=item,
                    ))

        for name, (passed, details) in checks.items():
            report.mandatory_checks[name] = {"passed": bool(passed), "details": details}
        mandatory_failures = [name for name, item in report.mandatory_checks.items() if not item["passed"]]
        report.failed_metrics.extend(mandatory_failures)
        report.failed_metrics.extend(metric.name for metric in report.metrics if metric.meets_target is False)
        report.unsupported_metrics = [metric.name for metric in report.metrics if metric.status == "unsupported"]
        report.unscorable_metrics = [metric.name for metric in report.metrics if metric.status == "unscorable"]
        report.summary.update({
            "mandatory_checks_passed": not mandatory_failures,
            "mandatory_failures": mandatory_failures,
            "metric_count": len(report.metrics),
            "scored_count": sum(metric.status == "scored" for metric in report.metrics),
            "unsupported_count": sum(metric.status == "unsupported" for metric in report.metrics),
            "unscorable_count": sum(metric.status == "unscorable" for metric in report.metrics),
            "quality_targets_met": not any(metric.meets_target is False for metric in report.metrics),
        })
        return report

    def _synthesis_metrics(
        self, source: pd.DataFrame, output: pd.DataFrame, profile: DatasetProfile,
        generated: Any, policy: EvaluationPolicy, report: QualityReport,
    ) -> None:
        similarity = getattr(generated, "statistical_similarity", {}) or {}
        shapes = similarity.get("column_shapes", {})
        pairs = similarity.get("column_pair_trends", {})
        report.aggregate_comparisons["relationships"] = {
            name: {
                "similarity": _float(item.get("score")),
                "metric": item.get("metric"),
                "source_signed_association": _float(item.get("source_signed_correlation")),
                "generated_signed_association": _float(item.get("synthetic_signed_correlation")),
                "absolute_signed_association_difference": _difference(
                    item.get("source_signed_correlation"), item.get("synthetic_signed_correlation")
                ),
                "source_support": int(item.get("source_sample_size", 0) or 0),
                "generated_support": int(item.get("synthetic_sample_size", 0) or 0),
            }
            for name, item in pairs.items()
        }
        for column, item in shapes.items():
            score = _float(item.get("score"))
            metric = MetricResult(f"column_shape:{column}", "scored" if score is not None else "unscorable", score, policy.column_shape_target,
                                  score >= policy.column_shape_target if score is not None else None,
                                  item.get("sample_size"), item.get("sample_size"), {"metric": item.get("metric")})
            report.metrics.append(metric)
        for pair, item in pairs.items():
            score = _float(item.get("score"))
            support = min(int(item.get("source_sample_size", 0) or 0), int(item.get("synthetic_sample_size", 0) or 0))
            status = "unscorable" if score is None or support < policy.minimum_metric_support else "scored"
            meets = score >= policy.pair_trend_target if score is not None else None
            report.metrics.append(MetricResult(f"pair_trend:{pair}", status, score if status == "scored" else None,
                policy.pair_trend_target, meets if status == "scored" else None, support, support,
                {"source_signed_association": item.get("source_signed_correlation"),
                 "generated_signed_association": item.get("synthetic_signed_correlation"),
                 "signed_association_difference": _difference(item.get("source_signed_correlation"), item.get("synthetic_signed_correlation"))}))
            if _policy_pair_is_critical(policy, pair) or _profile_relationship_is_critical(profile, pair):
                report.critical_relationships.append({"relationship": pair, "score": score, "target": policy.pair_trend_target,
                    "meets_target": meets, "signed_association_difference": _difference(item.get("source_signed_correlation"), item.get("synthetic_signed_correlation")), "support": support})
        expected_columns = [c for c in profile.columns if c.name in source and source[c.name].nunique(dropna=True) > 1 and c.semantic and c.semantic.role not in {"direct_identifier", "free_text", "key"}]
        for column in expected_columns:
            if column.name not in shapes:
                report.metrics.append(MetricResult(f"column_shape:{column.name}", "unscorable", target=policy.column_shape_target,
                    limitations=["No validated SDMetrics shape score was supplied by the generation result."]))
        expected_pairs = [(a.name, b.name) for i, a in enumerate(expected_columns) for b in expected_columns[i + 1:]]
        for left, right in expected_pairs:
            key = f"{left}|{right}"
            if key not in pairs and f"{right}|{left}" not in pairs:
                report.metrics.append(MetricResult(f"pair_trend:{key}", "unscorable", target=policy.pair_trend_target,
                    limitations=["Pair metric absent or unsupported by the generation result."]))
        report.aggregate_comparisons = _aggregate_comparisons(source, output, profile, policy.report_category_min_support)
        self._conditional_metrics(source, output, profile, policy, report)
        self._joint_missingness(source, output, policy, report)
        text_columns = [c.name for c in profile.columns if c.semantic and c.semantic.role == "free_text" and c.name in source and c.name in output]
        text_summary = {}
        for name in text_columns:
            before = source[name].dropna().astype(str)
            after = output[name].dropna().astype(str)
            text_summary[name] = {
                "source_nonempty_rows": int(before.str.strip().ne("").sum()),
                "generated_nonempty_rows": int(after.str.strip().ne("").sum()),
                "source_length_mean": float(before.str.len().mean()) if len(before) else None,
                "generated_length_mean": float(after.str.len().mean()) if len(after) else None,
                "source_length_p50": float(before.str.len().median()) if len(before) else None,
                "generated_length_p50": float(after.str.len().median()) if len(after) else None,
                "source_length_p95": float(before.str.len().quantile(.95)) if len(before) else None,
                "generated_length_p95": float(after.str.len().quantile(.95)) if len(after) else None,
            }
        report.aggregate_comparisons["text_characteristics"] = text_summary
        summary = getattr(generated, "summary", None)
        report.aggregate_comparisons["text_to_row_consistency"] = {
            "verified": int(getattr(summary, "text_consistency_verified", 0)),
            "unresolved": int(getattr(summary, "text_consistency_unresolved", 0)),
        }

    @staticmethod
    def _conditional_metrics(source: pd.DataFrame, output: pd.DataFrame, profile: DatasetProfile,
                             policy: EvaluationPolicy, report: QualityReport) -> None:
        candidates = [c.name for c in profile.columns if c.name in source and c.name in output and c.semantic and c.semantic.role not in {"direct_identifier", "free_text", "key"}]
        supported: list[float] = []
        comparisons: dict[str, Any] = {}
        for target in candidates:
            source_missing = source[target].isna()
            if source_missing.nunique() < 2:
                continue
            for condition in candidates:
                if condition == target or source[condition].nunique(dropna=True) > 20:
                    continue
                left_counts = source[condition].value_counts(dropna=True)
                right_counts = output[condition].value_counts(dropna=True)
                categories = [value for value in left_counts.index if left_counts[value] >= policy.minimum_metric_support and right_counts.get(value, 0) >= policy.minimum_metric_support]
                if not categories:
                    report.metrics.append(MetricResult(f"conditional_missingness:{target}|{condition}", "unscorable", target=policy.conditional_missingness_target,
                        limitations=["No category group met minimum source and generated denominators."]))
                    continue
                groups: list[dict[str, Any]] = []
                errors: list[float] = []
                for index, value in enumerate(categories):
                    src_mask = source[condition].eq(value).fillna(False)
                    out_mask = output[condition].eq(value).fillna(False)
                    src_den, out_den = int(src_mask.sum()), int(out_mask.sum())
                    src_num = int(source_missing[src_mask].sum())
                    out_num = int(output[target].isna()[out_mask].sum())
                    error = abs(src_num / src_den - out_num / out_den)
                    errors.append(error)
                    groups.append({"group": f"group_{index + 1}", "source_missing": src_num, "source_rows": src_den,
                                   "generated_missing": out_num, "generated_rows": out_den, "absolute_probability_error": error})
                worst = max(errors)
                similarity = max(0.0, 1.0 - worst)
                supported.append(worst)
                comparisons[f"{target}_missing|{condition}"] = {"groups": groups, "worst_group_probability_error": worst,
                    "support_weighted_denominator_source": sum(g["source_rows"] for g in groups),
                    "support_weighted_denominator_generated": sum(g["generated_rows"] for g in groups),
                    "limitations": ["Per-group conditional probabilities use each dataset's own group-row denominator; omitted groups are below support."]}
                meets_target = similarity >= policy.conditional_missingness_target and worst <= policy.supported_probability_error
                report.metrics.append(MetricResult(f"conditional_missingness:{target}|{condition}", "scored", similarity,
                    policy.conditional_missingness_target, meets_target,
                    min(sum(g["source_rows"] for g in groups), sum(g["generated_rows"] for g in groups)),
                    sum(g["source_rows"] for g in groups), {"worst_group_probability_error": worst,
                    "supported_probability_error_target": policy.supported_probability_error, "groups": groups}))
        report.aggregate_comparisons["conditional_missingness"] = comparisons
        if not supported and not any(source[name].isna().nunique() > 1 for name in candidates):
            report.metrics.append(MetricResult("conditional_missingness", "unsupported", target=policy.conditional_missingness_target,
                limitations=["No source column has variable missingness; the conditional metric is not statistically applicable."]))
        elif not supported:
            report.metrics.append(MetricResult("conditional_missingness", "unscorable", target=policy.conditional_missingness_target,
                limitations=["Missingness varied, but no condition-target group had adequate support."]))

    @staticmethod
    def _joint_missingness(source: pd.DataFrame, output: pd.DataFrame, policy: EvaluationPolicy, report: QualityReport) -> None:
        columns = [name for name in source.columns if source[name].isna().nunique() > 1]
        if len(columns) < 2:
            report.metrics.append(MetricResult("joint_missingness", "unsupported", target=policy.joint_missingness_target,
                limitations=["Fewer than two columns have variable missingness; the joint metric is not statistically applicable."]))
            return
        src = _pattern_frequencies(source[columns])
        out = _pattern_frequencies(output[columns])
        keys = set(src) | set(out)
        tv = 0.5 * sum(abs(src.get(key, 0.0) - out.get(key, 0.0)) for key in keys)
        score = max(0.0, 1.0 - tv)
        report.metrics.append(MetricResult("joint_missingness", "scored", score, policy.joint_missingness_target,
            score >= policy.joint_missingness_target, min(len(source), len(output)), max(len(source), len(output)),
            {"total_variation_distance": tv, "column_count": len(columns), "source_pattern_count": len(src), "generated_pattern_count": len(out)}))
        report.aggregate_comparisons["joint_missingness"] = {"source_patterns": _pattern_count_report(source[columns]),
            "generated_patterns": _pattern_count_report(output[columns]), "total_variation_distance": tv}

    def _privacy(
        self, source: pd.DataFrame, output: pd.DataFrame, profile: DatasetProfile, generated: Any,
        operation: Operation, policy: EvaluationPolicy, summary: Any,
    ) -> PrivacyReport:
        report = PrivacyReport()
        source_sensitive = _source_sensitive_values(source, profile)
        leak_count = max(
            _known_leak_count(output, source_sensitive),
            int(getattr(summary, "known_original_sensitive_leaks", 0) or 0),
        )
        report.assessments["known_original_sensitive_values"] = {"available": True, "matches": leak_count}
        if leak_count:
            report.findings.append({"severity": "critical", "code": "known_original_sensitive_leak", "count": leak_count,
                                    "message": "One or more known source-sensitive values appeared in generated output."})
        spans = 0
        safe_formats = 0
        direct_columns = {c.name for c in profile.columns if c.semantic and c.semantic.role == "direct_identifier"}
        safe_budget = int(getattr(summary, "safe_identifier_format_matches", 0) or 0)
        for column in output.columns:
            for value in output[column].dropna().tolist():
                if not isinstance(value, str):
                    continue
                found = detect_sensitive_spans(value)
                for _span in found:
                    if column in direct_columns and safe_budget > 0:
                        safe_formats += 1
                        safe_budget -= 1
                    else:
                        spans += 1
        report.assessments["residual_sensitive_patterns"] = {"available": True, "potential_matches": spans, "safe_fictional_identifier_formats": safe_formats}
        if spans:
            report.findings.append({"severity": "review", "code": "residual_sensitive_pattern", "count": spans,
                                    "message": "Deterministic patterns found potentially sensitive formats; false positives are possible."})
        if safe_formats:
            report.findings.append({"severity": "informational", "code": "recognized_safe_fictional_identifier_format", "count": safe_formats,
                                    "message": "Engine-marked fictional identifier formats were recognized; downstream format review remains necessary."})
        unresolved = len(profile.unresolved_findings) + sum(1 for f in profile.sensitive_findings if f.classification == "unresolved_semantic")
        report.assessments["unresolved_profile_findings"] = {"available": True, "count": unresolved}
        if unresolved:
            report.findings.append({"severity": "review", "code": "unresolved_profile_sensitive_content", "count": unresolved,
                                    "message": "Profile contains unresolved or potentially sensitive content classifications."})

        if operation == "anonymization":
            quasi = [c.name for c in profile.columns if c.name in output and c.semantic and (c.semantic.role == "quasi_identifier" or c.semantic.sensitivity == "quasi_identifier")]
            classes = _equivalence_classes(output, quasi)
            report.assessments["quasi_identifier_equivalence_classes"] = {"available": bool(quasi), "groups": classes}
            if any(group["small_class_count"] for group in classes):
                report.findings.append({"severity": "review", "code": "small_quasi_identifier_classes", "count": sum(g["small_class_count"] for g in classes),
                                        "message": "Some approved quasi-identifier combinations have small equivalence classes."})
            summary_risks = list(getattr(generated, "residual_privacy_risks", []) or [])
            report.assessments["residual_linkability"] = {"available": True, "flagged": bool(summary_risks), "risk_count": len(summary_risks)}
            if summary_risks:
                report.findings.append({"severity": "review", "code": "residual_linkability_or_pseudonymization_risk", "count": len(summary_risks),
                                        "message": "Anonymization engine reported residual linkability or transformation risks."})
            report.assessments["entity_replacement_consistency"] = {"available": True,
                "passed": bool(getattr(generated, "validation_results", {}).get("entity_replacements_consistent", False))}
        else:
            business_columns = [c.name for c in profile.columns if c.name in source and c.name in output and c.semantic and c.semantic.role not in {"direct_identifier", "free_text", "key"}]
            exact_rows = int(getattr(summary, "exact_business_record_matches", 0) or 0)
            report.assessments["exact_source_business_rows"] = {"available": True, "matches": exact_rows, "columns_compared": len(business_columns)}
            if exact_rows:
                report.findings.append({"severity": "review", "code": "exact_source_business_row", "count": exact_rows,
                                        "message": "Generated business attributes exactly match one or more source rows."})
            near_rows, near_unscored = _near_duplicate_rows(source, output, business_columns, threshold=0.90)
            report.assessments["near_duplicate_business_rows"] = {
                "available": len(business_columns) >= 2 and near_unscored == 0,
                "near_duplicate_generated_rows": near_rows,
                "rows_not_fully_screened": near_unscored,
                "columns_compared": len(business_columns),
                "minimum_similarity_threshold": 0.90,
                "candidate_limit_per_generated_row": 2000,
                "definition": "Share of comparable non-null business attributes equal to a source row; direct identifiers and free text excluded.",
            }
            if near_unscored:
                report.missing_evidence.append("near_duplicate_business_row_screen")
            if near_rows:
                report.findings.append({"severity": "review", "code": "near_duplicate_business_row", "count": near_rows,
                                        "message": "Generated rows closely match source business attributes under the documented similarity screen."})
            exact_text = int(getattr(summary, "exact_narrative_matches", 0) or 0)
            near_text = int(getattr(summary, "suspicious_narrative_matches", 0) or 0)
            narrative_available = bool(summary is not None and hasattr(summary, "exact_narrative_matches") and hasattr(summary, "suspicious_narrative_matches"))
            report.assessments["narrative_similarity"] = {"available": narrative_available,
                "exact_matches": exact_text, "suspicious_similar_matches": near_text}
            if any(c.semantic and c.semantic.role == "free_text" for c in profile.columns) and not narrative_available:
                report.missing_evidence.append("narrative_similarity_assessment")
            if exact_text or near_text:
                report.findings.append({"severity": "review", "code": "source_narrative_match", "count": exact_text + near_text,
                                        "message": "Narrative comparison found exact or suspiciously similar source text."})
            report.assessments["rare_or_singleton_replication"] = _rare_combination_assessment(source, output, profile)
            if report.assessments["rare_or_singleton_replication"].get("replicated_rows", 0):
                report.findings.append({"severity": "review", "code": "rare_combination_replication",
                    "count": report.assessments["rare_or_singleton_replication"]["replicated_rows"],
                    "message": "Generated output replicated combinations that were rare in the source."})
        holdout = getattr(summary, "nearest_neighbor_privacy", None)
        valid_holdout = (
            isinstance(holdout, Mapping)
            and holdout.get("available") is True
            and holdout.get("fit_excluded_holdout") is True
            and holdout.get("training_holdout_separated") is True
            and holdout.get("risk") in {"low", "elevated", "high"}
            and bool(str(holdout.get("risk_threshold_documentation", "")).strip())
            and holdout.get("training_source_sha256") == dataset_fingerprint(source)
            and holdout.get("profile_sha256") == _profile_digest(profile)
            and holdout.get("generated_output_sha256") == dataset_fingerprint(output)
            and _is_sha256(holdout.get("holdout_sha256"))
            and holdout.get("holdout_sha256") != dataset_fingerprint(source)
            and holdout.get("train_rows") == len(source)
            and isinstance(holdout.get("holdout_rows"), int)
            and holdout.get("holdout_rows", 0) > 0
            and bool(str(holdout.get("split_method", "")).strip())
        )
        report.assessments["nearest_neighbor_holdout"] = ({"available": True, "valid_holdout": True,
            "train_rows": holdout.get("train_rows"), "holdout_rows": holdout.get("holdout_rows"),
            "metric": holdout.get("metric"), "risk": holdout.get("risk"),
            "risk_threshold_documentation": holdout.get("risk_threshold_documentation"),
            "split_method": holdout.get("split_method"),
            "sampled_output_rows": holdout.get("sampled_output_rows"),
            "feature_count": holdout.get("feature_count")} if valid_holdout else
            {"available": False, "valid_holdout": False, "applicable": operation == "synthesis",
             "message": "No genuine holdout assessment from a model fitted without holdout records was supplied."})
        if operation == "synthesis" and not valid_holdout:
            report.missing_evidence.append("nearest_neighbor_holdout_assessment")
        elif valid_holdout and holdout.get("risk") in {"elevated", "high"}:
            report.findings.append({"severity": "review", "code": "nearest_neighbor_proximity_risk", "count": 1,
                                    "message": "A documented, holdout-separated nearest-neighbor screen reported elevated proximity risk."})
        report.assessments["rare_unique_combinations"] = report.assessments.get("rare_or_singleton_replication", {"available": False})
        if operation == "synthesis" and policy.require_nearest_neighbor and not valid_holdout:
            report.findings.append({"severity": "required_evidence_missing", "code": "nearest_neighbor_assessment_unavailable", "count": 1,
                                    "message": "A valid nearest-neighbor holdout assessment is required by policy but unavailable."})
        report.summary = {
            "confirmed_leak_count": leak_count,
            "review_finding_count": sum(f["severity"] == "review" for f in report.findings),
            "critical_finding_count": sum(f["severity"] == "critical" for f in report.findings),
            "missing_evidence_count": len(report.missing_evidence),
            "no_flags_is_not_anonymity_proof": True,
            "differential_privacy_claimed": False,
            "legal_compliance_claimed": False,
        }
        return report

    @staticmethod
    def _decision(
        source: pd.DataFrame, profile: DatasetProfile, generated: Any, operation: Operation,
        policy: EvaluationPolicy, quality: QualityReport, privacy: PrivacyReport, status: str,
        binding: dict[str, str], evaluation_id: str,
    ) -> ReleaseDecision:
        reasons: list[str] = []
        blocked: list[str] = []
        review: list[str] = []
        if status != "complete":
            blocked.append("Generation did not complete successfully.")
        for name, check in quality.mandatory_checks.items():
            if not check["passed"]:
                blocked.append(f"Mandatory quality check failed: {name}.")
        if any(f["severity"] == "critical" for f in privacy.findings):
            blocked.append("Confirmed original sensitive-value leakage was detected.")
        if any(name in quality.mandatory_checks and not quality.mandatory_checks[name]["passed"] for name in ("required_text_processing", "unresolved_sensitive_content")):
            blocked.append("Required sensitive or narrative processing remains unresolved.")
        if operation == "synthesis" and policy.require_nearest_neighbor and "nearest_neighbor_holdout_assessment" in privacy.missing_evidence:
            blocked.append("Required privacy assessment is unavailable: nearest-neighbor holdout evidence.")
        if not policy.security_prerequisites_satisfied:
            blocked.append("Security prerequisites for the data-processing workflow are not verified.")
        if profile.approval is None or profile.approval.dataset_fingerprint != dataset_fingerprint(source) or profile.approval.profile_version != profile_version(profile):
            blocked.append("The approved profile is absent, stale, or bound to a different source dataset.")
        elif set(rule.rule_id for rule in profile.business_rules if rule.status == "user_approved_hard_constraint") - set(profile.approval.approved_constraint_ids):
            blocked.append("The profile's hard constraints are not all represented in its approval record.")
        if operation == "anonymization" and not quality.mandatory_checks.get("approved_non_sensitive_preservation", {"passed": True})["passed"]:
            review.append("Approved non-sensitive value preservation failed or needs an explicit utility exception.")
        critical_metrics = [m for m in quality.metrics if any(m.name.endswith(f"{a}|{b}") or m.name.endswith(f"{b}|{a}") for a, b in policy.critical_relationships)]
        critical_misses = [m.name for m in critical_metrics if m.meets_target is False]
        critical_misses += [item["relationship"] for item in quality.critical_relationships if item.get("meets_target") is False]
        if critical_misses:
            blocked.append("Critical approved utility requirements failed: " + ", ".join(sorted(set(critical_misses))) + ".")
        critical_unscorable = [m.name for m in critical_metrics if m.status in {"unscorable", "unsupported", "failed"}]
        if critical_unscorable:
            blocked.append("Critical approved utility requirements lack valid evidence: " + ", ".join(critical_unscorable) + ".")
        for metric in quality.metrics:
            if metric.meets_target is False and metric.name not in critical_misses:
                review.append(f"Non-critical statistical target missed: {metric.name}.")
            elif metric.status in {"unscorable", "failed"}:
                review.append(f"Statistical evidence is insufficient or unsupported: {metric.name}.")
        if any(f["severity"] == "review" for f in privacy.findings):
            review.append("Unresolved privacy-screen flags require assessment; absence of flags is not proof of anonymity.")
        required_missing = privacy.missing_evidence if operation == "synthesis" and policy.require_nearest_neighbor else [
            item for item in privacy.missing_evidence if item != "nearest_neighbor_holdout_assessment"
        ]
        if required_missing:
            review.append("Privacy evidence is missing: " + ", ".join(required_missing) + ".")
        exceptions = list(getattr(getattr(generated, "summary", None), "privacy_exceptions", []) or [])
        if exceptions:
            review.append("Explicit utility/schema trade-offs require assessment.")
        if blocked:
            state: DecisionState = "BLOCKED"
            reasons = list(dict.fromkeys(blocked + review))
        elif review:
            state = "REVIEW_REQUIRED"
            reasons = list(dict.fromkeys(review))
        else:
            state = "PASS"
            reasons = ["All configured technical, privacy-evidence, approval, and security requirements passed. This is not proof of legal anonymization."]
        legal = []
        if not policy.security_prerequisites_satisfied:
            legal.append("Server-side local-only routing/fallback restrictions have not been independently verified.")
        legal.append("Legal basis, jurisdiction-specific review, and organizational release approval are outside this technical evaluator.")
        return ReleaseDecision(state, state == "PASS", reasons, evaluation_id, binding, legal)


def _output_frame(generated: Any) -> pd.DataFrame:
    frame = getattr(generated, "dataframe", None)
    if isinstance(frame, pd.DataFrame):
        return frame
    records = getattr(generated, "records", None)
    if records is not None:
        return pd.DataFrame(records)
    raise TypeError("generated must expose a pandas dataframe or records list.")


def _profile_digest(profile: DatasetProfile) -> str:
    payload = profile.model_dump(mode="json")
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _generated_fingerprint(generated: Any, output: pd.DataFrame) -> str:
    """Fingerprint all evaluator-relevant result evidence without retaining it."""
    summary = getattr(generated, "summary", None)
    if hasattr(summary, "__dataclass_fields__"):
        # dataclasses.asdict() reconstructs Counter from (key, value) pairs,
        # turning each pair into a tuple key and making the result non-JSON-safe.
        summary = {name: getattr(summary, name) for name in summary.__dataclass_fields__}
    payload = {
        "dataframe_sha256": dataset_fingerprint(output),
        "completion_status": getattr(generated, "completion_status", None),
        "validation_results": getattr(generated, "validation_results", None),
        "statistical_similarity": getattr(generated, "statistical_similarity", None),
        "summary": summary,
        "residual_privacy_findings": getattr(generated, "residual_privacy_findings", None),
        "residual_privacy_risks": getattr(generated, "residual_privacy_risks", None),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _difference(left: Any, right: Any) -> float | None:
    a, b = _float(left), _float(right)
    return abs(a - b) if a is not None and b is not None else None


def _logical_types_match(source: pd.DataFrame, output: pd.DataFrame) -> bool:
    if list(source.columns) != list(output.columns):
        return False
    def family(dtype: Any) -> str:
        if pd.api.types.is_datetime64_any_dtype(dtype): return "datetime"
        if pd.api.types.is_bool_dtype(dtype): return "boolean"
        if pd.api.types.is_numeric_dtype(dtype): return "numeric"
        return "text_or_category"
    return all(family(source[name].dtype) == family(output[name].dtype) for name in source.columns)


def _evaluate_rule(frame: pd.DataFrame, rule: BusinessRuleCandidate, source: pd.DataFrame) -> int | None:
    safe: dict[str, set[str]] = {}
    for name in frame.columns:
        safe[name] = set(source[name].dropna().astype(str).unique())
    try:
        result = evaluate_business_rule(frame, rule, safe_category_values=safe)
    except (KeyError, TypeError, ValueError):
        return None
    if result.validation_status != "validated":
        return None
    return result.violation_count


def _profile_relationship_is_critical(profile: DatasetProfile, pair: str) -> bool:
    left, _, right = pair.partition("|")
    for relationship in profile.relationships:
        pair_members = set(relationship.columns)
        if pair_members == {left, right} and (relationship.nature.casefold() in {"critical", "business_requirement", "user_approved"} or bool(relationship.evidence.get("critical"))):
            return True
    return False


def _policy_pair_is_critical(policy: EvaluationPolicy, pair: str) -> bool:
    left, _, right = pair.partition("|")
    return any({left, right} == {a, b} for a, b in policy.critical_relationships)


def _pattern_frequencies(frame: pd.DataFrame) -> dict[tuple[bool, ...], float]:
    if frame.empty:
        return {}
    patterns = frame.isna().apply(tuple, axis=1).value_counts(normalize=True)
    return {tuple(key): float(value) for key, value in patterns.items()}


def _pattern_count_report(frame: pd.DataFrame) -> dict[str, int]:
    patterns = frame.isna().apply(tuple, axis=1).value_counts()
    return {"pattern_count": int(len(patterns)), "rows": int(patterns.sum()), "small_support_patterns": int((patterns < 5).sum())}


def _aggregate_comparisons(source: pd.DataFrame, output: pd.DataFrame, profile: DatasetProfile, minimum: int) -> dict[str, Any]:
    result: dict[str, Any] = {"numeric_histograms": {}, "categorical_frequencies": {}, "date_distributions": {}, "missingness": {}}
    semantics = {c.name: c.semantic for c in profile.columns}
    for name in source.columns:
        if name not in output:
            continue
        src, out = source[name], output[name]
        result["missingness"][name] = {"source_missing": int(src.isna().sum()), "source_rows": len(src),
            "generated_missing": int(out.isna().sum()), "generated_rows": len(out),
            "source_rate": float(src.isna().mean()) if len(src) else None, "generated_rate": float(out.isna().mean()) if len(out) else None}
        sem = semantics.get(name)
        sensitive = bool(sem and sem.sensitivity not in {"non_sensitive"})
        date_source = pd.to_datetime(src, errors="coerce", format="mixed", dayfirst=True)
        date_output = pd.to_datetime(out, errors="coerce", format="mixed", dayfirst=True)
        is_date = pd.api.types.is_datetime64_any_dtype(src.dtype) or (date_source.notna().sum() >= max(5, int(len(src) * .8)) and src.dropna().astype(str).str.contains(r"[-/]").mean() > .8)
        if is_date:
            result["date_distributions"][name] = {"source_by_year": _year_counts(date_source, minimum), "generated_by_year": _year_counts(date_output, minimum),
                "source_nonmissing": int(date_source.notna().sum()), "generated_nonmissing": int(date_output.notna().sum())}
        elif pd.api.types.is_numeric_dtype(src.dtype) and not pd.api.types.is_bool_dtype(src.dtype) and not sensitive:
            s, g = pd.to_numeric(src, errors="coerce").dropna(), pd.to_numeric(out, errors="coerce").dropna()
            if len(s):
                combined = pd.concat([s, g], ignore_index=True)
                low, high = float(combined.min()), float(combined.max())
                if low == high:
                    edges = np.array([low - .5, high + .5])
                else:
                    edges = np.histogram_bin_edges(
                        combined.to_numpy(dtype=float),
                        bins=min(10, max(1, int(np.sqrt(len(combined))))),
                    )
                    edges[0], edges[-1] = low, high
                src_count, _ = np.histogram(s, bins=edges)
                out_count, _ = np.histogram(g, bins=edges)
                result["numeric_histograms"][name] = {"bin_edges": [float(x) for x in edges], "source_counts": src_count.astype(int).tolist(),
                    "generated_counts": out_count.astype(int).tolist(), "source_denominator": len(s), "generated_denominator": len(g)}
        elif not (sem and sem.role in {"direct_identifier", "free_text", "key"}):
            src_counts, out_counts = src.value_counts(dropna=True), out.value_counts(dropna=True)
            categories = set(src_counts.index) | set(out_counts.index)
            high = [v for v in categories if int(src_counts.get(v, 0)) >= minimum and int(out_counts.get(v, 0)) >= minimum]
            low_src = sum(int(src_counts.get(v, 0)) for v in categories if v not in high)
            low_out = sum(int(out_counts.get(v, 0)) for v in categories if v not in high)
            table = []
            for index, value in enumerate(sorted(high, key=lambda x: str(x))):
                label = f"category_{index + 1}" if sensitive else str(value)[:80]
                table.append({"category": label, "source_count": int(src_counts.get(value, 0)), "generated_count": int(out_counts.get(value, 0))})
            if low_src or low_out:
                table.append({"category": "suppressed_low_support", "source_count": low_src, "generated_count": low_out})
            result["categorical_frequencies"][name] = {"categories": table, "source_denominator": int(src.notna().sum()), "generated_denominator": int(out.notna().sum()), "low_support_grouped": bool(low_src or low_out)}
    return result


def _year_counts(values: pd.Series, minimum: int) -> dict[str, int]:
    years = values.dropna().dt.year.value_counts().sort_index()
    result = {str(int(year)): int(count) for year, count in years.items() if count >= minimum}
    suppressed = int(years[years < minimum].sum())
    if suppressed:
        result["suppressed_low_support"] = suppressed
    return result


def _source_sensitive_values(source: pd.DataFrame, profile: DatasetProfile) -> set[str]:
    sensitive_columns = {
        c.name for c in profile.columns
        if c.semantic and (
            c.semantic.role == "direct_identifier"
            or c.semantic.sensitivity == "direct_identifier"
        )
    }
    values: set[str] = set()
    for name in source.columns:
        for value in source[name].dropna().tolist():
            text = str(value).strip()
            if name in sensitive_columns and len(text) >= 3:
                values.add(text.casefold())
            if isinstance(value, str):
                for span in detect_sensitive_spans(value):
                    token = value[span.start:span.end].casefold().strip()
                    if len(token) >= 4:
                        values.add(token)
    for finding in profile.sensitive_entity_findings:
        if finding.column in source and finding.row_position < len(source):
            cell = source.iloc[finding.row_position][finding.column]
            if isinstance(cell, str) and finding.char_end <= len(cell):
                values.add(cell[finding.char_start:finding.char_end].casefold().strip())
    return {value for value in values if value}


def _known_leak_count(output: pd.DataFrame, values: set[str]) -> int:
    count = 0
    for value in output.to_numpy().ravel().tolist():
        folded = str(value).casefold()
        if not isinstance(value, str):
            if folded in values:
                count += 1
            continue
        for sensitive in values:
            if sensitive.isdigit():
                found = re.search(rf"(?<!\d){re.escape(sensitive)}(?!\d)", folded)
            else:
                found = sensitive in folded
            if found:
                count += 1
    return count
def _row_key(row: pd.Series, columns: list[str]) -> tuple[str, ...]:
    return tuple("<NULL>" if pd.isna(row[name]) else str(row[name]) for name in columns)


def _near_duplicate_rows(source: pd.DataFrame, output: pd.DataFrame, columns: list[str], threshold: float) -> tuple[int, int]:
    """Count generated rows highly similar to a source business row; retain no row matches."""
    if len(columns) < 2 or source.empty or output.empty:
        return 0, len(output)
    source_values = source[columns].reset_index(drop=True)
    generated_values = output[columns].reset_index(drop=True)
    source_records = [tuple(row) for row in source_values.itertuples(index=False, name=None)]
    inverted: dict[tuple[int, str], list[int]] = {}
    for row_index, row in enumerate(source_records):
        for column_index, value in enumerate(row):
            if not pd.isna(value):
                inverted.setdefault((column_index, str(value)), []).append(row_index)
    matches = 0
    unscored = 0
    for generated_row in generated_values.itertuples(index=False, name=None):
        candidate_indices: set[int] = set()
        for column_index, value in enumerate(generated_row):
            if not pd.isna(value):
                candidate_indices.update(inverted.get((column_index, str(value)), ()))
                if len(candidate_indices) > 2000:
                    break
        if len(candidate_indices) > 2000:
            unscored += 1
            continue
        best = 0.0
        for source_index in candidate_indices:
            source_row = source_records[source_index]
            comparable = [i for i, (left, right) in enumerate(zip(generated_row, source_row)) if not pd.isna(left) and not pd.isna(right)]
            if not comparable:
                continue
            similarity = sum(str(generated_row[i]) == str(source_row[i]) for i in comparable) / len(comparable)
            best = max(best, similarity)
            if best >= threshold:
                matches += 1
                break
    return matches, unscored


def _equivalence_classes(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    result = []
    groups = [(name,) for name in columns] + [(a, b) for i, a in enumerate(columns) for b in columns[i + 1:]]
    for group in groups[:100]:
        sizes = frame.groupby(list(group), dropna=False, sort=False).size()
        result.append({"column_count": len(group), "combination_count": int(len(sizes)), "small_class_count": int((sizes < 2).sum()),
                      "minimum_class_size": int(sizes.min()) if len(sizes) else 0, "minimum_k": 2})
    return result


def _rare_combination_assessment(source: pd.DataFrame, output: pd.DataFrame, profile: DatasetProfile) -> dict[str, Any]:
    columns = [c.name for c in profile.columns if c.name in source and c.name in output and c.semantic and c.semantic.role not in {"direct_identifier", "free_text", "key"} and source[c.name].nunique(dropna=True) <= 50]
    if not columns:
        return {"available": False, "replicated_rows": 0, "reason": "No supported business-attribute combinations."}
    source_keys = Counter(_row_key(row, columns) for _, row in source.iterrows())
    rare = {key for key, count in source_keys.items() if count <= 2}
    replicated = sum(_row_key(row, columns) in rare for _, row in output.iterrows())
    return {"available": True, "replicated_rows": int(replicated), "rare_source_combinations": len(rare), "columns_compared": len(columns),
            "support_threshold": 2, "limitations": "Screening heuristic; not a membership-inference or anonymity guarantee."}
