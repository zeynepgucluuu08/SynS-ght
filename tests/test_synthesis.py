"""Offline F5 integration tests with real SDV fitting and mocked narrative generation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from datasynth.core.contracts import (
    BusinessRuleCandidate,
    ColumnSemantics,
    DatasetContext,
    DiscoveryCoverage,
    SemanticEvidence,
    TextColumnCharacteristics,
)
from datasynth.discovery import ProfileApprovalManager, profile_dataframe
from datasynth.discovery.semantic import profile_version
from datasynth.engines.synthesis import (
    SyntheticDataEngine,
    SyntheticDataConfig,
    _ColumnPlan,
    SyntheticGenerationSummary,
    SyntheticNarrativeBatch,
)
from datasynth.gateway.client import GatewayResponseMetadata, StructuredInferenceResult
from tests.fixtures.employee_dataset import generate_employee_dataset
from tests.fixtures.insurance_dataset import generate_insurance_dataset
from tests.fixtures.order_dataset import generate_order_dataset
from tests.fixtures.general_quality_dataset import generate_general_quality_dataset
from tests.fixtures.conditional_missingness_dataset import generate_conditional_missingness_dataset
from tests.test_semantic_discovery import MockSemanticGateway, _run

FIXTURE_DIR = Path(__file__).parent / "fixtures"


class MockNarrativeGateway:
    def __init__(self, mode: str = "valid") -> None:
        self.mode = mode
        self.calls: list[dict[str, Any]] = []

    def infer_structured(self, prompt: str, response_schema: type[BaseModel], **kwargs: Any) -> Any:
        assert response_schema is SyntheticNarrativeBatch
        assert kwargs["temperature"] == 0
        assert kwargs["max_output_tokens"] <= 1800
        payload = json.loads(prompt.split("Payload: ", 1)[1])
        self.calls.append({"prompt": prompt, "payload": payload, "kwargs": kwargs})
        rows = payload["items"]
        output = []
        for item in rows:
            attributes = item["attributes"]
            value = next((str(value) for key, value in attributes.items() if key not in {"full_name", "insured_name"}), "fictional")
            prefix = "TR:" if item["language"] == "tr" else "EN:" if item["language"] == "en" else ""
            text = f"{prefix} Synthetic business update for {value}."
            if self.mode == "empty":
                text = ""
            elif self.mode == "leak":
                text = "EN: Ayşe Kaya reported a claim at ayse.kaya@example.com."
            elif self.mode == "bad_language":
                text = "Wrong language with unrelated data."
            output.append({"synthetic_row_id": item["synthetic_row_id"], "text": text})
        if self.mode == "missing":
            output = output[:-1]
        elif self.mode == "duplicate":
            output.append(dict(output[0]))
        value = SyntheticNarrativeBatch.model_validate({"results": output})
        metadata = GatewayResponseMetadata(
            request_id="offline-synth-test", requested_model="mock-local", served_model="mock-local",
            provider="local", fallback_status="off", latency_ms=1,
            usage={"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
        )
        return StructuredInferenceResult(value=value, metadata=metadata)

def _profile_with_semantics(
    frame: pd.DataFrame,
    semantics: dict[str, tuple[str, str, str]],
    *,
    business_rules: list[BusinessRuleCandidate] | None = None,
    text_language: str = "unknown",
) -> Any:
    profile = profile_dataframe(frame)
    profile.context = DatasetContext(domain="operations", business_context="Fictional test fixture", validation_status="validated")
    text_count = sum(
        int(frame[name].dropna().astype(str).str.strip().ne("").sum())
        for name, (role, _sensitivity, _strategy) in semantics.items() if role == "free_text"
    )
    profile.coverage = DiscoveryCoverage(
        text_cells_total=text_count,
        deterministic_text_cells_processed=text_count,
        llm_text_cells_processed=text_count,
        status="complete",
    )
    profile.unresolved_findings = []
    for column in profile.columns:
        role, sensitivity, strategy = semantics[column.name]
        column.semantic = ColumnSemantics(
            meaning=column.name.replace("_", " "),
            role=role,
            sensitivity=sensitivity,
            recommended_synthesis_strategy=strategy,
            evidence=[SemanticEvidence(source="user", supporting_facts=["Independent fictional fixture annotation."], validation_status="user_approved")],
            validation_status="validated",
        )
    profile.business_rules = list(business_rules or [])
    for name, (role, _sensitivity, _strategy) in semantics.items():
        if role == "free_text":
            nonempty = frame[name].dropna().astype(str)
            lengths = nonempty.str.len()
            profile.text_characteristics.append(TextColumnCharacteristics(
                column=name,
                language=text_language,
                purpose="operational_note",
                tone="neutral",
                topics=["claim" if "claim" in name else "business update"],
                length_characteristics={
                    "min": float(lengths.min()) if len(lengths) else 0.0,
                    "max": float(lengths.max()) if len(lengths) else 0.0,
                    "mean": float(lengths.mean()) if len(lengths) else 0.0,
                    "p50": float(lengths.quantile(0.5)) if len(lengths) else 0.0,
                    "p95": float(lengths.quantile(0.95)) if len(lengths) else 0.0,
                },
                validation_status="validated",
            ))
    profile.profile_version = profile_version(profile)
    return profile


def _approve(
    frame: pd.DataFrame,
    profile: Any,
    manager: ProfileApprovalManager,
    constraint_ids: list[str] | None = None,
) -> Any:
    from datasynth.core.contracts import ProfileCorrections

    return manager.approve(
        profile,
        frame,
        ProfileCorrections(approved_constraint_ids=constraint_ids or []),
        approved_at="2026-12-15T00:00:00Z",
    )


def _fixture_semantics(frame: pd.DataFrame, label: str) -> dict[str, tuple[str, str, str]]:
    if label == "employee":
        return {
            "employee_id": ("direct_identifier", "direct_identifier", "preserve_relationship"),
            "full_name": ("direct_identifier", "direct_identifier", "preserve_relationship"),
            "email": ("direct_identifier", "direct_identifier", "preserve_relationship"),
            "phone": ("direct_identifier", "direct_identifier", "preserve_relationship"),
            "department": ("dimension", "non_sensitive", "categorical_resample"),
            "age": ("quasi_identifier", "quasi_identifier", "parametric"),
            "salary": ("sensitive_attribute", "sensitive_business_attribute", "parametric"),
            "hire_date": ("temporal", "quasi_identifier", "preserve_relationship"),
            "termination_date": ("temporal", "quasi_identifier", "preserve_relationship"),
            "employment_status": ("dimension", "sensitive_business_attribute", "categorical_resample"),
            "city": ("quasi_identifier", "quasi_identifier", "categorical_resample"),
            "performance_score": ("sensitive_attribute", "sensitive_business_attribute", "parametric"),
            "employee_note": ("free_text", "personal_data", "generate_text"),
        }
    if label == "order":
        return {
            "order_ref": ("direct_identifier", "direct_identifier", "preserve_relationship"),
            "area": ("quasi_identifier", "quasi_identifier", "categorical_resample"),
            "fulfillment_node": ("dimension", "quasi_identifier", "categorical_resample"),
            "item_family": ("dimension", "non_sensitive", "categorical_resample"),
            "units": ("measure", "non_sensitive", "parametric"),
            "unit_cost": ("measure", "non_sensitive", "parametric"),
            "line_value": ("measure", "non_sensitive", "preserve_relationship"),
            "placed_on": ("temporal", "quasi_identifier", "preserve_relationship"),
            "dispatched_on": ("temporal", "quasi_identifier", "preserve_relationship"),
            "state": ("dimension", "non_sensitive", "categorical_resample"),
            "campaign_code": ("quasi_identifier", "quasi_identifier", "categorical_resample"),
            "buyer_contact": ("direct_identifier", "direct_identifier", "preserve_relationship"),
            "contact_note": ("free_text", "personal_data", "generate_text"),
            "empty_field": ("other", "non_sensitive", "review_required"),
            "constant_flag": ("dimension", "non_sensitive", "categorical_resample"),
        }
    return {
        "client_ref": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "policy_ref": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "insured_name": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "contact_email": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "phone_number": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "mailing_address": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "city": ("quasi_identifier", "quasi_identifier", "categorical_resample"),
        "claim_type": ("dimension", "non_sensitive", "categorical_resample"),
        "claim_amount": ("measure", "non_sensitive", "parametric"),
        "amount_floor": ("measure", "non_sensitive", "parametric"),
        "claim_note": ("free_text", "personal_data", "generate_text"),
    }


def _approved_fixture(label: str, frame: pd.DataFrame) -> tuple[Any, ProfileApprovalManager]:
    rules: list[BusinessRuleCandidate] = []
    constraint_ids: list[str] = []
    if label in {"employee", "order"}:
        discovered, _ = _run(frame, MockSemanticGateway())
        rules = discovered.business_rules
        if label == "employee":
            constraint_ids = [rule.rule_id for rule in rules if rule.rule_type == "date_ordering"]
        else:
            constraint_ids = [
                rule.rule_id for rule in rules
                if rule.rule_type in {"arithmetic_dependency", "date_ordering", "functional_dependency"}
                and rule.status == "observed_constraint_candidate"
            ]
    elif label == "insurance":
        candidate = BusinessRuleCandidate(
            rule_id="claim-floor", rule_type="numeric_comparison",
            referenced_columns=["claim_amount", "amount_floor"], operator=">=",
            source="user", status="observed_constraint_candidate", applicable_rows=len(frame),
            satisfied_rows=len(frame), violation_count=0, observed_support=1.0, validation_status="validated",
        )
        rules = [candidate]
        constraint_ids = [candidate.rule_id]

    profile = _profile_with_semantics(
        frame,
        _fixture_semantics(frame, label),
        business_rules=rules,
        text_language="mixed" if label == "insurance" else "unknown",
    )
    manager = ProfileApprovalManager()
    return _approve(frame, profile, manager, constraint_ids), manager


def test_approval_is_exact_dataset_and_profile_bound_and_row_count_is_validated() -> None:
    frame = pd.DataFrame({"amount": np.arange(30, dtype=float), "kind": ["a", "b"] * 15})
    semantics = {"amount": ("measure", "non_sensitive", "parametric"), "kind": ("dimension", "non_sensitive", "categorical_resample")}
    profile = _profile_with_semantics(frame, semantics)
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    engine = SyntheticDataEngine(manager)
    with pytest.raises(ValueError, match="approval is missing, stale"):
        engine.generate(frame.assign(amount=frame["amount"] + 1), approved, 10, seed=2)
    with pytest.raises(ValueError, match="approval is missing, stale"):
        SyntheticDataEngine(ProfileApprovalManager()).generate(frame, approved, 10)
    with pytest.raises(ValueError, match="positive integer"):
        engine.generate(frame, approved, 0)
    with pytest.raises(ValueError, match="positive integer"):
        engine.generate(frame, approved, True)
    changed = approved.model_copy(deep=True)
    changed.columns[0].semantic.meaning = "changed after approval"
    with pytest.raises(ValueError, match="approval is missing, stale"):
        engine.generate(frame, changed, 10)


def test_text_stored_numeric_measures_reach_sdv_as_numeric_and_keys_are_excluded() -> None:
    frame = pd.DataFrame({
        "claim_id": [f"{index + 1:06d}" for index in range(30)],
        "parts_cost": [f"{index * 10 + 100:.2f}" for index in range(30)],
        "labor_cost": [f"{index * 5 + 50:.2f}" for index in range(30)],
        "claim_amount": [f"{index * 15 + 150:.2f}" for index in range(30)],
        "paid_amount": [None if index >= 28 else f"{index * 12 + 120:.2f}" for index in range(30)],
    })
    profile = profile_dataframe(frame)
    for column in profile.columns:
        is_key = column.name == "claim_id"
        column.semantic = ColumnSemantics(
            meaning=column.name,
            role="key" if is_key else "measure",
            sensitivity="quasi_identifier" if is_key else "sensitive_business_attribute",
            recommended_synthesis_strategy="sample" if is_key else "parametric",
            validation_status="validated",
        )

    engine = SyntheticDataEngine(ProfileApprovalManager())
    summary = SyntheticGenerationSummary(requested_rows=len(frame))
    plans, _ = engine._plan_columns(frame, profile, summary)
    training, sdtypes = engine._training_frame(frame, plans, summary)

    assert plans["claim_id"].kind == "direct_identifier"
    assert "claim_id" not in training.columns
    for name in ("parts_cost", "labor_cost", "claim_amount", "paid_amount"):
        assert plans[name].kind == "numeric"
        assert sdtypes[name] == "numerical"
        assert pd.api.types.is_float_dtype(training[name].dtype)
    assert summary.unsupported_columns == []


def test_real_sdv_generation_for_all_three_fixtures_and_profile_driven_preparation() -> None:
    cases = [
        ("employee", generate_employee_dataset(), 73, 13),
        ("order", generate_order_dataset(), 47, 29),
        ("insurance", generate_insurance_dataset(), 19, 41),
    ]
    for label, frame, requested, seed in cases:
        truth = json.loads((FIXTURE_DIR / f"{label}_ground_truth.json").read_text(encoding="utf-8"))
        original = copy.deepcopy(frame)
        approved, manager = _approved_fixture(label, frame)
        mock_gateway = MockNarrativeGateway()
        result = SyntheticDataEngine(manager, gateway_client=mock_gateway).generate(frame, approved, requested, seed=seed)
        out = result.dataframe

        assert result.completion_status == "complete", (label, result.summary.failure_code, result.validation_results)
        assert frame.equals(original)
        assert out.shape == (requested, len(frame.columns))
        assert list(out.columns) == list(frame.columns)
        assert result.summary.generated_rows == requested
        assert result.summary.training_columns
        assert all(result.summary.column_classes[name] == "direct_identifier" for name in truth.get("sensitive_annotations", {}) if name in result.summary.column_classes and name in {"email", "phone", "buyer_contact"}) is True
        assert not any(result.summary.column_classes[name] == "free_text" for name in result.summary.training_columns)
        assert not any("email" in name or "phone" in name or "name" in name for name in result.summary.training_columns)
        assert result.validation_results["source_unchanged"]
        assert result.validation_results["requested_row_count_met"]
        assert result.validation_results["training_excludes_direct_identifiers_and_free_text"]
        assert result.validation_results["generated_record_ids_unique"]
        assert result.validation_results["direct_identifier_values_not_copied"]
        assert result.validation_results["approved_constraints_preserved"]
        assert result.summary.known_original_sensitive_leaks == 0
        assert result.summary.residual_sensitive_pattern_count == 0
        assert result.summary.text_cells_generated > 0
        assert result.summary.text_cells_unresolved == 0
        assert mock_gateway.calls
        assert all("source notes" not in call["prompt"].casefold() for call in mock_gateway.calls)
        direct_columns = {
            "employee": ("employee_id", "full_name", "email", "phone"),
            "order": ("order_ref", "buyer_contact"),
            "insurance": ("client_ref", "policy_ref", "insured_name", "contact_email", "phone_number", "mailing_address"),
        }[label]
        for column in direct_columns:
            raw_values = {str(value) for value in frame[column].dropna() if len(str(value)) >= 4}
            assert not any(value in call["prompt"] for value in raw_values for call in mock_gateway.calls)
        assert result.export_authorized is False
        assert result.statistical_similarity["quality_report_status"] == "complete"
        assert "column_shapes" in result.statistical_similarity
        assert "column_pair_trends" in result.statistical_similarity
        assert result.summary.fit_seconds > 0 and result.summary.sample_seconds > 0
        if label == "employee":
            assert out["employee_id"].is_unique
            assert out["email"].is_unique
            assert set(out["employee_note"].dropna().str[:3]).issubset({"TR:", "EN:"})
            employee_truth = truth["invariants"]
            assert out["age"].between(*employee_truth["age_range_inclusive"]).all()
        elif label == "order":
            assert out["order_ref"].is_unique
            assert np.allclose(out["line_value"], out["units"] * out["unit_cost"], atol=0.051)
            assert (pd.to_datetime(out["placed_on"]) <= pd.to_datetime(out["dispatched_on"]).fillna(pd.Timestamp.max)).all()
        else:
            assert out["policy_ref"].is_unique
            assert out["claim_amount"].ge(out["amount_floor"]).all()
            for field in ("insured_name", "contact_email", "phone_number", "mailing_address"):
                assert result.summary.generated_identifier_counts[field] > 0
            assert result.summary.entity_group_size_counts


def test_two_fixed_seeds_use_real_sdv_and_report_per_column_quality_without_hiding_failures() -> None:
    frame = pd.DataFrame({
        "amount": np.tile(np.array([10.0, 20.0, 30.0, 40.0]), 40),
        "category": np.repeat(["a", "b", "c", "d"], 40),
        "linked_amount": np.tile(np.array([20.0, 40.0, 60.0, 80.0]), 40),
        "record_key": [f"SRC-{index:04d}" for index in range(160)],
    })
    semantics = {
        "amount": ("measure", "non_sensitive", "parametric"),
        "category": ("dimension", "non_sensitive", "categorical_resample"),
        "linked_amount": ("measure", "non_sensitive", "parametric"),
        "record_key": ("direct_identifier", "direct_identifier", "preserve_relationship"),
    }
    results = []
    for seed in (17, 29):
        profile = _profile_with_semantics(frame, semantics)
        manager = ProfileApprovalManager()
        approved = _approve(frame, profile, manager)
        result = SyntheticDataEngine(manager).generate(frame, approved, 113, seed=seed)
        assert result.completion_status == "complete"
        assert len(result.dataframe) == 113
        assert result.summary.seed == seed
        assert set(result.statistical_similarity["column_shapes"]) == {"amount", "category", "linked_amount"}
        assert all("score" in item and "meets_target" in item for item in result.statistical_similarity["column_shapes"].values())
        assert "record_key" not in result.statistical_similarity["evaluated_columns"]
        assert result.statistical_similarity["column_shape_target"] == 0.90
        assert result.statistical_similarity["pair_trend_target"] == 0.85
        results.append(result)
    assert not results[0].dataframe.drop(columns="record_key").equals(results[1].dataframe.drop(columns="record_key"))


def test_explicit_synthesis_policy_excludes_source_free_text_from_training_and_generation() -> None:
    frame = pd.DataFrame({
        "amount": np.arange(1, 41, dtype=float),
        "note": [f"Fictional source narrative {index}" for index in range(40)],
    })
    profile = _profile_with_semantics(frame, {
        "amount": ("measure", "non_sensitive", "parametric"),
        "note": ("free_text", "personal_data", "generate_text"),
    })
    profile.metadata["synthesis_free_text_policy"] = "exclude_source_text"
    assert profile.coverage is not None
    profile.coverage.summary_status = "complete"
    manager = ProfileApprovalManager()
    approved = manager.approve(profile, frame, operation="synthesis")
    engine = SyntheticDataEngine(manager)
    summary = SyntheticGenerationSummary(requested_rows=10, seed=3)

    plans, _rules = engine._plan_columns(frame, approved, summary)
    training, _sdtypes = engine._training_frame(frame, plans, summary)

    assert plans["note"].kind == "all_null"
    assert "note" not in training.columns


def test_csv_numeric_string_conversion_preserves_textual_logical_schema_and_leading_zero_ids() -> None:
    frame = pd.DataFrame({"amount_text": [f"{index}.25" for index in range(1, 41)], "account_code": [f"00{index:03d}" for index in range(40)]})
    semantics = {
        "amount_text": ("measure", "non_sensitive", "parametric"),
        "account_code": ("direct_identifier", "direct_identifier", "preserve_relationship"),
    }
    profile = _profile_with_semantics(frame, semantics)
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager).generate(frame, approved, 25, seed=5)
    assert result.completion_status == "complete"
    assert result.dataframe["amount_text"].map(lambda value: isinstance(value, str)).all()
    assert result.dataframe["account_code"].map(lambda value: isinstance(value, str)).all()
    assert result.dataframe["account_code"].is_unique
    assert not set(frame["account_code"]) & set(result.dataframe["account_code"])
    assert result.summary.column_classes["account_code"] == "direct_identifier"


def test_constant_all_null_small_dataset_and_unsupported_semantics_are_explicit() -> None:
    frame = pd.DataFrame({"amount": [float(i) for i in range(30)], "constant": ["fixed"] * 30, "empty": [None] * 30})
    semantics = {
        "amount": ("measure", "non_sensitive", "parametric"),
        "constant": ("dimension", "non_sensitive", "categorical_resample"),
        "empty": ("other", "non_sensitive", "review_required"),
    }
    profile = _profile_with_semantics(frame, semantics)
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager).generate(frame, approved, 17, seed=3)
    assert result.completion_status == "complete"
    assert result.dataframe["constant"].eq("fixed").all()
    assert result.dataframe["empty"].isna().all()
    assert "constant" in result.summary.excluded_columns
    assert "empty" in result.summary.excluded_columns

    tiny = frame.iloc[:6].copy()
    tiny_profile = _profile_with_semantics(tiny, semantics)
    tiny_manager = ProfileApprovalManager()
    tiny_approved = _approve(tiny, tiny_profile, tiny_manager)
    failed = SyntheticDataEngine(tiny_manager).generate(tiny, tiny_approved, 9, seed=3)
    assert failed.completion_status == "failed"
    assert failed.summary.failure_code == "insufficient_statistical_support"

    invalid_profile = _profile_with_semantics(frame, semantics)
    invalid_profile.columns[0].semantic.validation_status = "conflict"
    invalid_profile.profile_version = profile_version(invalid_profile)
    invalid_manager = ProfileApprovalManager()
    # Conflicting semantics are rejected at approval, before synthesis can run.
    with pytest.raises(ValueError, match="approval-ready"):
        _approve(frame, invalid_profile, invalid_manager)


def test_missingness_similarity_is_per_column_and_text_missingness_is_preserved_in_rate() -> None:
    rows = 80
    frame = pd.DataFrame({
        "value": np.arange(rows, dtype=float),
        "status": ["active" if index % 4 else "inactive" for index in range(rows)],
        "note": [None if index % 5 == 0 else f"EN: Source-only sentence {index}." for index in range(rows)],
    })
    semantics = {
        "value": ("measure", "non_sensitive", "parametric"),
        "status": ("dimension", "non_sensitive", "categorical_resample"),
        "note": ("free_text", "personal_data", "generate_text"),
    }
    profile = _profile_with_semantics(frame, semantics, text_language="en")
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager, gateway_client=MockNarrativeGateway()).generate(frame, approved, 80, seed=11)
    assert result.completion_status == "complete"
    assert set(result.summary.missingness_similarity) == set(frame.columns)
    assert result.summary.missingness_similarity["note"]["absolute_difference"] <= 1 / 80
    assert result.summary.text_cells_missing_by_design == 16
    assert result.summary.text_cells_generated == 64
    assert all("Source-only sentence" not in text for text in result.dataframe["note"].dropna())


@pytest.mark.parametrize("mode", ["missing", "duplicate", "empty", "leak", "bad_language"])
def test_bad_or_incomplete_mock_text_responses_prevent_success(mode: str) -> None:
    frame = pd.DataFrame({"amount": [float(index) for index in range(30)], "note": [f"EN: Original note {index}." for index in range(30)]})
    semantics = {"amount": ("measure", "non_sensitive", "parametric"), "note": ("free_text", "personal_data", "generate_text")}
    profile = _profile_with_semantics(frame, semantics, text_language="en")
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager, gateway_client=MockNarrativeGateway(mode)).generate(frame, approved, 12, seed=7)
    assert result.completion_status == "incomplete"
    assert result.summary.text_cells_unresolved > 0
    assert result.export_authorized is False


def test_no_gateway_for_nonempty_text_fails_completion_without_copying_source_notes() -> None:
    frame = pd.DataFrame({"amount": [float(index) for index in range(30)], "note": [f"EN: Unique private note {index}." for index in range(30)]})
    semantics = {"amount": ("measure", "non_sensitive", "parametric"), "note": ("free_text", "personal_data", "generate_text")}
    profile = _profile_with_semantics(frame, semantics, text_language="en")
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager).generate(frame, approved, 13, seed=7)
    assert result.completion_status == "incomplete"
    assert result.summary.text_cells_generated == 0
    assert result.summary.text_cells_unresolved == 13
    assert result.dataframe["note"].isna().all()
    assert result.export_authorized is False


def test_repeated_entities_are_new_and_consistent_but_source_membership_is_not_reused() -> None:
    frame = pd.DataFrame({
        "client_id": [f"CLIENT-{entity:03d}" for entity in range(30) for _ in range(2)],
        "person_name": ["Same Name" if entity < 20 else f"Person {entity}" for entity in range(30) for _ in range(2)],
        "email": [f"client{entity}@example.com" for entity in range(30) for _ in range(2)],
        "amount": [float(entity * 2 + offset + 10) for entity in range(30) for offset in range(2)],
    })
    semantics = {
        "client_id": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "person_name": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "email": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "amount": ("measure", "non_sensitive", "parametric"),
    }
    profile = _profile_with_semantics(frame, semantics)
    for column in profile.columns[:3]:
        column.semantic.identity_scope = "entity_key"
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager).generate(frame, approved, 60, seed=23)
    out = result.dataframe
    assert result.completion_status == "complete"
    grouped = out.groupby("client_id", dropna=False)
    assert grouped.ngroups == 30
    assert grouped.size().eq(2).all()
    assert grouped["person_name"].nunique().eq(1).all()
    assert grouped["email"].nunique().eq(1).all()
    assert out.loc[0, "person_name"] != out.loc[2, "person_name"]
    assert set(out["person_name"]).isdisjoint(frame["person_name"])
    assert set(out["email"]).isdisjoint(frame["email"])
    assert out["client_id"].nunique() < len(out)


def test_exact_and_near_duplicate_checks_are_reported_without_claiming_privacy() -> None:
    frame = pd.DataFrame({"amount": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0], "kind": ["a", "b"] * 6})
    semantics = {"amount": ("measure", "non_sensitive", "parametric"), "kind": ("dimension", "non_sensitive", "categorical_resample")}
    profile = _profile_with_semantics(frame, semantics)
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager).generate(frame, approved, 50, seed=31)
    assert result.completion_status == "complete"
    assert result.summary.exact_business_record_matches >= 0
    assert result.summary.exact_narrative_matches == 0
    assert result.summary.suspicious_narrative_matches == 0
    assert any("not differentially private" in finding for finding in result.residual_privacy_findings)
    assert result.export_authorized is False


def test_approved_arithmetic_and_conditional_missingness_constraints_are_repaired() -> None:
    rows = 60
    frame = pd.DataFrame({
        "quantity": np.tile(np.arange(1, 6), 12),
        "unit_price": np.tile([5.0, 10.0, 15.0, 20.0, 25.0], 12),
        "total_amount": np.tile([5.0, 20.0, 45.0, 80.0, 125.0], 12),
        "status": ["cancelled" if index % 4 == 0 else "active" for index in range(rows)],
        "dispatch_date": [None if index % 4 == 0 else f"2025-01-{index % 28 + 1:02d}" for index in range(rows)],
    })
    rules = [
        BusinessRuleCandidate(rule_id="total-math", rule_type="arithmetic_dependency", referenced_columns=["total_amount", "quantity", "unit_price"], operator="*", source="user", status="observed_constraint_candidate", applicable_rows=rows, satisfied_rows=rows, observed_support=1.0, validation_status="validated"),
        BusinessRuleCandidate(rule_id="cancel-missing", rule_type="conditional_missingness", referenced_columns=["status", "dispatch_date"], condition_column="status", condition_operator="==", condition_value="cancelled", expected_missing=True, source="user", status="observed_constraint_candidate", applicable_rows=15, satisfied_rows=15, observed_support=1.0, validation_status="validated"),
    ]
    semantics = {
        "quantity": ("measure", "non_sensitive", "parametric"),
        "unit_price": ("measure", "non_sensitive", "parametric"),
        "total_amount": ("measure", "non_sensitive", "preserve_relationship"),
        "status": ("dimension", "non_sensitive", "categorical_resample"),
        "dispatch_date": ("temporal", "non_sensitive", "preserve_relationship"),
    }
    profile = _profile_with_semantics(frame, semantics, business_rules=rules)
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager, ["total-math", "cancel-missing"])
    result = SyntheticDataEngine(manager).generate(frame, approved, 39, seed=47)
    out = result.dataframe
    assert result.completion_status == "complete"
    assert np.allclose(out["total_amount"], out["quantity"] * out["unit_price"], atol=0.051)
    assert out.loc[out["status"].eq("cancelled"), "dispatch_date"].isna().all()
    assert result.summary.constraint_violations == {"total-math": 0, "cancel-missing": 0}


def test_gateway_security_gate_and_export_policy_remain_unchanged() -> None:
    from datasynth.gateway.client import GatewayConfig, GatewayConfigurationError, GatewayClient

    config = GatewayConfig(base_url="http://localhost:8000", api_key="ksgw_test", local_model="local-test", local_only_restrictions_verified=False)
    with pytest.raises(GatewayConfigurationError, match="must be verified"):
        GatewayClient(config)
    frame = pd.DataFrame({"amount": [float(index) for index in range(30)]})
    profile = _profile_with_semantics(frame, {"amount": ("measure", "non_sensitive", "parametric")})
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager)
    result = SyntheticDataEngine(manager).generate(frame, approved, 11, seed=2)
    assert result.export_authorized is False


def test_general_seeded_fixture_preserves_conditional_distributions_and_approved_rules() -> None:
    frame = generate_general_quality_dataset()
    rules = [
        BusinessRuleCandidate(
            rule_id="quality-facility-map", rule_type="functional_dependency",
            referenced_columns=["segment", "facility"], source="user",
            status="observed_constraint_candidate", applicable_rows=len(frame),
            satisfied_rows=len(frame), observed_support=1.0, validation_status="validated",
        ),
        BusinessRuleCandidate(
            rule_id="quality-derived-value", rule_type="arithmetic_dependency",
            referenced_columns=["total_value", "units", "unit_price"], operator="*",
            source="user", status="observed_constraint_candidate", applicable_rows=len(frame),
            satisfied_rows=len(frame), observed_support=1.0, validation_status="validated",
        ),
        BusinessRuleCandidate(
            rule_id="quality-open-missing-date", rule_type="conditional_missingness",
            referenced_columns=["state", "completion_date"], condition_column="state",
            condition_operator="==", condition_value="open", expected_missing=True,
            source="user", status="observed_constraint_candidate", applicable_rows=len(frame),
            satisfied_rows=len(frame), observed_support=1.0, validation_status="validated",
        ),
        BusinessRuleCandidate(
            rule_id="quality-closed-has-date", rule_type="conditional_missingness",
            referenced_columns=["state", "completion_date"], condition_column="state",
            condition_operator="==", condition_value="closed", expected_missing=False,
            source="user", status="observed_constraint_candidate", applicable_rows=len(frame),
            satisfied_rows=len(frame), observed_support=1.0, validation_status="validated",
        ),
    ]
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
    approved = _approve(
        frame,
        profile,
        manager,
        [rule.rule_id for rule in rules],
    )
    result = SyntheticDataEngine(manager).generate(frame, approved, 900, seed=2026)
    output = result.dataframe

    assert result.completion_status == "complete"
    assert result.export_authorized is False
    assert output.shape == (900, len(frame.columns))
    assert frame.equals(generate_general_quality_dataset())
    assert (output.groupby("segment")["facility"].nunique() == 1).all()
    assert np.allclose(
        output["total_value"], output["units"] * output["unit_price"], atol=0.01
    )
    assert output.loc[output["state"].eq("open"), "completion_date"].isna().all()
    assert output.loc[output["state"].eq("closed"), "completion_date"].notna().all()
    assert result.summary.conditional_distributions["segment|monthly_spend"]["updated_rows"] > 0
    assert result.summary.constraint_violations == {
        "quality-facility-map": 0,
        "quality-derived-value": 0,
        "quality-open-missing-date": 0,
        "quality-closed-has-date": 0,
    }
    missingness = result.statistical_similarity["conditional_missingness_dependencies"]
    assert missingness["completion_date_missing|state"]["source_strength"] == pytest.approx(1.0)
    assert missingness["completion_date_missing|state"]["synthetic_strength"] == pytest.approx(1.0)
    source_rows = set(map(tuple, frame.astype(str).to_numpy()))
    assert not any(tuple(row) in source_rows for row in output.astype(str).to_numpy())


def test_conditional_missingness_model_generalizes_probabilistically_and_is_deterministic() -> None:
    from datasynth.discovery.relationships import _cramers_v

    frame = generate_conditional_missingness_dataset()
    original = copy.deepcopy(frame)
    rules = [
        BusinessRuleCandidate(
            rule_id="approved-reference-event-order",
            rule_type="date_ordering",
            referenced_columns=["reference_date", "conditional_date"],
            operator="<=",
            source="user",
            status="observed_constraint_candidate",
            applicable_rows=int(frame[["reference_date", "conditional_date"]].dropna().shape[0]),
            satisfied_rows=int(frame[["reference_date", "conditional_date"]].dropna().shape[0]),
            observed_support=1.0,
            validation_status="validated",
        )
    ]
    semantics = {
        "record_key": ("direct_identifier", "direct_identifier", "preserve_relationship"),
        "cohort": ("dimension", "non_sensitive", "categorical_resample"),
        "secondary_group": ("dimension", "non_sensitive", "categorical_resample"),
        "lifecycle": ("dimension", "non_sensitive", "categorical_resample"),
        "optional_metric": ("measure", "non_sensitive", "parametric"),
        "reference_date": ("temporal", "non_sensitive", "parametric"),
        "conditional_date": ("temporal", "non_sensitive", "preserve_relationship"),
        "dispatch_date": ("temporal", "non_sensitive", "preserve_relationship"),
        "campaign_code": ("dimension", "non_sensitive", "categorical_resample"),
        "independent_score": ("measure", "non_sensitive", "parametric"),
    }
    profile = _profile_with_semantics(frame, semantics, business_rules=rules)
    manager = ProfileApprovalManager()
    approved = _approve(frame, profile, manager, ["approved-reference-event-order"])

    first = SyntheticDataEngine(manager).generate(frame, approved, 1200, seed=2026)
    second = SyntheticDataEngine(manager).generate(frame, approved, 1200, seed=2026)
    output = first.dataframe
    assert first.completion_status == "complete", (first.summary.failure_code, first.validation_results)
    assert second.completion_status == "complete"
    assert output.equals(second.dataframe)
    assert frame.equals(original)
    assert first.export_authorized is False
    assert first.validation_results["conditional_missingness_mask_integrity"]

    model_report = first.summary.conditional_missingness_model
    conditional_targets = {item["target"] for item in model_report["conditional_dependencies"]}
    assert {"optional_metric", "conditional_date"}.intersection(conditional_targets)
    assert any(set(item["targets"]) == {"dispatch_date", "campaign_code"} for item in model_report["joint_dependencies"])
    assert model_report["unsupported_source_category_group_counts"].get("cohort", 0) >= 1
    assert any("Multiple parent candidates" in item for item in model_report["conflicts_and_fallbacks"])
    assert all(item["parent"] != "record_key" for item in model_report["conditional_dependencies"])

    conditional_item = next(item for item in model_report["conditional_dependencies"] if item["target"] == "optional_metric")
    parent = conditional_item["parent"]
    supported_groups = [value for value, count in frame[parent].value_counts().items() if count >= 20]
    for value in supported_groups:
        source_group = frame[parent].eq(value)
        output_group = output[parent].eq(value)
        if int(output_group.sum()) >= 20:
            difference = abs(
                float(frame.loc[source_group, "optional_metric"].isna().mean())
                - float(output.loc[output_group, "optional_metric"].isna().mean())
            )
            assert difference <= 0.05

    source_patterns = pd.crosstab(frame["dispatch_date"].isna(), frame["campaign_code"].isna(), normalize=True)
    output_patterns = pd.crosstab(output["dispatch_date"].isna(), output["campaign_code"].isna(), normalize=True)
    all_patterns = [(False, False), (False, True), (True, False), (True, True)]
    total_variation = 0.5 * sum(
        abs(
            (float(source_patterns.loc[a, b]) if a in source_patterns.index and b in source_patterns.columns else 0.0)
            - (float(output_patterns.loc[a, b]) if a in output_patterns.index and b in output_patterns.columns else 0.0)
        )
        for a, b in all_patterns
    )
    assert total_variation <= 0.05

    source_bins = pd.qcut(frame["independent_score"], 5, duplicates="drop")
    output_bins = pd.qcut(output["independent_score"], 5, duplicates="drop")
    source_independence = _cramers_v(frame["optional_metric"].isna(), source_bins)
    output_independence = _cramers_v(output["optional_metric"].isna(), output_bins)
    assert source_independence is not None and output_independence is not None
    assert output_independence < 0.15

    reference = pd.to_datetime(output["reference_date"], errors="coerce")
    event = pd.to_datetime(output["conditional_date"], errors="coerce")
    assert (event.dropna().reset_index(drop=True) >= reference[event.notna()].reset_index(drop=True)).all()
    assert event.notna().nunique() == 2


def test_datetime_shape_metric_normalizes_mixed_numpy_datetime_units() -> None:
    engine = SyntheticDataEngine(ProfileApprovalManager())
    dates = pd.date_range("2025-01-01", periods=12, freq="7D")
    source = pd.DataFrame({"event_date": dates.to_numpy().astype("datetime64[s]")})
    synthetic = pd.DataFrame({"event_date": dates.to_numpy().astype("datetime64[ns]")})
    plan = _ColumnPlan(
        name="event_date",
        kind="datetime",
        sdtype="datetime",
        original_dtype=str(source["event_date"].dtype),
        strategy="parametric",
    )

    normalized_source = engine._evaluation_frame(source, {"event_date": plan}, ["event_date"])
    normalized_synthetic = engine._evaluation_frame(synthetic, {"event_date": plan}, ["event_date"])
    assert str(normalized_source["event_date"].dtype) == "datetime64[ns]"
    assert str(normalized_synthetic["event_date"].dtype) == "datetime64[ns]"

    measured = engine._measure_similarity(
        source,
        synthetic,
        {"event_date": plan},
        SyntheticGenerationSummary(requested_rows=len(synthetic)),
    )
    assert measured["column_shapes"]["event_date"]["metric"] == "KSComplement"
    assert measured["column_shapes"]["event_date"]["score"] == 1.0
    assert measured["column_shapes"]["event_date"]["meets_target"] is True
