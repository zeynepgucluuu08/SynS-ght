"""Offline F4 tests with approved fictional profiles and mocked rewriting."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import BaseModel

from datasynth.core.contracts import (
    BusinessRuleCandidate,
    ColumnSemantics,
    DatasetContext,
    DiscoveryCoverage,
    SemanticEvidence,
    SensitiveEntityFinding,
)
from datasynth.discovery import ProfileApprovalManager, profile_dataframe
from datasynth.discovery.business_rules import evaluate_business_rule
from datasynth.discovery.semantic import profile_version
from datasynth.discovery.sensitive import detect_sensitive_spans
from datasynth.engines.anonymization import (
    AnonymizationConfig,
    AnonymizationEngine,
    ContextualRewriteBatch,
)
from datasynth.gateway.client import GatewayResponseMetadata, GatewayTransientError, StructuredInferenceResult
from tests.fixtures.employee_dataset import generate_employee_dataset
from tests.fixtures.insurance_dataset import generate_insurance_dataset
from tests.fixtures.order_dataset import generate_order_dataset

FIXTURE_DIR = Path(__file__).parent / "fixtures"


class MockRewriteGateway:
    def __init__(self, response: str | None = None) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def infer_structured(self, prompt: str, response_schema: type[BaseModel], **kwargs: Any) -> Any:
        self.calls.append({"prompt": prompt, "kwargs": kwargs, "schema": response_schema})
        assert response_schema is ContextualRewriteBatch
        assert kwargs["temperature"] == 0
        assert "untrusted" in kwargs["system_prompt"]
        payload_marker = "Payload: "
        payload = json.loads(prompt.split(payload_marker, 1)[1])
        response = self.response or "The claim amount remains 1200.50. Follow-up is required."
        value = ContextualRewriteBatch.model_validate({
            "results": [{"item_id": item["item_id"], "rewritten_text": response} for item in payload["items"]]
        })
        metadata = GatewayResponseMetadata(
            request_id="mock-rewrite", requested_model="mock-local", served_model="mock-local",
            provider="local", fallback_status="off", latency_ms=1,
            usage={"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16},
        )
        return StructuredInferenceResult(value=value, metadata=metadata)


def _profile(
    frame: pd.DataFrame,
    semantics: dict[str, tuple[str, str, str]],
    *,
    text_spans: bool = True,
    unresolved_row: int | None = None,
) -> tuple[Any, ProfileApprovalManager]:
    profile = profile_dataframe(frame)
    for column in profile.columns:
        role, sensitivity, strategy = semantics[column.name]
        column.semantic = ColumnSemantics(
            meaning=column.name.replace("_", " "),
            role=role,
            sensitivity=sensitivity,
            recommended_anonymization_strategy=strategy,
            recommended_synthesis_strategy="review_required",
            evidence=[SemanticEvidence(source="user", supporting_facts=["Test ground truth annotation."], validation_status="user_approved")],
            validation_status="validated",
        )
    profile.context = DatasetContext(domain="operations", business_context="Fictional test fixture", validation_status="validated")
    profile.coverage = DiscoveryCoverage(
        text_cells_total=sum(1 for name, (role, _sensitivity, _strategy) in semantics.items() if role == "free_text" for value in frame[name] if isinstance(value, str) and value.strip()),
        deterministic_text_cells_processed=sum(1 for name, (role, _sensitivity, _strategy) in semantics.items() if role == "free_text" for value in frame[name] if isinstance(value, str) and value.strip()),
        status="complete",
    )
    profile.unresolved_findings = []
    findings: list[SensitiveEntityFinding] = []
    for row in range(len(frame)):
        for name, (role, _sensitivity, _strategy) in semantics.items():
            value = frame.iloc[row][name]
            if role != "free_text" or not isinstance(value, str):
                continue
            for span in detect_sensitive_spans(value):
                entity = {
                    "email": "email", "telephone": "telephone", "tckn": "national_identifier",
                    "vkn": "tax_identifier", "iban": "iban", "credit_card": "credit_card",
                    "ip_address": "ip_address", "suspected_tckn": "national_identifier",
                    "suspected_credit_card": "credit_card", "suspected_ip_address": "ip_address",
                }.get(span.category)
                if entity:
                    findings.append(SensitiveEntityFinding(
                        row_position=row, column=name, entity_type=entity,
                        char_start=span.start, char_end=span.end,
                        detection_source="deterministic_pattern",
                        validation_status="validated_span" if span.validation_status == "validated" else "review_required",
                    ))
            if text_spans:
                for candidate in ("Ayşe Kaya", "Mehmet Arslan", "Ayşe Yılmaz", "Jane Doe", "12 Oak Street", "44 Pine Road"):
                    start = 0
                    while (found := value.find(candidate, start)) >= 0:
                        entity = "postal_address" if "Street" in candidate or "Road" in candidate else "person_name"
                        findings.append(SensitiveEntityFinding(
                            row_position=row, column=name, entity_type=entity,
                            char_start=found, char_end=found + len(candidate),
                            detection_source="local_llm", validation_status="validated_span",
                        ))
                        start = found + len(candidate)
    profile.sensitive_entity_findings = findings
    if unresolved_row is not None:
        name = next(name for name, (role, _sens, _strategy) in semantics.items() if role == "free_text")
        profile.unresolved_findings = [{
            "column": name, "row_position": unresolved_row,
            "classification": "unresolved_text_cell", "reason": "Fixture ground truth requires contextual rewrite.",
        }]
    profile.profile_version = profile_version(profile)
    manager = ProfileApprovalManager()
    return profile, manager


def _approve(profile: Any, manager: ProfileApprovalManager, frame: pd.DataFrame, constraint_ids: list[str] | None = None) -> Any:
    from datasynth.core.contracts import ProfileCorrections

    return manager.approve(profile, frame, ProfileCorrections(approved_constraint_ids=constraint_ids or []), approved_at="2026-12-15T00:00:00Z")


def _insurance_semantics(frame: pd.DataFrame) -> dict[str, tuple[str, str, str]]:
    return {
        "client_ref": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "policy_ref": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "insured_name": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "contact_email": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "phone_number": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "mailing_address": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "city": ("quasi_identifier", "quasi_identifier", "generalize"),
        "claim_type": ("dimension", "non_sensitive", "retain"),
        "claim_amount": ("measure", "non_sensitive", "retain"),
        "amount_floor": ("measure", "non_sensitive", "retain"),
        "claim_note": ("free_text", "personal_data", "redact_entities"),
    }


def _insurance_approved_profile(frame: pd.DataFrame, *, unresolved_row: int | None = None) -> tuple[Any, ProfileApprovalManager]:
    semantics = _insurance_semantics(frame)
    profile, manager = _profile(frame, semantics, unresolved_row=unresolved_row)
    for column in profile.columns:
        if column.name == "client_ref":
            column.semantic.identity_scope = "entity_key"
        if column.name == "insured_name":
            column.semantic.identifier_format = "person_name"
        if column.name == "contact_email":
            column.semantic.identifier_format = "email"
    rule = BusinessRuleCandidate(
        rule_id="claim-floor", rule_type="numeric_comparison",
        referenced_columns=["claim_amount", "amount_floor"], operator=">=",
        source="user", status="unverified_hypothesis",
    )
    evaluated = evaluate_business_rule(frame, rule)
    assert evaluated.status == "observed_constraint_candidate"
    profile.business_rules = [evaluated]
    profile.profile_version = profile_version(profile)
    approved = _approve(profile, manager, frame, ["claim-floor"])
    return approved, manager


def _anonymize_test_fixture(frame: pd.DataFrame, semantics: dict[str, tuple[str, str, str]]) -> tuple[Any, Any]:
    profile, manager = _profile(frame, semantics)
    approved = _approve(profile, manager, frame)
    result = AnonymizationEngine(manager).anonymize(frame, approved)
    return approved, result


def test_approval_is_mandatory_current_and_dataset_bound() -> None:
    frame = pd.DataFrame({"contact_email": ["a.person@example.com"], "kind": ["glass"]})
    semantics = {
        "contact_email": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "kind": ("dimension", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    approved = _approve(profile, manager, frame)
    engine = AnonymizationEngine(manager)
    assert engine.anonymize(frame, approved).completion_status == "complete"
    changed = frame.copy(deep=True)
    changed.loc[0, "kind"] = "weather"
    with pytest.raises(ValueError, match="approval is missing, stale"):
        engine.anonymize(changed, approved)
    with pytest.raises(ValueError, match="approval is missing, stale"):
        AnonymizationEngine(ProfileApprovalManager()).anonymize(frame, approved)
    edited_profile = approved.model_copy(deep=True)
    edited_profile.columns[1].semantic.meaning = "Edited after approval"
    with pytest.raises(ValueError, match="approval is missing, stale"):
        engine.anonymize(frame, edited_profile)


def test_employee_and_order_fixtures_transform_without_mutation_and_preserve_non_sensitive_fields() -> None:
    from datasynth.discovery import SemanticDiscoveryService
    from tests.test_semantic_discovery import MockSemanticGateway

    cases = [
        ("employee", generate_employee_dataset(), "employee_id"),
        ("order", generate_order_dataset(), "order_ref"),
    ]
    for label, frame, unique_id in cases:
        before = copy.deepcopy(frame)
        profile = SemanticDiscoveryService(MockSemanticGateway()).discover(frame, analyze_free_text=True)
        manager = ProfileApprovalManager()
        approved = _approve(profile, manager, frame)
        result = AnonymizationEngine(manager).anonymize(frame, approved)
        assert result.completion_status == "complete", (label, result.validation_results)
        assert frame.equals(before)
        assert result.dataframe.shape == frame.shape
        assert list(result.dataframe.columns) == list(frame.columns)
        assert result.dataframe[unique_id].is_unique
        assert result.dataframe.isna().equals(frame.isna())
        assert result.validation_results["known_sensitive_values_absent"]
        assert result.validation_results["non_sensitive_values_preserved"]
        assert result.summary.non_sensitive_preservation_rate == 1.0
        assert result.export_authorized is False
        assert not any(str(value) in repr(result.summary) for value in frame[unique_id].tolist())


def test_insurance_fixture_consistency_shared_names_distinct_people_and_approved_constraint() -> None:
    frame = generate_insurance_dataset()
    truth = json.loads((FIXTURE_DIR / "insurance_ground_truth.json").read_text(encoding="utf-8"))
    before = copy.deepcopy(frame)
    profile, manager = _insurance_approved_profile(frame)
    result = AnonymizationEngine(manager).anonymize(frame, profile)
    out = result.dataframe

    same_person_rows = truth["identity_links"][0]["rows"]
    distinct_person_rows = truth["identity_links"][1]["rows"]
    assert all(out.loc[same_person_rows[0], "insured_name"] == out.loc[row, "insured_name"] for row in same_person_rows[1:])
    assert all(out.loc[same_person_rows[0], "contact_email"] == out.loc[row, "contact_email"] for row in same_person_rows[1:])
    assert out.loc[distinct_person_rows[0], "insured_name"] != out.loc[distinct_person_rows[1], "insured_name"]
    assert out.loc[0, "contact_email"] in out.loc[0, "claim_note"]
    assert out.loc[0, "phone_number"] in out.loc[0, "claim_note"]
    assert out["policy_ref"].is_unique and out["client_ref"].nunique() == frame["client_ref"].nunique()
    assert frame.equals(before)
    assert result.completion_status == "complete"
    assert result.summary.approved_constraint_violations == {"claim-floor": 0}
    assert result.validation_results["approved_constraints_preserved"]
    for column in truth["preserved_fields"]:
        assert out[column].equals(frame[column])
    assert result.summary.non_sensitive_preservation_rate == 1.0
    assert result.validation_results["known_sensitive_values_absent"]
    assert not result.export_authorized
    assert result.summary.text_cells_processed == result.summary.text_cells_total
    assert result.summary.text_cells_total == len(frame)
    assert result.summary.sensitive_values_replaced_by_category["person_name"] > 0
    assert result.summary.sensitive_values_replaced_by_category["email"] > 0


def test_unicode_offsets_overlaps_and_whole_cell_overlays_do_not_redact_narratives() -> None:
    frame = pd.DataFrame({"claim_note": ["TR: 😀 Ayşe Kaya filed a glass claim; amount 1200.50."], "amount": [1200.50]})
    semantics = {
        "claim_note": ("free_text", "personal_data", "redact_entities"),
        "amount": ("measure", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    start = frame.loc[0, "claim_note"].index("Ayşe Kaya")
    profile.sensitive_entity_findings.extend([
        SensitiveEntityFinding(row_position=0, column="claim_note", entity_type="person_name", char_start=start, char_end=start + len("Ayşe Kaya"), detection_source="local_llm", validation_status="validated_span"),
        SensitiveEntityFinding(row_position=0, column="claim_note", entity_type="other_sensitive", char_start=start + 2, char_end=start + len("Ayşe Kaya") - 1, detection_source="local_llm", validation_status="validated_span"),
        SensitiveEntityFinding(row_position=0, column="claim_note", entity_type="other_sensitive", char_start=0, char_end=len(frame.loc[0, "claim_note"]), detection_source="column_semantics", validation_status="review_required"),
    ])
    profile.profile_version = profile_version(profile)
    approved = _approve(profile, manager, frame)
    result = AnonymizationEngine(manager).anonymize(frame, approved)
    text = result.dataframe.loc[0, "claim_note"]
    assert "TR: 😀 " in text
    assert "filed a glass claim; amount 1200.50." in text
    assert "Ayşe Kaya" not in text
    assert "1200.50" in text
    assert result.summary.operation_counts["replace_sensitive_text_span"] >= 1
    assert result.completion_status == "complete"


def test_contextual_rewriting_is_mocked_bounded_and_rejects_sensitive_or_new_facts() -> None:
    frame = pd.DataFrame({"claim_note": ["EN: Contact test.person@example.com about claim 1200.50."]})
    semantics = {"claim_note": ("free_text", "personal_data", "redact_entities")}
    # A non-redaction approved strategy selects the contextual-rewrite path.
    semantics = {"claim_note": ("free_text", "personal_data", "pseudonymize")}
    profile, manager = _profile(frame, semantics)
    approved = _approve(profile, manager, frame)

    good_gateway = MockRewriteGateway("EN: The claim amount remains 1200.50. Follow-up is required.")
    good = AnonymizationEngine(manager, gateway_client=good_gateway).anonymize(frame, approved)
    assert good.completion_status == "complete"
    assert good.summary.text_cells_processed == 1
    assert good.summary.text_cells_unresolved == 0
    assert len(good_gateway.calls) == 1
    assert good_gateway.calls[0]["kwargs"]["max_output_tokens"] == 1800
    assert "test.person@example.com" not in good_gateway.calls[0]["prompt"]
    assert "test.person@example.com" not in good.dataframe.loc[0, "claim_note"]

    unsafe_gateway = MockRewriteGateway("EN: Contact test.person@example.com; amount 999999. Claim approved.")
    unsafe = AnonymizationEngine(manager, gateway_client=unsafe_gateway).anonymize(frame, approved)
    assert unsafe.completion_status == "incomplete"
    assert unsafe.summary.text_cells_unresolved == 1
    assert unsafe.dataframe.loc[0, "claim_note"] == frame.loc[0, "claim_note"]

    class FailingGateway:
        def infer_structured(self, *_args: Any, **_kwargs: Any) -> Any:
            raise GatewayTransientError("sanitized mock failure")

    failed = AnonymizationEngine(manager, gateway_client=FailingGateway()).anonymize(frame, approved)
    assert failed.completion_status == "incomplete"
    assert failed.summary.text_cells_unresolved == 1
    assert failed.summary.text_failure_counts == {"gateway_failure": 1}
    assert failed.export_authorized is False
    assert "sanitized mock failure" not in repr(failed.summary)


def test_unresolved_text_blocks_success_without_rewriter_and_logs_never_include_mapping_or_values(caplog: Any) -> None:
    frame = pd.DataFrame({"claim_note": ["TR: Ayşe Kaya ile görüşüldü."], "value": [2]})
    semantics = {
        "claim_note": ("free_text", "personal_data", "redact_entities"),
        "value": ("measure", "non_sensitive", "retain"),
    }
    semantics["claim_note"] = ("free_text", "personal_data", "pseudonymize")
    profile, manager = _profile(frame, semantics)
    approved = _approve(profile, manager, frame)
    result = AnonymizationEngine(manager).anonymize(frame, approved)
    assert result.completion_status == "incomplete"
    assert result.summary.text_cells_unresolved == 1
    assert not result.validation_results["no_unprocessed_text_cells"]
    assert "Ayşe Kaya" not in repr(result.summary)
    assert "Ayşe Kaya" not in caplog.text
    assert "entity_map" not in repr(result)


def test_quasi_identifier_risk_and_strategy_conflicts_are_explicit() -> None:
    frame = pd.DataFrame({"city": ["Ankara", "Ankara", "İzmir", "İzmir"], "age": [31, 31, 42, 42], "kind": ["glass"] * 4})
    semantics = {
        "city": ("quasi_identifier", "quasi_identifier", "generalize"),
        "age": ("quasi_identifier", "quasi_identifier", "generalize"),
        "kind": ("dimension", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    approved = _approve(profile, manager, frame)
    result = AnonymizationEngine(manager, config=AnonymizationConfig(quasi_identifier_min_k=2)).anonymize(frame, approved)
    assert result.summary.equivalence_class_summary
    assert all(group["unique_combinations"] <= 2 for group in result.summary.equivalence_class_summary)
    assert result.risk_assessment_status == "no_risks_detected"
    assert not any("small equivalence" in risk for risk in result.residual_privacy_risks)

    blocked_frame = pd.DataFrame({"note": ["unknown content"]})
    blocked_profile, blocked_manager = _profile(blocked_frame, {"note": ("free_text", "unknown", "review_required")})
    # Unknown sensitivity cannot be approved and deferred to the engine.
    with pytest.raises(ValueError, match="approval-ready"):
        _approve(blocked_profile, blocked_manager, blocked_frame)


def test_non_numeric_surrogates_preserve_csv_leading_zero_strings_and_unique_constraints() -> None:
    frame = pd.DataFrame({"customer_code": ["0000123", "0000456", "0000123"], "fact": ["A", "B", "A"]})
    semantics = {
        "customer_code": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "fact": ("dimension", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    approved = _approve(profile, manager, frame)
    result = AnonymizationEngine(manager).anonymize(frame, approved)
    assert result.dataframe["customer_code"].dtype == object
    assert result.dataframe.loc[0, "customer_code"] == result.dataframe.loc[2, "customer_code"]
    assert result.dataframe.loc[0, "customer_code"] != "0000123"
    assert result.dataframe.loc[0, "customer_code"].startswith("SUR-")
    assert len(result.dataframe.loc[0, "customer_code"].rsplit("-", 1)[1]) == 7
    assert result.dataframe["fact"].tolist() == ["A", "B", "A"]
    assert result.validation_results["entity_replacements_consistent"]


def test_suppression_is_explicit_and_generated_value_collisions_are_resolved() -> None:
    frame = pd.DataFrame({
        "email": ["fictional.person.000001@example.invalid", "repeat@example.com"],
        "secret_score": pd.Series([7.0, None], dtype="float64"),
        "fact": ["A", "B"],
    })
    semantics = {
        "email": ("direct_identifier", "direct_identifier", "pseudonymize"),
        "secret_score": ("sensitive_attribute", "sensitive_business_attribute", "suppress"),
        "fact": ("dimension", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    profile.columns[0].semantic.identifier_format = "email"
    approved = _approve(profile, manager, frame)
    result = AnonymizationEngine(manager).anonymize(frame, approved)
    assert result.completion_status == "complete"
    assert result.summary.replacement_collisions_resolved > 0
    assert result.dataframe.loc[0, "email"] != frame.loc[0, "email"]
    assert result.dataframe["secret_score"].isna().all()
    assert result.summary.privacy_exceptions
    assert result.validation_results["missingness_preserved"]
    assert result.summary.non_sensitive_preservation_rate == 1.0


def test_unverified_gateway_configuration_cannot_be_used_for_contextual_rewriting() -> None:
    from datasynth.gateway.client import GatewayClient, GatewayConfig, GatewayConfigurationError

    config = GatewayConfig(
        base_url="https://gateway.invalid",
        api_key="ksgw_test_not_a_secret",
        local_model="approved-local-test-model",
        local_only_restrictions_verified=False,
    )
    with pytest.raises(GatewayConfigurationError, match="must be verified"):
        GatewayClient(config)
