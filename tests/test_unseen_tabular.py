"""Offline acceptance: new schemas, approved measurements and fail-closed delivery."""

import json
from typing import Any

import pandas as pd
import pytest

from datasynth.core.contracts import BusinessRuleCandidate, ColumnSemanticCorrection, FidelityTarget, ProfileCorrections
from datasynth.discovery import ProfileApprovalManager, SemanticDiscoveryService, profile_dataframe
from datasynth.discovery.business_rules import evaluate_business_rule
from datasynth.engines.anonymization import AnonymizationEngine
from datasynth.engines.synthesis import SyntheticDataEngine, SyntheticNarrativeBatch
from datasynth.evaluation import EvaluationPolicy, QualityAndPrivacyEvaluator
from tests.fixtures.unseen_tabular_datasets import banking, energy
from tests.test_semantic_discovery import MockSemanticGateway

BANK_ROLES = ("entity_key", "row_key", "measure", "dimension", "dimension", "measure")
ENERGY_ROLES = ("entity_key", "dimension", "measure", "measure", "measure", "free_text")


def approved(frame, roles, operation, *, targets=(), rules=(), text_policy="exclude_source_text"):
    profile = SemanticDiscoveryService(MockSemanticGateway()).discover(frame, analyze_free_text=(operation == "anonymization"))
    profile.metadata["synthesis_free_text_policy"] = text_policy
    profile.business_rules = list(rules)
    corrections = []
    for name, role in zip(frame.columns, roles, strict=True):
        identity = role in {"row_key", "entity_key"}
        corrections.append(ColumnSemanticCorrection(
            column=name, role="direct_identifier" if identity else role,
            identity_scope=role if identity else "attribute",
            sensitivity="direct_identifier" if identity else "personal_data" if role == "free_text" else "sensitive_business_attribute" if name == "borç_durumu" else "non_sensitive",
            recommended_anonymization_strategy="pseudonymize" if identity else "suppress" if role == "free_text" else "retain",
            recommended_synthesis_strategy="exclude" if identity or role == "free_text" else "categorical_resample" if role == "dimension" else "parametric",
        ))
    manager = ProfileApprovalManager()
    return manager, manager.approve(profile, frame, ProfileCorrections(
        column_corrections=corrections, approved_constraint_ids=[rule.rule_id for rule in rules],
        fidelity_targets=list(targets) if operation == "synthesis" else None,
    ), operation=operation)


def bank_targets(names):
    return [
        FidelityTarget(target_id="mean", kind="numeric_mean", value_column=names[2], target_value=45, tolerance=0.5),
        FidelityTarget(target_id="ownership", kind="conditional_category_rate", value_column=names[3], category_value="ev_sahibi",
                       condition_column=names[2], condition_operator=">", condition_value=40, target_value=0.65, tolerance=0.03),
    ]


def test_fictional_banking_at_100x_and_approved_row_retention():
    source = banking()
    manager, profile = approved(source, BANK_ROLES, "synthesis", targets=bank_targets(source.columns))

    class AuditedEngine(SyntheticDataEngine):
        def _fit_sample(self, *args, **kwargs):
            sampled, timings = super()._fit_sample(*args, **kwargs)
            self.raw_backend_sample = sampled.copy(deep=True)
            return sampled, timings

        def _privacy_checks(self, source, profile, output, plans, summary):
            columns = ["konut", "borç_durumu", "işlem_tutarı"]
            raw_output = self._restore_schema(source, plans, self.raw_backend_sample, len(output))
            source_keys = {self._record_key(row, columns) for _, row in source.iterrows()}
            self.raw_backend_match_count = sum(self._record_key(row, columns) in source_keys for _, row in raw_output.iterrows())
            self.audit_columns = [name for name, plan in plans.items()
                                  if plan.kind in {"numeric", "discrete_numeric", "categorical", "datetime", "boolean", "derived"}
                                  and source[name].nunique(dropna=True) > 1]
            return super()._privacy_checks(source, profile, output, plans, summary)

    engine = AuditedEngine(manager)
    result = engine.generate(source, profile, 10_000, seed=39)
    assert result.completion_status == "complete", (result.summary.failure_code, result.validation_results)
    assert len(result.dataframe) == 10_000
    mean, rate = result.summary.fidelity_targets
    assert mean["source"]["value"] == 45 and mean["source"]["denominator"] == 100
    assert mean["output"]["denominator"] == 10_000
    assert rate["source"]["value"] == pytest.approx(0.65)
    assert rate["source"]["denominator"] == 80
    assert rate["output"]["denominator"] == int(result.dataframe["yaş"].gt(40).sum()) > 80
    assert mean["status"] == rate["status"] == "met"
    assert result.dataframe.groupby("müşteri_kodu").size().eq(2).all()
    assert result.dataframe["işlem_kodu"].is_unique
    business_columns = ["konut", "borç_durumu", "işlem_tutarı"]
    source_keys = {SyntheticDataEngine._record_key(row, business_columns) for _, row in source.iterrows()}
    output_keys = [SyntheticDataEngine._record_key(row, business_columns) for _, row in result.dataframe.iterrows()]
    partial_match_count = sum(key in source_keys for key in output_keys)
    full_source_keys = {SyntheticDataEngine._record_key(row, engine.audit_columns) for _, row in source.iterrows()}
    full_output_keys = [SyntheticDataEngine._record_key(row, engine.audit_columns) for _, row in result.dataframe.iterrows()]
    assert partial_match_count == 6  # Same three-column business slice; not a full-record identity match.
    assert sum(key in full_source_keys for key in full_output_keys) == result.summary.exact_business_record_matches == 0
    assert engine.raw_backend_match_count == 5
    assert engine.audit_columns == ["yaş", "konut", "borç_durumu", "işlem_tutarı"]
    assert not result.export_authorized  # Holdout and policy evaluation still required for delivery.


def test_fictional_banking_anonymization_preserves_approved_row_attributes_and_entity_links():
    source = banking()
    manager, profile = approved(source, BANK_ROLES, "anonymization")
    masked = AnonymizationEngine(manager).anonymize(source, profile)
    assert masked.completion_status == "complete"
    assert masked.validation_results["retained_values_preserved"]
    pd.testing.assert_series_equal(masked.dataframe["borç_durumu"], source["borç_durumu"])
    entity_pseudonyms = masked.dataframe.groupby(source["müşteri_kodu"])["müşteri_kodu"]
    assert entity_pseudonyms.nunique().eq(1).all()
    assert entity_pseudonyms.first().nunique() == source["müşteri_kodu"].nunique()
    assert set(masked.dataframe["müşteri_kodu"]).isdisjoint(source["müşteri_kodu"])
    assert masked.risk_assessment_status == "risks_found"


def test_turkish_english_and_neutral_headers_preserve_structural_evidence_and_identity_behavior():
    bank = banking()
    original_headers = list(bank.columns)
    aliases = [original_headers, ["account_id", "order_ref", "age", "housing", "debt_status", "amount"], list("ABCDEF")]
    local = profile_dataframe(bank)
    reference_anon = None
    reference_ids = None
    for headers in aliases:
        frame = bank.set_axis(headers, axis=1)
        discovered = profile_dataframe(frame)
        assert [c.measured for c in discovered.columns] == [c.measured for c in local.columns]
        mapping = dict(zip(headers, original_headers, strict=True))
        def evidence(profile, names):
            return [(tuple(names[name] for name in item.columns), item.kind, item.sample_size, item.strength) for item in profile.relationships]
        assert evidence(discovered, mapping) == evidence(local, dict(zip(original_headers, original_headers, strict=True)))
        manager, profile = approved(frame, BANK_ROLES, "anonymization")
        masked = AnonymizationEngine(manager).anonymize(frame, profile)
        assert masked.completion_status == "complete"
        manager, profile = approved(frame, BANK_ROLES, "synthesis")
        synthetic = SyntheticDataEngine(manager).generate(frame, profile, 180, seed=22)
        assert synthetic.completion_status == "complete", synthetic.validation_results
        ids = synthetic.dataframe[headers[:2]].rename(columns=mapping)
        original_schema = masked.dataframe.rename(columns=mapping)
        if reference_anon is not None:
            pd.testing.assert_frame_equal(original_schema, reference_anon)
            pd.testing.assert_frame_equal(ids, reference_ids)
        reference_anon, reference_ids = original_schema, ids


def energy_rule(frame):
    return evaluate_business_rule(frame, BusinessRuleCandidate(
        rule_id="yield-bound", rule_type="numeric_comparison", referenced_columns=["gross_yield", "net_yield"],
        operator=">=", source="user", status="unverified_hypothesis",
    ))


class NarrativeGateway:
    def __init__(self, mode="valid", source_note=""):
        self.mode = mode
        self.source_note = source_note
        self.calls: list[str] = []

    def infer_structured(self, prompt, schema, **_: Any):
        assert schema is SyntheticNarrativeBatch
        self.calls.append(prompt)
        items = json.loads(prompt.split("Payload: ", 1)[1])["items"]
        responses = []
        for item in items:
            terrain = item["attributes"]["terrain"]
            variant = "inland" if terrain == "offshore" else "offshore"
            response = f"Synthetic output shows {terrain} conditions."
            if self.mode == "pii":
                response = f"{response} Contact fake-person@example.test."
            elif self.mode == "contradiction":
                response = f"{response} Location was {variant}."
            elif self.mode == "copied":
                response = self.source_note
            responses.append({"synthetic_row_id": item["synthetic_row_id"], "text": response})
        return schema(results=responses)


def test_unseen_energy_schema_for_anonymization_and_synthesis():
    source = energy()
    rule = energy_rule(source)
    manager, profile = approved(source, ENERGY_ROLES, "anonymization", rules=[rule])
    masked = AnonymizationEngine(manager).anonymize(source, profile)
    assert masked.completion_status == "complete", masked.validation_results
    assert masked.dataframe["observations"].eq("[SUPPRESSED]").all()
    assert masked.summary.hard_rule_checks[rule.rule_id]["passed"]
    pd.testing.assert_series_equal(masked.dataframe["telemetry"], source["telemetry"])
    gateway = NarrativeGateway()
    manager, profile = approved(source, ENERGY_ROLES, "synthesis", rules=[rule])
    excluded = SyntheticDataEngine(manager, gateway_client=gateway).generate(source, profile, 60, seed=12)
    assert excluded.completion_status == "complete", excluded.validation_results
    assert excluded.dataframe["observations"].isna().all() and not gateway.calls
    assert "observations" not in excluded.summary.training_columns
    assert excluded.summary.hard_rule_checks[rule.rule_id]["output_evaluated"] == 60
    assert 0 < excluded.dataframe["telemetry"].isna().sum() < 60
    assert excluded.dataframe.groupby("array_token").size().eq(3).all()


@pytest.mark.parametrize("mode,reason", [("valid", None), ("pii", "sensitive_content"),
    ("contradiction", "row_consistency"), ("copied", "source_text_match")])
def test_controlled_fresh_text_and_distinct_failure_reasons(mode, reason):
    source = energy()
    manager, profile = approved(source, ENERGY_ROLES, "synthesis", text_policy="generate_new_text")
    gateway = NarrativeGateway(mode, source["observations"].iloc[0])
    result = SyntheticDataEngine(manager, gateway_client=gateway).generate(source, profile, 20, seed=20)
    assert "observations" not in result.summary.training_columns
    assert "terrain" in result.summary.training_columns
    assert gateway.calls and all("Fictional maintenance" not in call and "array_token" not in call and "FICT-ARRAY" not in call for call in gateway.calls)
    if reason:
        assert result.summary.text_failure_counts[reason] == 20
        assert result.dataframe["observations"].isna().all()
        assert result.completion_status == "incomplete"
        evaluator = QualityAndPrivacyEvaluator()
        decision = evaluator.evaluate(source, result, profile, "synthesis", EvaluationPolicy(require_nearest_neighbor=False, security_prerequisites_satisfied=True))
        assert decision.release_decision.state == "BLOCKED"
    else:
        assert result.completion_status == "complete", result.summary.text_failure_counts
        assert result.summary.text_cells_generated == 20


def test_unmeasurable_target_missed_target_and_violated_rule_are_separate():
    source = energy()
    rule = energy_rule(source)
    targets = [
        FidelityTarget(target_id="no-support", kind="conditional_category_rate", value_column="terrain", category_value="offshore",
                       condition_column="gross_yield", condition_operator=">", condition_value=100_000, target_value=1, tolerance=0),
        FidelityTarget(target_id="impossible-mean", kind="numeric_mean", value_column="gross_yield", target_value=10_000, tolerance=0),
    ]

    class ViolatingEngine(SyntheticDataEngine):
        def _repair_constraints(self, source, output, profile, rules, plans, summary):
            output["net_yield"] = output["gross_yield"] + 100
            return {}

    manager, profile = approved(source, ENERGY_ROLES, "synthesis", targets=targets, rules=[rule])
    result = ViolatingEngine(manager).generate(source, profile, 60, seed=20)
    no_support, impossible = result.summary.fidelity_targets
    assert no_support["status"] == "unmeasurable"
    assert no_support["source"]["denominator"] == no_support["output"]["denominator"] == 0
    assert impossible["status"] == "missed"
    assert result.summary.hard_rule_checks[rule.rule_id]["output_violations"] == 60
    assert result.completion_status == "failed"
    decision = QualityAndPrivacyEvaluator().evaluate(source, result, profile, "synthesis", EvaluationPolicy(require_nearest_neighbor=False, security_prerequisites_satisfied=True))
    assert not decision.quality_report.mandatory_checks["approved_hard_constraints"]["passed"]
    assert not decision.quality_report.mandatory_checks["approved_fidelity_targets"]["passed"]
    assert decision.release_decision.state == "BLOCKED"


def test_wrong_semantics_and_unsupported_identity_evidence_prevent_approval():
    source = pd.DataFrame({"neutral": ["mock@example.test", "demo@example.test"], "value": [2.0, 3.0]})
    profile = SemanticDiscoveryService(MockSemanticGateway()).discover(source)
    manager = ProfileApprovalManager()
    profile.metadata["synthesis_free_text_policy"] = "exclude_source_text"
    with pytest.raises(ValueError, match="approval-ready"):
        manager.approve(profile, source, ProfileCorrections(column_corrections=[ColumnSemanticCorrection(
            column="neutral", role="dimension", sensitivity="non_sensitive", identity_scope="attribute",
        )]), operation="synthesis")
    with pytest.raises(ValueError, match="entity key"):
        manager.approve(profile, source, ProfileCorrections(column_corrections=[ColumnSemanticCorrection(
            column="neutral", role="direct_identifier", sensitivity="direct_identifier", identity_scope="entity_key",
        )]), operation="synthesis")
