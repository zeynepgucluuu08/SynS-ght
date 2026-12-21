from __future__ import annotations

import pandas as pd

from datasynth.core.contracts import BusinessRuleCandidate, ColumnSemantics, ProfileCorrections
from datasynth.discovery import profile_dataframe
from datasynth.discovery.business_rules import evaluate_business_rule
from datasynth.discovery.rule_preflight import analyze_rule_transform_compatibility, rule_direction
from datasynth.discovery.semantic import ProfileApprovalError, SemanticDiscoveryService
from datasynth.engines.anonymization import AnonymizationEngine
from tests.test_anonymization import _profile
from tests.fixtures.generic_tabular_dataset import generate_generic_tabular_dataset


def test_numeric_text_generalization_preserves_string_schema_missingness_and_zero_padding() -> None:
    frame = generate_generic_tabular_dataset()
    semantics = {
        "reference_code": ("key", "non_sensitive", "retain"),
        "numeric_measure": ("measure", "non_sensitive", "generalize"),
        "group_label": ("dimension", "non_sensitive", "retain"),
        "comparison_value": ("measure", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    profile.columns[0].semantic.identity_scope = "row_key"
    profile.coverage.summary_status = "complete"
    approved = manager.approve(profile, frame, operation="anonymization")

    result = AnonymizationEngine(manager).anonymize(frame, approved)

    assert result.completion_status == "complete"
    assert result.dataframe["numeric_measure"].dropna().tolist() == ["10.00", "20.00", "30.00", "40.00", "50.00"]
    assert result.dataframe["reference_code"].tolist() == frame["reference_code"].tolist()
    assert result.dataframe.dtypes.equals(frame.dtypes)
    assert result.dataframe["numeric_measure"].isna().equals(frame["numeric_measure"].isna())


def test_malformed_numeric_text_is_counted_and_blocks_completion_without_echoing_value() -> None:
    frame = generate_generic_tabular_dataset()
    frame.loc[1, "numeric_measure"] = "not-a-number-secret-marker"
    semantics = {
        "reference_code": ("key", "non_sensitive", "retain"),
        "numeric_measure": ("measure", "non_sensitive", "generalize"),
        "group_label": ("dimension", "non_sensitive", "retain"),
        "comparison_value": ("measure", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    profile.columns[0].semantic.identity_scope = "row_key"
    profile.columns[1].inferred["data_type"] = "numeric"
    profile.coverage.summary_status = "complete"
    approved = manager.approve(profile, frame, operation="anonymization")

    result = AnonymizationEngine(manager).anonymize(frame, approved)

    assert result.completion_status == "incomplete"
    assert result.summary.generalization_failures == {"numeric_measure": 1}
    assert pd.isna(result.dataframe.loc[1, "numeric_measure"])
    assert "not-a-number-secret-marker" not in repr(result.summary)
    assert not result.validation_results["generalization_values_valid"]


def test_low_cardinality_dimensions_default_to_attribute_scope() -> None:
    profile = SemanticDiscoveryService.deterministic_profile(generate_generic_tabular_dataset())
    dimension = next(column for column in profile.columns if column.name == "group_label")

    assert dimension.semantic is not None
    assert dimension.semantic.role == "dimension"
    assert dimension.semantic.identity_scope == "attribute"


def test_preflight_blocks_hard_rule_on_explicit_entity_key_and_reports_directions_separately() -> None:
    frame = generate_generic_tabular_dataset()
    profile = profile_dataframe(frame)
    for column in profile.columns:
        role = "dimension" if column.name == "group_label" else "measure"
        column.semantic = ColumnSemantics(
            meaning=column.name,
            role=role,
            identity_scope="entity_key" if column.name == "group_label" else "attribute",
            sensitivity="non_sensitive",
            recommended_anonymization_strategy="retain",
            recommended_synthesis_strategy="categorical_resample" if role == "dimension" else "parametric",
            validation_status="validated",
        )
    rule_forward = BusinessRuleCandidate(
        rule_id="forward", rule_type="numeric_comparison",
        referenced_columns=["numeric_measure", "group_label"], operator=">=",
        source="user", status="user_approved_hard_constraint",
    )
    rule_reverse = rule_forward.model_copy(update={
        "rule_id": "reverse", "referenced_columns": ["group_label", "numeric_measure"], "operator": "<=",
    })
    profile.business_rules = [rule_forward, rule_reverse]

    issues = analyze_rule_transform_compatibility(
        profile, "synthesis", approved_rule_ids={"forward", "reverse"},
        text_policy="exclude_source_text",
    )
    corrected = analyze_rule_transform_compatibility(
        profile, "synthesis", approved_rule_ids={"forward", "reverse"},
        column_decisions={"group_label": {"role": "dimension", "identity_scope": "attribute"}},
        text_policy="exclude_source_text",
    )

    assert [issue["rule_id"] for issue in issues if issue["severity"] == "error"] == ["forward", "reverse"]
    assert all("group_label" in issue["excluded_columns"] for issue in issues if issue["severity"] == "error")
    assert not [issue for issue in corrected if issue["severity"] == "error"]
    assert rule_direction(rule_forward) == "numeric_measure >= group_label"
    assert rule_direction(rule_reverse) == "group_label <= numeric_measure"


def test_reapproval_can_remove_a_previously_selected_hard_rule() -> None:
    frame = pd.concat([generate_generic_tabular_dataset()] * 2, ignore_index=True)
    semantics = {
        "reference_code": ("key", "non_sensitive", "retain"),
        "numeric_measure": ("measure", "non_sensitive", "retain"),
        "group_label": ("dimension", "non_sensitive", "retain"),
        "comparison_value": ("measure", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    rule = evaluate_business_rule(frame, BusinessRuleCandidate(
        rule_id="comparison", rule_type="numeric_comparison",
        referenced_columns=["numeric_measure", "comparison_value"], operator=">=",
        source="user", status="unverified_hypothesis",
    ))
    assert rule.status == "observed_constraint_candidate"
    profile.business_rules = [rule]

    approved = manager.approve(
        profile, frame, ProfileCorrections(approved_constraint_ids=[rule.rule_id]),
    )
    edited = manager.approve(
        approved, frame, ProfileCorrections(approved_constraint_ids=[]),
    )

    assert edited.approval is not None
    assert edited.approval.approved_constraint_ids == []
    assert edited.business_rules[0].status == "observed_constraint_candidate"


def test_approval_rejects_selected_hard_rule_conflicting_with_synthesis_exclusion() -> None:
    frame = pd.concat([generate_generic_tabular_dataset()] * 2, ignore_index=True)
    semantics = {
        "reference_code": ("key", "non_sensitive", "retain"),
        "numeric_measure": ("measure", "non_sensitive", "retain"),
        "group_label": ("dimension", "non_sensitive", "retain"),
        "comparison_value": ("measure", "non_sensitive", "retain"),
    }
    profile, manager = _profile(frame, semantics)
    profile.columns[0].semantic.identity_scope = "attribute"
    profile.columns[-1].semantic.identity_scope = "entity_key"
    rule = evaluate_business_rule(frame, BusinessRuleCandidate(
        rule_id="comparison", rule_type="numeric_comparison",
        referenced_columns=["numeric_measure", "comparison_value"], operator=">=",
        source="user", status="unverified_hypothesis",
    ))
    assert rule.status == "observed_constraint_candidate"
    profile.business_rules = [rule]

    try:
        manager.approve(
            profile, frame,
            ProfileCorrections(approved_constraint_ids=[rule.rule_id]),
            operation="synthesis",
        )
    except ProfileApprovalError as error:
        assert "rule_transform_conflict" in error.blockers
        assert "numeric_measure >= comparison_value" in error.blockers["rule_transform_conflict"][0]
    else:
        raise AssertionError("Conflicting hard rule should be blocked before synthesis approval.")
