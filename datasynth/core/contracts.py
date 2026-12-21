"""Small, extensible contracts shared by DataSynth components."""

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

IdentifierFormat = Literal["generic", "person_name", "email", "telephone", "postal_address", "organization", "iban", "national_identifier", "tax_identifier", "credit_card", "ip_address"]

class SemanticEvidence(BaseModel):
    """Evidence provenance; LLM support is not a calibrated probability."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["deterministic", "llm", "statistical", "user"]
    supporting_facts: list[str] = Field(default_factory=list)
    validation_status: Literal["validated", "unverified", "conflict", "user_approved"] = "unverified"


class DatasetContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: Literal[
        "human_resources", "commerce", "finance", "logistics", "healthcare",
        "education", "marketing", "customer_support", "operations", "technology",
        "public_sector", "other", "unknown",
    ] = "unknown"
    business_context: str = Field(default="", max_length=240)
    evidence: list[SemanticEvidence] = Field(default_factory=list)
    validation_status: Literal["validated", "unverified", "conflict"] = "unverified"


class ColumnSemantics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meaning: str = Field(max_length=120)
    role: Literal[
        "direct_identifier", "quasi_identifier", "sensitive_attribute", "free_text",
        "measure", "dimension", "temporal", "key", "other", "unknown",
    ] = "unknown"
    identity_scope: Literal["row_key", "entity_key", "attribute", "unknown"] = "unknown"
    identifier_format: IdentifierFormat | None = None
    sensitivity: Literal[
        "direct_identifier", "quasi_identifier", "sensitive_business_attribute",
        "personal_data", "non_sensitive", "unknown",
    ] = "unknown"
    recommended_anonymization_strategy: Literal[
        "suppress", "pseudonymize", "generalize", "redact_entities", "aggregate",
        "retain", "review_required", "not_applicable",
    ] = "review_required"
    recommended_synthesis_strategy: Literal[
        "sample", "categorical_resample", "parametric", "preserve_relationship",
        "generate_text", "exclude", "review_required", "not_applicable",
    ] = "review_required"
    evidence: list[SemanticEvidence] = Field(default_factory=list)
    validation_status: Literal["validated", "unverified", "conflict"] = "unverified"
    decision_source: Literal["deterministic", "llm", "user"] = "llm"
    uncertainty: str | None = Field(default=None, max_length=240)
    source_collision_check_required: bool = False
    source_collision_check_reason: str = Field(default="Natural value overlap is expected unless otherwise noted.", max_length=240)


class SensitiveEntityFinding(BaseModel):
    """Span-only PII finding. Raw matched values are never stored."""

    model_config = ConfigDict(extra="forbid")

    row_position: int = Field(ge=0)
    column: str
    entity_type: Literal[
        "email", "telephone", "iban", "national_identifier", "tax_identifier",
        "credit_card", "ip_address", "person_name", "postal_address", "organization",
        "other_sensitive",
    ]
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    detection_source: Literal["deterministic_pattern", "local_llm", "column_semantics"]
    validation_status: Literal["validated_span", "review_required"]

    @model_validator(mode="after")
    def validate_span(self) -> "SensitiveEntityFinding":
        if self.char_end <= self.char_start:
            raise ValueError("Sensitive entity span must have positive length.")
        return self


class TextColumnCharacteristics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    language: Literal["tr", "en", "mixed", "other", "unknown"] = "unknown"
    purpose: Literal[
        "feedback", "correspondence", "operational_note", "description", "free_form",
        "identifier_text", "other", "unknown",
    ] = "unknown"
    topics: list[str] = Field(default_factory=list, max_length=8)
    tone: Literal["formal", "neutral", "informal", "mixed", "unknown"] = "unknown"
    length_characteristics: dict[str, float] = Field(default_factory=dict)
    sensitive_entity_types: list[str] = Field(default_factory=list)
    related_columns: list[str] = Field(default_factory=list)
    evidence: list[SemanticEvidence] = Field(default_factory=list)
    validation_status: Literal["validated", "unverified", "conflict"] = "unverified"


class BusinessRuleCandidate(BaseModel):
    """Allowlisted rule hypothesis evaluated against source rows; never executable code."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    rule_type: Literal[
        "date_ordering", "arithmetic_dependency", "numeric_comparison",
        "conditional_missingness", "conditional_categorical_value", "functional_dependency",
    ]
    referenced_columns: list[str]
    operator: Literal["+", "-", "*", "/", "<", "<=", "==", ">=", ">"] | None = None
    condition_column: str | None = None
    condition_operator: Literal["==", "!="] | None = None
    condition_value: str | None = None
    expected_value: str | None = None
    expected_missing: bool | None = None
    source: Literal["deterministic", "llm", "user"]
    status: Literal[
        "statistical_association", "unverified_hypothesis", "observed_constraint_candidate",
        "user_approved_hard_constraint", "rejected",
    ]
    applicable_rows: int = Field(default=0, ge=0)
    out_of_scope_rows: int = Field(default=0, ge=0)
    absolute_tolerance: float = Field(default=0.051, ge=0, allow_inf_nan=False)
    relative_tolerance: float = Field(default=1e-6, ge=0, allow_inf_nan=False)
    satisfied_rows: int = Field(default=0, ge=0)
    violation_count: int = Field(default=0, ge=0)
    observed_support: float | None = Field(default=None, ge=0.0, le=1.0)
    validation_status: Literal["validated", "unverified", "rejected"] = "unverified"
    evidence: list[SemanticEvidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DiscoveryCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text_cells_total: int = Field(default=0, ge=0)
    deterministic_text_cells_processed: int = Field(default=0, ge=0)
    llm_text_cells_processed: int = Field(default=0, ge=0)
    failed_text_cells: int = Field(default=0, ge=0)
    unresolved_text_cells: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    processing_time_ms: float = Field(default=0.0, ge=0.0)
    status: Literal["complete", "partial"] = "partial"
    summary_status: Literal["complete", "partial"] = "partial"
    deterministic_scan_status: Literal["complete", "partial", "not_started"] = "not_started"
    llm_content_scan_status: Literal["complete", "partial", "not_started", "not_required"] = "not_started"
    content_scan_scope: Literal["all_candidate_text", "selected_text_columns", "none"] = "none"
    operation_readiness: dict[str, Literal["ready", "review_required", "blocked"]] = Field(default_factory=dict)
    llm_retries: int = Field(default=0, ge=0)
    batch_splits: int = Field(default=0, ge=0)


class ProfileApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_fingerprint: str
    profile_version: str
    approved_at: str
    approved_constraint_ids: list[str] = Field(default_factory=list)
    operation: Literal["anonymization", "synthesis"] | None = None


class ColumnSemanticCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    meaning: str | None = Field(default=None, max_length=120)
    role: Literal[
        "direct_identifier", "quasi_identifier", "sensitive_attribute", "free_text",
        "measure", "dimension", "temporal", "key", "other", "unknown",
    ] | None = None
    identity_scope: Literal["row_key", "entity_key", "attribute", "unknown"] | None = None
    identifier_format: IdentifierFormat | None = None
    sensitivity: Literal[
        "direct_identifier", "quasi_identifier", "sensitive_business_attribute",
        "personal_data", "non_sensitive", "unknown",
    ] | None = None
    recommended_anonymization_strategy: Literal[
        "suppress", "pseudonymize", "generalize", "redact_entities", "aggregate",
        "retain", "review_required", "not_applicable",
    ] | None = None
    recommended_synthesis_strategy: Literal[
        "sample", "categorical_resample", "parametric", "preserve_relationship",
        "generate_text", "exclude", "review_required", "not_applicable",
    ] | None = None


class ProfileCorrections(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column_corrections: list[ColumnSemanticCorrection] = Field(default_factory=list)
    business_rule_corrections: list["BusinessRuleCorrection"] = Field(default_factory=list)
    approved_constraint_ids: list[str] = Field(default_factory=list)
    fidelity_targets: list["FidelityTarget"] | None = None


class BusinessRuleCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    rule_type: Literal[
        "date_ordering", "arithmetic_dependency", "numeric_comparison",
        "conditional_missingness", "conditional_categorical_value", "functional_dependency",
    ] | None = None
    referenced_columns: list[str] | None = None
    operator: Literal["+", "-", "*", "/", "<", "<=", "==", ">=", ">"] | None = None
    condition_column: str | None = None
    condition_operator: Literal["==", "!="] | None = None
    condition_value: str | None = None
    expected_value: str | None = None
    expected_missing: bool | None = None


class ColumnProfile(BaseModel):
    """Basic metadata for one dataset column."""

    model_config = ConfigDict(extra="allow")

    name: str
    dtype: str
    nullable: bool = False
    measured: dict[str, Any] = Field(default_factory=dict)
    inferred: dict[str, Any] = Field(default_factory=dict)
    semantic: ColumnSemantics | None = None


class SensitiveFinding(BaseModel):
    """Pattern evidence without retaining matched sensitive values."""

    model_config = ConfigDict(extra="allow")

    column: str
    category: str
    classification: str
    occurrences: int = Field(ge=0)
    sample_size: int = Field(ge=0)
    row_positions: list[int] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)


class CandidateConstraint(BaseModel):
    """Observed evidence that may warrant later business-rule review."""

    model_config = ConfigDict(extra="allow")

    columns: list[str]
    kind: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    sample_size: int = Field(ge=0)
    limitations: list[str] = Field(default_factory=list)


class ColumnRelationship(BaseModel):
    """A detected or declared relationship among dataset columns."""

    model_config = ConfigDict(extra="allow")

    columns: list[str]
    kind: str
    strength: float | None = Field(default=None, ge=0.0, le=1.0)
    nature: str = "statistical_association"
    sample_size: int = Field(default=0, ge=0)
    evidence: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    """Dataset dimensions and per-column/relationship metadata."""

    model_config = ConfigDict(extra="allow")

    row_count: int = Field(ge=0)
    columns: list[ColumnProfile]
    relationships: list[ColumnRelationship] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    sensitive_findings: list[SensitiveFinding] = Field(default_factory=list)
    candidate_constraints: list[CandidateConstraint] = Field(default_factory=list)
    unresolved_findings: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    context: DatasetContext | None = None
    text_characteristics: list[TextColumnCharacteristics] = Field(default_factory=list)
    sensitive_entity_findings: list[SensitiveEntityFinding] = Field(default_factory=list)
    business_rules: list[BusinessRuleCandidate] = Field(default_factory=list)
    coverage: DiscoveryCoverage | None = None
    profile_version: str | None = None
    approval: ProfileApproval | None = None
    fidelity_targets: list["FidelityTarget"] = Field(default_factory=list)


class FidelityTarget(BaseModel):
    """User-approved, schema-independent statistical target for synthesis."""

    model_config = ConfigDict(extra="forbid")

    target_id: str = Field(min_length=1, max_length=80)
    kind: Literal["numeric_mean", "conditional_category_rate"]
    value_column: str
    target_value: float = Field(allow_inf_nan=False)
    tolerance: float = Field(ge=0, allow_inf_nan=False)
    condition_column: str | None = None
    condition_operator: Literal[">", ">=", "<", "<=", "=="] | None = None
    condition_value: float | str | None = None
    category_value: str | None = None

    @model_validator(mode="after")
    def validate_target_shape(self) -> "FidelityTarget":
        if self.kind == "numeric_mean":
            if any(value is not None for value in (self.condition_column, self.condition_operator, self.condition_value, self.category_value)):
                raise ValueError("Numeric mean targets cannot include a condition or category.")
        elif any(value is None for value in (self.condition_column, self.condition_operator, self.condition_value, self.category_value)):
            raise ValueError("Conditional category-rate targets require a complete condition and category.")
        if self.kind == "conditional_category_rate" and not 0 <= self.target_value <= 1:
            raise ValueError("Conditional category-rate targets must be between 0 and 1.")
        if self.condition_operator not in {None, "=="} or isinstance(self.condition_value, float):
            try:
                finite_threshold = math.isfinite(float(str(self.condition_value)))
            except ValueError:
                finite_threshold = False
            if not finite_threshold:
                raise ValueError("Ordered comparisons require a finite numeric threshold.")
        return self


class GenerationResult(BaseModel):
    """Tabular output produced by either generation engine."""

    model_config = ConfigDict(extra="allow")

    records: list[dict[str, Any]]
    engine: str
    metadata: dict[str, Any] = Field(default_factory=dict)
