"""Preflight compatibility checks between approved rules and planned transformations."""

from __future__ import annotations

from typing import Any, Mapping

from datasynth.core.contracts import BusinessRuleCandidate, DatasetProfile


def rule_direction(rule: BusinessRuleCandidate) -> str:
    columns = rule.referenced_columns
    if rule.rule_type == "arithmetic_dependency" and len(columns) == 3:
        return f"{columns[1]} {rule.operator or '→'} {columns[2]} → {columns[0]}"
    if rule.rule_type == "numeric_comparison" and len(columns) == 2:
        return f"{columns[0]} {rule.operator or '↔'} {columns[1]}"
    if rule.rule_type == "date_ordering" and len(columns) == 2:
        return f"{columns[0]} ≤ {columns[1]}"
    if rule.rule_type in {"conditional_missingness", "conditional_categorical_value"}:
        target = next((name for name in columns if name != rule.condition_column), "hedef")
        operator = rule.condition_operator or "=="
        return f"{rule.condition_column or 'koşul'} {operator} [koşul] → {target}"
    if rule.rule_type == "functional_dependency" and len(columns) >= 2:
        return f"{' + '.join(columns[:-1])} → {columns[-1]}"
    return " → ".join(columns)


def analyze_rule_transform_compatibility(
    profile: DatasetProfile,
    operation: str,
    *,
    rules: list[BusinessRuleCandidate] | None = None,
    approved_rule_ids: set[str] | None = None,
    column_decisions: Mapping[str, Mapping[str, Any]] | None = None,
    text_policy: str | None = None,
) -> list[dict[str, Any]]:
    """Return aggregate-only conflicts/warnings; never examines or emits row values."""
    decisions = column_decisions or {}
    selected_ids = approved_rule_ids
    if rules is None:
        selected_ids = selected_ids if selected_ids is not None else set(
            profile.approval.approved_constraint_ids if profile.approval else ()
        )
        rules = [rule for rule in profile.business_rules if rule.rule_id in selected_ids]
    issues: list[dict[str, Any]] = []

    for column in profile.columns:
        semantic = column.semantic
        if semantic is None:
            continue
        decision = decisions.get(column.name, {})
        role = decision.get("role", semantic.role)
        scope = decision.get("identity_scope", semantic.identity_scope)
        if operation == "synthesis" and role == "dimension" and scope in {"entity_key", "row_key"}:
            issues.append({
                "severity": "warning", "code": "categorical_identity_scope",
                "rule_id": None, "direction": "", "columns": [column.name],
                "excluded_columns": [column.name],
                "message": "Kategorik rol ile kimlik kapsamı çelişiyor; açık seçim korunur ve sütun sentez modelinden çıkarılır.",
            })

    for rule in rules:
        if selected_ids is not None and rule.rule_id not in selected_ids:
            continue
        transformed: list[str] = []
        excluded: list[str] = []
        possible: list[str] = []
        for name in rule.referenced_columns:
            column = next((item for item in profile.columns if item.name == name), None)
            if column is None or column.semantic is None:
                excluded.append(name)
                continue
            semantic = column.semantic
            decision = decisions.get(name, {})
            role = decision.get("role", semantic.role)
            sensitivity = decision.get("sensitivity", semantic.sensitivity)
            scope = decision.get("identity_scope", semantic.identity_scope)
            strategy = decision.get(
                "anonymization_strategy" if operation == "anonymization" else "synthesis_strategy",
                semantic.recommended_anonymization_strategy if operation == "anonymization" else semantic.recommended_synthesis_strategy,
            )
            if operation == "anonymization":
                if strategy in {"suppress", "pseudonymize", "redact_entities", "aggregate"}:
                    transformed.append(name)
                elif strategy == "generalize":
                    possible.append(name)
                continue
            is_text = role == "free_text"
            is_identifier = (
                role in {"direct_identifier", "key"}
                or sensitivity == "direct_identifier"
                or scope in {"row_key", "entity_key"}
            )
            policy_excludes_text = is_text and text_policy in {"exclude_source_text", "generate_new_text"}
            if is_identifier or policy_excludes_text or strategy == "exclude":
                excluded.append(name)

        if transformed or excluded:
            issues.append({
                "severity": "error", "code": "rule_transform_conflict",
                "rule_id": rule.rule_id, "direction": rule_direction(rule),
                "columns": list(rule.referenced_columns),
                "transformed_columns": transformed, "excluded_columns": excluded,
                "message": "Seçili zorunlu kural, dönüştürülecek veya model dışında kalacak sütuna bağlı; işlem öncesinde karar/kural uyumlu hâle getirilmeli.",
            })
        elif possible:
            issues.append({
                "severity": "warning", "code": "rule_transform_risk",
                "rule_id": rule.rule_id, "direction": rule_direction(rule),
                "columns": list(rule.referenced_columns),
                "transformed_columns": possible, "excluded_columns": [],
                "message": "Genelleştirme kural ilişkisini bozabilir; çıktıdaki zorunlu kural doğrulaması korunur.",
            })
    return issues
