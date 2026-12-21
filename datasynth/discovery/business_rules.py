"""Safe evaluators for a small allowlist of declarative business rules."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from datasynth.core.contracts import BusinessRuleCandidate

_RULE_COLUMN_COUNTS: dict[str, tuple[int, int]] = {
    "date_ordering": (2, 2),
    "arithmetic_dependency": (3, 3),
    "numeric_comparison": (2, 2),
    "conditional_missingness": (2, 2),
    "conditional_categorical_value": (2, 2),
    "functional_dependency": (2, 1000),
}


def _rejected(rule: BusinessRuleCandidate, reason: str) -> BusinessRuleCandidate:
    return rule.model_copy(update={
        "status": "rejected",
        "validation_status": "rejected",
        "applicable_rows": 0,
        "satisfied_rows": 0,
        "violation_count": 0,
        "observed_support": None,
        "limitations": [*rule.limitations, reason],
    })


def evaluate_business_rule(
    frame: pd.DataFrame,
    rule: BusinessRuleCandidate,
    *,
    safe_category_values: Mapping[str, set[str]] | None = None,
    absolute_tolerance: float | None = None,
    relative_tolerance: float | None = None,
) -> BusinessRuleCandidate:
    """Evaluate only allowlisted operators and existing references; never execute code."""
    absolute_tolerance = rule.absolute_tolerance if absolute_tolerance is None else absolute_tolerance
    relative_tolerance = rule.relative_tolerance if relative_tolerance is None else relative_tolerance
    if absolute_tolerance < 0 or relative_tolerance < 0:
        raise ValueError("Numeric tolerances must be non-negative.")
    minimum, maximum = _RULE_COLUMN_COUNTS[rule.rule_type]
    if not minimum <= len(rule.referenced_columns) <= maximum:
        return _rejected(rule, "Invalid number of referenced columns for this rule type.")
    missing = sorted(set(rule.referenced_columns) - set(map(str, frame.columns)))
    if missing:
        return _rejected(rule, "Referenced columns do not exist in the source dataframe.")
    if len(set(rule.referenced_columns)) != len(rule.referenced_columns):
        return _rejected(rule, "Repeated column references are not allowed.")
    if rule.rule_type in {"date_ordering", "arithmetic_dependency", "numeric_comparison"} and rule.operator not in {
        None, "+", "-", "*", "/", "<", "<=", "==", ">=", ">"
    }:
        return _rejected(rule, "Operator is not in the supported allowlist.")

    columns = rule.referenced_columns
    applicable = pd.Series(True, index=frame.index)
    satisfied = pd.Series(False, index=frame.index)
    if rule.rule_type == "date_ordering":
        left = pd.to_datetime(frame[columns[0]], errors="coerce", format="mixed", dayfirst=True)
        right = pd.to_datetime(frame[columns[1]], errors="coerce", format="mixed", dayfirst=True)
        applicable = left.notna() & right.notna()
        satisfied = left.le(right)
    elif rule.rule_type == "arithmetic_dependency":
        if rule.operator not in {"+", "-", "*", "/"}:
            return _rejected(rule, "Arithmetic dependency requires an allowlisted arithmetic operator.")
        result = pd.to_numeric(frame[columns[0]], errors="coerce")
        left = pd.to_numeric(frame[columns[1]], errors="coerce")
        right = pd.to_numeric(frame[columns[2]], errors="coerce")
        if rule.operator == "+":
            expected = left + right
        elif rule.operator == "-":
            expected = left - right
        elif rule.operator == "*":
            expected = left * right
        else:
            applicable &= right.ne(0)
            expected = left.div(right.where(right.ne(0)))
        applicable &= result.notna() & left.notna() & right.notna()
        delta = (result - expected).abs()
        satisfied = delta.le(absolute_tolerance + relative_tolerance * expected.abs())
    elif rule.rule_type == "numeric_comparison":
        if rule.operator not in {"<", "<=", "==", ">=", ">"}:
            return _rejected(rule, "Numeric comparison requires an allowlisted comparison operator.")
        left = pd.to_numeric(frame[columns[0]], errors="coerce")
        right = pd.to_numeric(frame[columns[1]], errors="coerce")
        applicable = left.notna() & right.notna()
        satisfied = {
            "<": left.lt(right), "<=": left.le(right), "==": left.eq(right),
            ">=": left.ge(right), ">": left.gt(right),
        }[rule.operator]
    elif rule.rule_type in {"conditional_missingness", "conditional_categorical_value"}:
        if rule.condition_column not in columns or rule.condition_column not in frame.columns:
            return _rejected(rule, "Conditional rule must reference its condition column explicitly.")
        if rule.condition_operator not in {"==", "!="} or rule.condition_value is None:
            return _rejected(rule, "Conditional rule requires an allowlisted condition and value.")
        allowed = (safe_category_values or {}).get(rule.condition_column, set())
        if rule.condition_value not in allowed:
            return _rejected(rule, "Condition value was not present in the safe categorical evidence supplied to discovery.")
        target = next(column for column in columns if column != rule.condition_column)
        condition = frame[rule.condition_column].astype("string")
        matches = condition.eq(rule.condition_value).fillna(False)
        if rule.condition_operator == "!=":
            matches = condition.ne(rule.condition_value).fillna(False)
        applicable = matches & condition.notna()
        if rule.rule_type == "conditional_missingness":
            if rule.expected_missing is None:
                return _rejected(rule, "Conditional missingness rule must state expected_missing.")
            target_missing = frame[target].isna()
            satisfied = target_missing.eq(rule.expected_missing)
        else:
            if rule.expected_value is None:
                return _rejected(rule, "Conditional categorical rule must state expected_value.")
            allowed_target_values = (safe_category_values or {}).get(target, set())
            if rule.expected_value not in allowed_target_values:
                return _rejected(rule, "Expected value was not present in safe categorical evidence.")
            satisfied = frame[target].astype("string").eq(rule.expected_value).fillna(False)
    else:  # functional_dependency
        determinant = columns[:-1]
        dependent = columns[-1]
        subset = frame[[*determinant, dependent]].dropna()
        applicable = pd.Series(False, index=frame.index)
        satisfied = pd.Series(False, index=frame.index)
        if subset.empty:
            return _rejected(rule, "No complete rows are available to evaluate the dependency.")
        grouped = subset.groupby(determinant, dropna=False, sort=False)[dependent]
        consistent_mask = grouped.transform("nunique").le(1)
        applicable.loc[subset.index] = True
        satisfied.loc[subset.index] = consistent_mask.to_numpy()

    applicable = applicable.fillna(False).astype(bool)
    satisfied = satisfied.fillna(False).astype(bool) & applicable
    applicable_rows = int(applicable.sum())
    satisfied_rows = int(satisfied.sum())
    violations = applicable_rows - satisfied_rows
    support = satisfied_rows / applicable_rows if applicable_rows else None
    if support is None:
        return _rejected(rule, "No applicable rows were available to evaluate the rule.").model_copy(update={"out_of_scope_rows": len(frame)})
    status = "observed_constraint_candidate" if applicable_rows >= 10 and support >= 0.98 else "unverified_hypothesis"
    reason = "Observed support does not establish a business rule; human approval is still required."
    return rule.model_copy(update={
        "status": status,
        "applicable_rows": applicable_rows,
        "out_of_scope_rows": len(frame) - applicable_rows,
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
        "satisfied_rows": satisfied_rows,
        "violation_count": violations,
        "observed_support": support,
        "validation_status": "validated",
        "limitations": [*rule.limitations, reason],
    })
