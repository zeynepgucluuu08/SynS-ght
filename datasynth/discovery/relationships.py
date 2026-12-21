"""Statistical associations and conservative candidate dependency evidence."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from datasynth.core.contracts import CandidateConstraint, ColumnProfile, ColumnRelationship

_MIN_SAMPLE = 10


def _cramers_v(left: pd.Series, right: pd.Series) -> float | None:
    table = pd.crosstab(left.astype(str), right.astype(str))
    n = int(table.to_numpy().sum())
    r, k = table.shape
    if n < _MIN_SAMPLE or min(r, k) < 2:
        return None
    try:
        chi2 = float(chi2_contingency(table, correction=False)[0])
    except ValueError:
        return None
    phi2 = chi2 / n
    corrected_phi2 = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    corrected_r = r - ((r - 1) ** 2) / (n - 1)
    corrected_k = k - ((k - 1) ** 2) / (n - 1)
    denominator = min(corrected_k - 1, corrected_r - 1)
    return min(1.0, float(np.sqrt(corrected_phi2 / denominator))) if denominator > 0 else None


def _correlation_ratio(categories: pd.Series, values: pd.Series) -> float | None:
    data = pd.DataFrame({"category": categories.astype(str), "value": values}).dropna()
    if len(data) < _MIN_SAMPLE or data["category"].nunique() < 2 or data["value"].nunique() < 2:
        return None
    overall = float(data["value"].mean())
    total = float(((data["value"] - overall) ** 2).sum())
    if total == 0:
        return None
    between = sum(len(group) * (float(group["value"].mean()) - overall) ** 2 for _, group in data.groupby("category", observed=True))
    return float(np.sqrt(np.clip(between / total, 0.0, 1.0)))


def discover_relationships(
    frame: pd.DataFrame,
    profiles: list[ColumnProfile],
) -> tuple[list[ColumnRelationship], list[CandidateConstraint]]:
    relationships: list[ColumnRelationship] = []
    constraints: list[CandidateConstraint] = []
    by_name = {profile.name: profile for profile in profiles}
    names = [str(name) for name in frame.columns]
    row_count = len(frame)

    for left_name, right_name in combinations(names, 2):
        left_profile, right_profile = by_name[left_name], by_name[right_name]
        left, right = frame[left_name], frame[right_name]
        both = pd.DataFrame({"left": left, "right": right}).dropna()
        sample_size = len(both)
        left_type = left_profile.inferred.get("data_type")
        right_type = right_profile.inferred.get("data_type")
        left_card = left_profile.measured["cardinality"]
        right_card = right_profile.measured["cardinality"]
        limitations: list[str] = []
        if sample_size < _MIN_SAMPLE:
            limitations.append(f"Fewer than {_MIN_SAMPLE} paired observations; association not estimated.")
        elif left_type == right_type == "numeric":
            x = pd.to_numeric(both["left"], errors="coerce")
            y = pd.to_numeric(both["right"], errors="coerce")
            valid = pd.DataFrame({"x": x, "y": y}).dropna()
            if len(valid) >= _MIN_SAMPLE and valid["x"].nunique() > 1 and valid["y"].nunique() > 1:
                rho = float(spearmanr(valid["x"], valid["y"]).statistic)
                if np.isfinite(rho):
                    relationships.append(ColumnRelationship(columns=[left_name, right_name], kind="spearman", strength=abs(rho), sample_size=len(valid), evidence={"rho": rho}, limitations=["Association is not causal."]))
        else:
            left_cat = left_type in {"categorical", "boolean"} or (left_type == "identifier" and left_profile.measured["unique_count"] <= 10)
            right_cat = right_type in {"categorical", "boolean"} or (right_type == "identifier" and right_profile.measured["unique_count"] <= 10)
            if sample_size >= _MIN_SAMPLE and left_cat and right_cat:
                value = _cramers_v(both["left"], both["right"])
                if value is not None:
                    relationships.append(ColumnRelationship(columns=[left_name, right_name], kind="cramers_v_bias_corrected", strength=value, sample_size=sample_size, evidence={"bias_corrected_cramers_v": value, "categories": [int(both["left"].nunique()), int(both["right"].nunique())]}, limitations=["Association is not causal.", "Sparse categories can make estimates unstable."]))
            elif sample_size >= _MIN_SAMPLE and left_type == "numeric" and right_cat:
                category_series, numeric_series = both["right"], both["left"]
                numeric_values = pd.to_numeric(numeric_series, errors="coerce")
                eta = _correlation_ratio(category_series, numeric_values)
                if eta is not None:
                    relationships.append(ColumnRelationship(columns=[left_name, right_name], kind="correlation_ratio_eta", strength=eta, sample_size=sample_size, evidence={"eta": eta}, limitations=["Association is not causal.", "Eta can increase with more category levels."]))
            elif sample_size >= _MIN_SAMPLE and right_type == "numeric" and left_cat:
                category_series, numeric_series = both["left"], both["right"]
                numeric_values = pd.to_numeric(numeric_series, errors="coerce")
                eta = _correlation_ratio(category_series, numeric_values)
                if eta is not None:
                    relationships.append(ColumnRelationship(columns=[left_name, right_name], kind="correlation_ratio_eta", strength=eta, sample_size=sample_size, evidence={"eta": eta}, limitations=["Association is not causal.", "Eta can increase with more category levels."]))

        # Pairwise dependence of missingness indicators, separate from value association.
        missing_left = left.isna()
        missing_right = right.isna()
        if row_count >= _MIN_SAMPLE and missing_left.nunique() > 1 and missing_right.nunique() > 1:
            missing_strength = _cramers_v(missing_left, missing_right)
            if missing_strength is not None:
                relationships.append(ColumnRelationship(columns=[left_name, right_name], kind="missingness_dependency", strength=missing_strength, nature="missingness_association", sample_size=row_count, evidence={"measure": "bias_corrected_cramers_v", "missing_counts": [int(missing_left.sum()), int(missing_right.sum())]}, limitations=["Missingness association is not causal."]))

        # Only low/moderate-cardinality columns are considered for candidate FDs.
        max_categories = max(20, min(100, int(row_count * 0.2)))
        left_unique = int(both["left"].nunique()) if sample_size else 0
        right_unique = int(both["right"].nunique()) if sample_size else 0
        left_safe = 2 <= left_unique <= max_categories and left_card < 0.9
        right_safe = 2 <= right_unique <= max_categories and right_card < 0.9
        if sample_size >= _MIN_SAMPLE and left_safe and right_safe:
            for determinant, dependent, determinant_unique in (("left", "right", left_unique), ("right", "left", right_unique)):
                mapping_counts = both.groupby(determinant, dropna=False)[dependent].nunique(dropna=False)
                consistent = int(mapping_counts.le(1).sum())
                ratio = consistent / len(mapping_counts) if len(mapping_counts) else 0.0
                if ratio == 1.0 and determinant_unique > 1:
                    from_name, to_name = (left_name, right_name) if determinant == "left" else (right_name, left_name)
                    evidence = {"determinant_values": determinant_unique, "dependent_values": int(both[dependent].nunique()), "consistent_determinant_groups": consistent, "consistency_ratio": ratio}
                    relationships.append(ColumnRelationship(columns=[from_name, to_name], kind="candidate_functional_dependency", strength=ratio, nature="candidate_business_constraint", sample_size=sample_size, evidence=evidence, limitations=["Observed only in this sample; requires domain validation.", "High-cardinality determinants are excluded to avoid identifier-induced trivial dependencies."]))
                    constraints.append(CandidateConstraint(columns=[from_name, to_name], kind="functional_dependency", evidence=evidence, sample_size=sample_size, limitations=["Candidate only; not asserted as a business rule."]))

        # Dates produce candidate ordering evidence, never assumed business rules.
        if left_type == right_type == "datetime" and sample_size >= _MIN_SAMPLE:
            left_dates = pd.to_datetime(both["left"], errors="coerce", format="mixed", dayfirst=True)
            right_dates = pd.to_datetime(both["right"], errors="coerce", format="mixed", dayfirst=True)
            valid_dates = pd.DataFrame({"left": left_dates, "right": right_dates}).dropna()
            if len(valid_dates) >= _MIN_SAMPLE:
                order_ratio = float((valid_dates["left"] <= valid_dates["right"]).mean())
                if order_ratio >= 0.98:
                    evidence = {"left_not_after_right_ratio": order_ratio, "ordered_pairs": int((valid_dates["left"] <= valid_dates["right"]).sum())}
                    relationships.append(ColumnRelationship(columns=[left_name, right_name], kind="candidate_date_ordering", strength=order_ratio, nature="candidate_business_constraint", sample_size=len(valid_dates), evidence=evidence, limitations=["Temporal ordering is observed, not a confirmed business constraint."]))
                    constraints.append(CandidateConstraint(columns=[left_name, right_name], kind="date_ordering", evidence=evidence, sample_size=len(valid_dates), limitations=["Candidate only; validate semantics and exceptions."]))

    return relationships, constraints
