"""Aggregate-only, offline F5.2 benchmark runner; never writes row-level data."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IMPLEMENTATION_ROOT = Path(os.environ.get("DATASYNTH_BENCHMARK_ROOT", str(ROOT))).resolve()
sys.path.insert(0, str(IMPLEMENTATION_ROOT))

from datasynth.core.contracts import BusinessRuleCandidate  # noqa: E402
from datasynth.discovery import ProfileApprovalManager  # noqa: E402
from datasynth.discovery.business_rules import evaluate_business_rule  # noqa: E402
from datasynth.engines.synthesis import SyntheticDataEngine  # noqa: E402
from tests.fixtures.employee_dataset import generate_employee_dataset  # noqa: E402
from tests.fixtures.general_quality_dataset import generate_general_quality_dataset  # noqa: E402
from tests.fixtures.order_dataset import generate_order_dataset  # noqa: E402
from tests.test_synthesis import (  # noqa: E402
    MockNarrativeGateway,
    _approve,
    _approved_fixture,
    _profile_with_semantics,
)

SEEDS = (42, 123, 2026)


def _general_fixture() -> tuple[pd.DataFrame, Any, ProfileApprovalManager]:
    frame = generate_general_quality_dataset(seed=811, rows=600)
    rules = [
        BusinessRuleCandidate(rule_id="quality-facility-map", rule_type="functional_dependency", referenced_columns=["segment", "facility"], source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
        BusinessRuleCandidate(rule_id="quality-derived-value", rule_type="arithmetic_dependency", referenced_columns=["total_value", "units", "unit_price"], operator="*", source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
        BusinessRuleCandidate(rule_id="quality-open-missing-date", rule_type="conditional_missingness", referenced_columns=["state", "completion_date"], condition_column="state", condition_operator="==", condition_value="open", expected_missing=True, source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
        BusinessRuleCandidate(rule_id="quality-closed-has-date", rule_type="conditional_missingness", referenced_columns=["state", "completion_date"], condition_column="state", condition_operator="==", condition_value="closed", expected_missing=False, source="user", status="observed_constraint_candidate", applicable_rows=len(frame), satisfied_rows=len(frame), observed_support=1.0, validation_status="validated"),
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
    approved = _approve(frame, profile, manager, [rule.rule_id for rule in rules])
    return frame, approved, manager


def _source_for_case(name: str) -> tuple[pd.DataFrame, Any, ProfileApprovalManager]:
    if name == "employee":
        frame = generate_employee_dataset(seed=42)
        profile, manager = _approved_fixture("employee", frame)
    elif name == "orders":
        frame = generate_order_dataset(seed=73, rows=160)
        profile, manager = _approved_fixture("order", frame)
    else:
        return _general_fixture()
    return frame, profile, manager


def _cramers_v(left: pd.Series, right: pd.Series) -> float | None:
    from datasynth.discovery.relationships import _cramers_v

    return _cramers_v(left, right)


def _conditional_missingness(source: pd.DataFrame, output: pd.DataFrame, min_group: int = 20) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for target in source.columns:
        source_missing = source[target].isna()
        if source_missing.nunique() < 2:
            continue
        for parent in source.columns:
            if parent == target or source[parent].nunique(dropna=True) < 2 or source[parent].nunique(dropna=True) > 20:
                continue
            source_groups = source[parent].value_counts(dropna=True)
            if source_groups.empty:
                continue
            group_ids = {
                str(value): f"group_{index:03d}"
                for index, value in enumerate(sorted(source_groups.index.tolist(), key=lambda item: str(item)), start=1)
            }
            supported = {
                str(value): (group_ids[str(value)], int(count))
                for value, count in source_groups.items() if int(count) >= min_group
            }
            if not supported:
                continue
            source_prob: dict[str, float] = {}
            synthetic_prob: dict[str, float | None] = {}
            synthetic_support: dict[str, int] = {}
            unsupported: dict[str, str] = {}
            unsupported_source_groups: dict[str, int] = {}
            for value, count in source_groups.items():
                if int(count) < min_group:
                    unsupported_source_groups[group_ids[str(value)]] = int(count)
            for value, (group_id, count) in supported.items():
                s_mask = source[parent].astype("string").eq(value).fillna(False)
                y_mask = output[parent].astype("string").eq(value).fillna(False)
                source_prob[group_id] = float(source_missing[s_mask].mean())
                synthetic_support[group_id] = int(y_mask.sum())
                if int(y_mask.sum()) >= min_group:
                    synthetic_prob[group_id] = float(output.loc[y_mask, target].isna().mean())
                else:
                    synthetic_prob[group_id] = None
                    unsupported[group_id] = "synthetic support below minimum"
            source_values = source[parent].astype("string")
            synth_values = output[parent].astype("string")
            source_strength = _cramers_v(source_missing, source_values)
            synth_strength = _cramers_v(output[target].isna(), synth_values) if output[target].isna().nunique() > 1 else None
            report[f"{target}_missing|{parent}"] = {
                "source_strength": source_strength,
                "synthetic_strength": synth_strength,
                "association_similarity": 1.0 - min(1.0, abs(source_strength - synth_strength)) if source_strength is not None and synth_strength is not None else None,
                "source_probabilities": source_prob,
                "synthetic_probabilities": synthetic_prob,
                "supported_groups": sorted(group_id for group_id, _count in supported.values()),
                "source_group_support": {group_id: count for _value, (group_id, count) in supported.items()},
                "synthetic_group_support": synthetic_support,
                "unsupported_groups": unsupported,
                "unsupported_source_groups": unsupported_source_groups,
                "max_supported_probability_difference": max((abs(source_prob[key] - synthetic_prob[key]) for key in source_prob if synthetic_prob[key] is not None), default=None),
                "source_missing_rate": float(source_missing.mean()),
                "synthetic_missing_rate": float(output[target].isna().mean()),
            }
    return report


def _joint_patterns(source: pd.DataFrame, output: pd.DataFrame) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for i, left in enumerate(source.columns):
        for right in source.columns[i + 1:]:
            source_patterns = pd.crosstab(source[left].isna(), source[right].isna(), normalize=True)
            output_patterns = pd.crosstab(output[left].isna(), output[right].isna(), normalize=True)
            if source_patterns.shape == (1, 1):
                continue
            source_distribution = {(bool(a), bool(b)): float(source_patterns.loc[a, b]) for a in source_patterns.index for b in source_patterns.columns}
            output_distribution = {(bool(a), bool(b)): float(output_patterns.loc[a, b]) for a in output_patterns.index for b in output_patterns.columns}
            keys = {(a, b) for a in (False, True) for b in (False, True)}
            tv = 0.5 * sum(abs(source_distribution.get(key, 0.0) - output_distribution.get(key, 0.0)) for key in keys)
            report[f"{left}|{right}"] = {
                "source_pattern_frequencies": {f"{int(a)}{int(b)}": source_distribution.get((a, b), 0.0) for a, b in sorted(keys)},
                "synthetic_pattern_frequencies": {f"{int(a)}{int(b)}": output_distribution.get((a, b), 0.0) for a, b in sorted(keys)},
                "total_variation_distance": tv,
                "similarity": 1.0 - tv,
                "source_missingness_association": _cramers_v(source[left].isna(), source[right].isna()),
                "source_missing_rates": [float(source[left].isna().mean()), float(source[right].isna().mean())],
                "synthetic_missing_rates": [float(output[left].isna().mean()), float(output[right].isna().mean())],
            }
    return report


def _association_scores(source: pd.DataFrame, output: pd.DataFrame, profile: Any) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for relationship in profile.relationships:
        if relationship.nature != "statistical_association" or len(relationship.columns) != 2:
            continue
        left, right = relationship.columns
        if left not in source or right not in source:
            continue
        if relationship.kind == "spearman":
            real = abs(float(pd.to_numeric(source[left], errors="coerce").corr(pd.to_numeric(source[right], errors="coerce"), method="spearman")))
            synth = abs(float(pd.to_numeric(output[left], errors="coerce").corr(pd.to_numeric(output[right], errors="coerce"), method="spearman")))
        elif relationship.kind == "cramers_v_bias_corrected":
            real = _cramers_v(source[left], source[right])
            synth = _cramers_v(output[left], output[right])
        elif relationship.kind == "correlation_ratio_eta":
            left_is_numeric = pd.api.types.is_numeric_dtype(source[left].dtype)
            category, numeric = (right, left) if left_is_numeric else (left, right)
            from datasynth.discovery.relationships import _correlation_ratio
            real = _correlation_ratio(source[category], pd.to_numeric(source[numeric], errors="coerce"))
            synth = _correlation_ratio(output[category], pd.to_numeric(output[numeric], errors="coerce"))
        else:
            continue
        report[f"{left}|{right}"] = {
            "profile_strength": relationship.strength,
            "source_association": real,
            "synthetic_association": synth,
            "absolute_difference": abs(real - synth) if real is not None and synth is not None else None,
        }
    return report


def _date_summaries(source: pd.DataFrame, output: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in source.columns:
        if not (pd.api.types.is_datetime64_any_dtype(source[name].dtype) or "date" in name.casefold() or "time" in name.casefold()):
            continue
        real = pd.to_datetime(source[name], errors="coerce", format="mixed", dayfirst=True).dropna()
        synth = pd.to_datetime(output[name], errors="coerce", format="mixed", dayfirst=True).dropna()
        if not len(real):
            continue
        result[name] = {
            "source_non_null_count": int(len(real)),
            "synthetic_non_null_count": int(len(synth)),
            "source_non_null_rate": float(source[name].notna().mean()),
            "synthetic_non_null_rate": float(output[name].notna().mean()),
            "absolute_quantile_difference_days": [
                abs(float((real.quantile(q) - synth.quantile(q)).total_seconds() / 86400))
                for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            ] if len(synth) else [],
            "mean_absolute_quantile_difference_days": float(np.mean([
                abs(float((real.quantile(q) - synth.quantile(q)).total_seconds() / 86400))
                for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            ])) if len(synth) else None,
            "interquartile_range_ratio": (
                float((synth.quantile(0.75) - synth.quantile(0.25)).total_seconds())
                / float((real.quantile(0.75) - real.quantile(0.25)).total_seconds())
            ) if len(synth) and real.quantile(0.75) != real.quantile(0.25) else None,
        }
    return result


def _privacy_holdout(case: str, seed: int) -> dict[str, Any]:
    if case == "employee":
        frame = generate_employee_dataset(seed=42)
    elif case == "orders":
        frame = generate_order_dataset(seed=73, rows=160)
    else:
        frame = generate_general_quality_dataset(seed=811, rows=600)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(frame))
    split = max(2, int(len(frame) * 0.8))
    train = frame.iloc[permutation[:split]].reset_index(drop=True)
    holdout = frame.iloc[permutation[split:]].reset_index(drop=True)
    if case == "generalization":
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
        candidate_rules = [
            BusinessRuleCandidate(rule_id="quality-facility-map", rule_type="functional_dependency", referenced_columns=["segment", "facility"], source="user", status="observed_constraint_candidate", applicable_rows=len(train), satisfied_rows=len(train), observed_support=1.0, validation_status="validated"),
            BusinessRuleCandidate(rule_id="quality-derived-value", rule_type="arithmetic_dependency", referenced_columns=["total_value", "units", "unit_price"], operator="*", source="user", status="observed_constraint_candidate", applicable_rows=len(train), satisfied_rows=len(train), observed_support=1.0, validation_status="validated"),
            BusinessRuleCandidate(rule_id="quality-open-missing-date", rule_type="conditional_missingness", referenced_columns=["state", "completion_date"], condition_column="state", condition_operator="==", condition_value="open", expected_missing=True, source="user", status="observed_constraint_candidate", applicable_rows=len(train), satisfied_rows=len(train), observed_support=1.0, validation_status="validated"),
            BusinessRuleCandidate(rule_id="quality-closed-has-date", rule_type="conditional_missingness", referenced_columns=["state", "completion_date"], condition_column="state", condition_operator="==", condition_value="closed", expected_missing=False, source="user", status="observed_constraint_candidate", applicable_rows=len(train), satisfied_rows=len(train), observed_support=1.0, validation_status="validated"),
        ]
        candidate_rules = [evaluate_business_rule(train, rule) for rule in candidate_rules]
        profile = _profile_with_semantics(train, semantics, business_rules=candidate_rules)
        manager = ProfileApprovalManager()
        eligible = [rule.rule_id for rule in profile.business_rules if rule.status == "observed_constraint_candidate"]
        profile = _approve(train, profile, manager, eligible)
    else:
        profile, manager = _approved_fixture("employee" if case == "employee" else "order", train)
    count = min(max(40, len(frame) // 5), 250)
    generated = SyntheticDataEngine(manager, gateway_client=MockNarrativeGateway()).generate(train, profile, count, seed=seed)
    if generated.completion_status not in {"complete", "incomplete"}:
        return {"status": generated.completion_status, "failure_code": generated.summary.failure_code, "training_rows": len(train), "holdout_rows": len(holdout)}
    features = [
        column.name for column in profile.columns
        if column.semantic is not None
        and column.semantic.sensitivity != "direct_identifier"
        and column.semantic.role != "free_text"
        and column.semantic.role not in {"unknown", "key"}
        and train[column.name].notna().any()
        and train[column.name].nunique(dropna=True) > 1
    ]
    if not features:
        return {"status": "no_eligible_features", "training_rows": len(train), "holdout_rows": len(holdout)}
    numeric: dict[str, tuple[float, float]] = {}
    date_features = {
        column.name for column in profile.columns
        if column.name in features
        and (column.inferred.get("data_type") == "datetime" or (column.semantic is not None and column.semantic.role == "temporal"))
    }
    for name in features:
        if pd.api.types.is_numeric_dtype(train[name].dtype) or pd.api.types.is_datetime64_any_dtype(train[name].dtype) or name in date_features:
            if name in date_features or pd.api.types.is_datetime64_any_dtype(train[name].dtype):
                dates = pd.to_datetime(train[name], errors="coerce", format="mixed", dayfirst=True)
                values = dates.astype("int64").where(dates.notna()) / 86_400_000_000_000
            else:
                values = pd.to_numeric(train[name], errors="coerce")
            values = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
            if len(values):
                q1, q3 = values.quantile([0.25, 0.75])
                spread = float(q3 - q1)
                if not np.isfinite(spread) or spread == 0:
                    spread = float(values.max() - values.min()) or 1.0
                numeric[name] = (float(values.median()), spread)
    def encoded(row: pd.Series) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name in features:
            value = row[name]
            if pd.isna(value):
                result[name] = None
            elif name in numeric:
                if name in date_features or pd.api.types.is_datetime64_any_dtype(train[name].dtype):
                    value = pd.to_datetime(value, errors="coerce", format="mixed", dayfirst=True).value / 86_400_000_000_000
                else:
                    value = float(value)
                result[name] = (float(value) - numeric[name][0]) / numeric[name][1]
            else:
                result[name] = str(value)
        return result
    train_enc = [encoded(row) for _, row in train.iterrows()]
    def distances(rows: pd.DataFrame, exclude_self: bool) -> list[float]:
        values: list[float] = []
        for _, row in rows.iterrows():
            candidate = encoded(row)
            candidates = []
            for base in train_enc:
                diffs = []
                for name in features:
                    left, right = candidate[name], base[name]
                    if left is None or right is None:
                        continue
                    diffs.append(min(1.0, abs(left - right)) if name in numeric else float(left != right))
                if diffs:
                    candidates.append(float(np.mean(diffs)))
            if candidates:
                values.append(min(candidates))
        return values
    synthetic_dist = distances(generated.dataframe, False)
    holdout_dist = distances(holdout, False)
    categorical_features = [name for name in features if name not in numeric]
    train_signatures = Counter(tuple(encoded(row)[name] for name in categorical_features) for _, row in train.iterrows())
    singleton_signatures = {signature for signature, count_value in train_signatures.items() if count_value == 1}
    synthetic_singleton_matches = sum(
        tuple(encoded(row)[name] for name in categorical_features) in singleton_signatures
        for _, row in generated.dataframe.iterrows()
    )
    close_threshold = 0.01
    synthetic_close_fraction = float(np.mean(np.asarray(synthetic_dist) <= close_threshold))
    holdout_close_fraction = float(np.mean(np.asarray(holdout_dist) <= close_threshold))
    rare_combination_flag = synthetic_singleton_matches > 0
    close_neighbor_flag = bool(np.min(synthetic_dist) <= close_threshold and synthetic_close_fraction > holdout_close_fraction)
    return {
        "status": "complete",
        "training_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
        "synthetic_rows": int(len(generated.dataframe)),
        "feature_count": int(len(features)),
        "feature_names_excluded_from_artifact": True,
        "distance_method": "Mean mixed Manhattan distance; numeric/date features scaled by training IQR (range then 1 fallback) and clipped to 1; categorical mismatch=1; missing feature pairs omitted.",
        "close_distance_threshold": close_threshold,
        "synthetic_to_training_nearest_distance": {"mean": float(np.mean(synthetic_dist)), "p05": float(np.quantile(synthetic_dist, .05)), "minimum": float(np.min(synthetic_dist)), "fraction_le_0_01": float(np.mean(np.asarray(synthetic_dist) <= .01))},
        "holdout_to_training_nearest_distance": {"mean": float(np.mean(holdout_dist)), "p05": float(np.quantile(holdout_dist, .05)), "minimum": float(np.min(holdout_dist)), "fraction_le_0_01": float(np.mean(np.asarray(holdout_dist) <= .01))},
        "synthetic_to_training_rows_matching_singleton_categorical_combination": int(synthetic_singleton_matches),
        "privacy_risk_flag": "RISKS FOUND IN TESTED SCOPE" if close_neighbor_flag or rare_combination_flag else "NO RISKS DETECTED IN TESTED SCOPE",
        "unusually_close_neighbor_flag": close_neighbor_flag,
        "rare_categorical_combination_replication_flag": rare_combination_flag,
        "limitations": ["A nearest-neighbor comparison is a risk screen, not proof of privacy or differential privacy.", "The feature encoding and training-only scaling are aggregate; no records or feature values are serialized."],
    }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(f"{run['case']}|{run['requested_rows']}", []).append(run)
    summaries: dict[str, Any] = {}
    for key, items in grouped.items():
        shape_values = [value["score"] for run in items for value in run["column_shapes"].values() if value.get("score") is not None]
        pair_values = [value["score"] for run in items for value in run["column_pair_trends"].values() if value.get("score") is not None]
        supported_conditional_differences: list[float] = []
        conditional_association_similarities: list[float] = []
        unsupported_group_count = 0
        for run in items:
            for metric in run["conditional_missingness"].values():
                if metric.get("source_strength") is None or metric["source_strength"] < 0.5:
                    continue
                unsupported_group_count += len(metric.get("unsupported_groups", {}))
                unsupported_group_count += len(metric.get("unsupported_source_groups", {}))
                for group in metric.get("supported_groups", []):
                    source_support = metric.get("source_group_support", {}).get(group, 0)
                    synthetic_support = metric.get("synthetic_group_support", {}).get(group, 0)
                    source_probability = metric.get("source_probabilities", {}).get(group)
                    synthetic_probability = metric.get("synthetic_probabilities", {}).get(group)
                    if (
                        source_support >= 20 and synthetic_support >= 20
                        and source_probability is not None and synthetic_probability is not None
                    ):
                        supported_conditional_differences.append(abs(source_probability - synthetic_probability))
                similarity = metric.get("association_similarity")
                if similarity is not None:
                    conditional_association_similarities.append(float(similarity))
        source_supported_joint = [
            value
            for run in items
            for value in run["joint_missingness_patterns"].values()
            if value.get("source_missingness_association") is not None
            and value["source_missingness_association"] >= 0.5
        ]
        date_scores = [
            value["score"]
            for run in items
            for name, value in run["column_shapes"].items()
            if ("date" in name.casefold() or "time" in name.casefold()) and value.get("score") is not None
        ]
        termination_scores = [
            run["column_shapes"][name]["score"]
            for run in items
            for name in run["column_shapes"]
            if name.casefold() == "termination_date" and run["column_shapes"][name].get("score") is not None
        ]
        approved_violations = [
            int(count)
            for run in items
            for count in run["approved_constraint_violations"].values()
        ]
        failed_columns = {
            name: [
                {"seed": run["seed"], "score": item["score"]}
                for run in items
                if (item := run["column_shapes"].get(name)) is not None and not item["meets_target"]
            ]
            for name in sorted({name for run in items for name in run["column_shapes"]})
        }
        failed_columns = {name: values for name, values in failed_columns.items() if values}
        failed_pairs = {
            name: [
                {"seed": run["seed"], "score": item["score"]}
                for run in items
                if (item := run["column_pair_trends"].get(name)) is not None and not item["meets_target"]
            ]
            for name in sorted({name for run in items for name in run["column_pair_trends"]})
        }
        failed_pairs = {name: values for name, values in failed_pairs.items() if values}
        failed_conditional_groups = [
            {"seed": run["seed"], "dependency": dependency_name, "group": group,
             "absolute_probability_difference": abs(
                 metric["source_probabilities"][group] - metric["synthetic_probabilities"][group]
             ),
             "source_support": metric["source_group_support"].get(group, 0),
             "synthetic_support": metric["synthetic_group_support"].get(group, 0)}
            for run in items
            for dependency_name, metric in run["conditional_missingness"].items()
            if metric.get("source_strength") is not None and metric["source_strength"] >= 0.5
            for group in metric.get("supported_groups", [])
            if metric.get("synthetic_probabilities", {}).get(group) is not None
            and metric["source_group_support"].get(group, 0) >= 20
            and metric["synthetic_group_support"].get(group, 0) >= 20
            and abs(metric["source_probabilities"][group] - metric["synthetic_probabilities"][group]) > 0.05
        ]
        failed_joint_patterns = [
            {"seed": run["seed"], "pair": pair, "similarity": metric["similarity"]}
            for run in items
            for pair, metric in run["joint_missingness_patterns"].items()
            if metric.get("source_missingness_association") is not None
            and metric["source_missingness_association"] >= 0.5
            and metric["similarity"] < 0.95
        ]
        summaries[key] = {
            "seed_count": len(items),
            "column_shape_score_mean_min_max": [float(np.mean(shape_values)), float(np.min(shape_values)), float(np.max(shape_values))] if shape_values else None,
            "column_shape_individual_meet_miss": [sum(value["meets_target"] for run in items for value in run["column_shapes"].values()), sum(not value["meets_target"] for run in items for value in run["column_shapes"].values())],
            "failed_column_scores_by_seed": failed_columns,
            "pair_trend_score_mean_min_max": [float(np.mean(pair_values)), float(np.min(pair_values)), float(np.max(pair_values))] if pair_values else None,
            "pair_trend_individual_meet_miss": [sum(value["meets_target"] for run in items for value in run["column_pair_trends"].values()), sum(not value["meets_target"] for run in items for value in run["column_pair_trends"].values())],
            "failed_pair_scores_by_seed": failed_pairs,
            "supported_conditional_probability_max_absolute_difference_mean_min_max": [float(np.mean(supported_conditional_differences)), float(np.min(supported_conditional_differences)), float(np.max(supported_conditional_differences))] if supported_conditional_differences else None,
            "supported_conditional_probability_groups_meet_miss": [sum(value <= 0.05 for value in supported_conditional_differences), sum(value > 0.05 for value in supported_conditional_differences)],
            "unsupported_conditional_group_count": unsupported_group_count,
            "failed_supported_conditional_groups": failed_conditional_groups,
            "conditional_association_similarity_mean_min_max": [float(np.mean(conditional_association_similarities)), float(np.min(conditional_association_similarities)), float(np.max(conditional_association_similarities))] if conditional_association_similarities else None,
            "conditional_association_individual_meet_miss": [sum(value >= 0.90 for value in conditional_association_similarities), sum(value < 0.90 for value in conditional_association_similarities)],
            "strong_joint_pattern_similarity_mean_min_max": [float(np.mean([value["similarity"] for value in source_supported_joint])), float(np.min([value["similarity"] for value in source_supported_joint])), float(np.max([value["similarity"] for value in source_supported_joint]))] if source_supported_joint else None,
            "strong_joint_pattern_individual_meet_miss": [sum(value["similarity"] >= 0.95 for value in source_supported_joint), sum(value["similarity"] < 0.95 for value in source_supported_joint)],
            "failed_strong_joint_patterns_by_seed": failed_joint_patterns,
            "date_column_shape_mean_min_max": [float(np.mean(date_scores)), float(np.min(date_scores)), float(np.max(date_scores))] if date_scores else None,
            "date_column_shape_individual_meet_miss": [sum(value >= 0.90 for value in date_scores), sum(value < 0.90 for value in date_scores)],
            "termination_date_shape_mean_min_max": [float(np.mean(termination_scores)), float(np.min(termination_scores)), float(np.max(termination_scores))] if termination_scores else None,
            "termination_date_shape_individual_meet_miss": [sum(value >= 0.90 for value in termination_scores), sum(value < 0.90 for value in termination_scores)],
            "approved_constraint_violations_total": sum(approved_violations),
            "completion_statuses": dict(Counter(run["completion_status"] for run in items)),
            "total_runtime_seconds": float(sum(run["runtime_seconds"] for run in items)),
        }
    return summaries


def run_suite() -> dict[str, Any]:
    started = time.perf_counter()
    run_records: list[dict[str, Any]] = []
    case_sizes = {"employee": (1000, 2000), "orders": (160, 320), "generalization": (900,)}
    for case, sizes in case_sizes.items():
        source, profile, manager = _source_for_case(case)
        for requested_rows in sizes:
            for seed in SEEDS:
                run_started = time.perf_counter()
                result = SyntheticDataEngine(manager, gateway_client=MockNarrativeGateway()).generate(source, profile, requested_rows, seed=seed)
                record = {
                    "case": case,
                    "source_rows": int(len(source)),
                    "requested_rows": requested_rows,
                    "seed": seed,
                    "completion_status": result.completion_status,
                    "failure_code": result.summary.failure_code,
                    "runtime_seconds": float(time.perf_counter() - run_started),
                    "column_shapes": result.statistical_similarity.get("column_shapes", {}),
                    "column_pair_trends": result.statistical_similarity.get("column_pair_trends", {}),
                    "priority_profile_associations": _association_scores(source, result.dataframe, profile),
                    "conditional_missingness": _conditional_missingness(source, result.dataframe),
                    "joint_missingness_patterns": _joint_patterns(source, result.dataframe),
                    "marginal_missingness_rates": {name: {"source": float(source[name].isna().mean()), "synthetic": float(result.dataframe[name].isna().mean())} for name in source.columns if source[name].isna().any()},
                    "non_null_date_distributions": _date_summaries(source, result.dataframe),
                    "approved_constraint_violations": result.summary.constraint_violations,
                    "validation_results": result.validation_results,
                    "conditional_missingness_model": getattr(result.summary, "conditional_missingness_model", {}),
                    "indicator_diagnostics": {"indicators": result.summary.missingness_indicator_columns, "skips": result.summary.missingness_indicator_skips},
                    "conditional_numeric_summary": result.summary.conditional_distributions,
                    "quality_targets": {"column_shape": result.statistical_similarity.get("column_shape_target"), "pair_trend": result.statistical_similarity.get("pair_trend_target")},
                    "export_authorized": result.export_authorized,
                }
                run_records.append(record)
    privacy = {case: _privacy_holdout(case, 2026) for case in case_sizes}
    return {
        "schema_version": 1,
        "suite": "F5.2 aggregate synthesis benchmark",
        "implementation_root": str(IMPLEMENTATION_ROOT.relative_to(ROOT)) if IMPLEMENTATION_ROOT.is_relative_to(ROOT) else "external_snapshot",
        "implementation_elapsed_seconds": float(time.perf_counter() - started),
        "seeds": list(SEEDS),
        "runs": run_records,
        "summary": _summarize(run_records),
        "privacy_holdout": privacy,
        "artifact_contains_row_data": False,
        "export_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Aggregate JSON output path")
    args = parser.parse_args()
    result = run_suite()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "runs": len(result["runs"]), "privacy_cases": len(result["privacy_holdout"]), "elapsed_seconds": result["implementation_elapsed_seconds"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
