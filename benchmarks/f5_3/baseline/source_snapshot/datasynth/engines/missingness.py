"""Aggregate-only conditional and joint missingness preservation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from datasynth.core.contracts import BusinessRuleCandidate, DatasetProfile
from datasynth.discovery.relationships import _cramers_v


@dataclass(frozen=True)
class _ValueDistribution:
    kind: str
    values: tuple[Any, ...] = ()
    probabilities: tuple[float, ...] = ()
    edges: tuple[float, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def sample(self, rng: np.random.Generator) -> Any:
        if not self.probabilities:
            return None
        index = int(rng.choice(len(self.probabilities), p=np.asarray(self.probabilities)))
        if self.kind == "categorical":
            return self.values[index]
        if len(self.edges) < 2:
            value = self.edges[0] if self.edges else self.minimum
        else:
            low, high = self.edges[index], self.edges[index + 1]
            value = low if high <= low else float(rng.uniform(low, high))
        if value is None:
            return None
        value = float(value)
        if self.minimum is not None:
            value = max(value, self.minimum)
        if self.maximum is not None:
            value = min(value, self.maximum)
        if self.kind == "datetime":
            return pd.Timestamp("1970-01-01") + pd.to_timedelta(int(round(value)), unit="D")
        return value


@dataclass(frozen=True)
class _ConditionalDependency:
    target: str
    parent: str
    probabilities: Mapping[str, float]
    supports: Mapping[str, int]
    strength: float
    value_distributions: Mapping[str, _ValueDistribution]
    fallback_distribution: _ValueDistribution | None


@dataclass(frozen=True)
class _JointDependency:
    targets: tuple[str, str]
    parent: str | None
    pattern_probabilities: Mapping[str, Mapping[tuple[bool, bool], float]]
    supports: Mapping[str, int]
    strength: float
    value_distributions: Mapping[str, Mapping[str, _ValueDistribution]]
    fallback_distributions: Mapping[str, _ValueDistribution | None]


@dataclass(frozen=True)
class _DateOffsetDependency:
    reference: str
    event: str
    edges: tuple[float, ...]
    probabilities: tuple[float, ...]
    reference_edges: tuple[float, ...]
    conditional_histograms: Mapping[int, tuple[tuple[float, ...], tuple[float, ...]]]
    event_values: tuple[float, ...]
    event_probabilities: tuple[float, ...]
    conditional_event_distributions: Mapping[int, tuple[tuple[float, ...], tuple[float, ...]]]
    supported_pairs: int
    minimum: pd.Timestamp
    maximum: pd.Timestamp


@dataclass(frozen=True)
class _ConditionalDateDependency:
    target: str
    condition: str
    condition_value: str
    condition_operator: str | None
    distribution: _ValueDistribution


@dataclass
class ConditionalMissingnessModel:
    """Learn supported masks and value fallbacks from aggregate source statistics.

    This is a deliberately bounded model: at most one categorical parent per target,
    disjoint shared-mask pairs, and aggregate histograms rather than source-row masks.
    """

    min_state_rows: int = 10
    min_group_rows: int = 20
    max_parent_cardinality: int = 20
    minimum_strength: float = 0.15
    joint_strength: float = 0.5
    smoothing_strength: float = 2.0
    max_dependencies: int = 8
    _conditional: list[_ConditionalDependency] = field(default_factory=list, init=False)
    _joint: list[_JointDependency] = field(default_factory=list, init=False)
    _date_offsets: list[_DateOffsetDependency] = field(default_factory=list, init=False)
    _conditional_dates: list[_ConditionalDateDependency] = field(default_factory=list, init=False)
    _mask_managed_targets: set[str] = field(default_factory=set, init=False)
    _protected_targets: set[str] = field(default_factory=set, init=False)
    _conflicts: list[str] = field(default_factory=list, init=False)
    _diagnostics: dict[str, Any] = field(default_factory=dict, init=False)
    _expected_masks: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    _column_kinds: dict[str, str] = field(default_factory=dict, init=False)
    _safe_parent_columns: set[str] = field(default_factory=set, init=False)
    _protected_constraint_columns: set[str] = field(default_factory=set, init=False)

    @classmethod
    def fit(
        cls,
        source: pd.DataFrame,
        profile: DatasetProfile,
        eligible_columns: Mapping[str, str],
        safe_parent_columns: set[str],
        approved_rules: Sequence[BusinessRuleCandidate],
        *,
        min_state_rows: int = 10,
        min_group_rows: int = 20,
        max_parent_cardinality: int = 20,
        minimum_strength: float = 0.15,
        joint_strength: float = 0.5,
        smoothing_strength: float = 2.0,
        max_dependencies: int = 8,
    ) -> "ConditionalMissingnessModel":
        model = cls(
            min_state_rows=min_state_rows,
            min_group_rows=min_group_rows,
            max_parent_cardinality=max_parent_cardinality,
            minimum_strength=minimum_strength,
            joint_strength=joint_strength,
            smoothing_strength=smoothing_strength,
            max_dependencies=max_dependencies,
        )
        model._fit(source, profile, eligible_columns, safe_parent_columns, approved_rules)
        return model

    def _fit(
        self,
        source: pd.DataFrame,
        profile: DatasetProfile,
        eligible_columns: Mapping[str, str],
        safe_parent_columns: set[str],
        approved_rules: Sequence[BusinessRuleCandidate],
    ) -> None:
        self._column_kinds = dict(eligible_columns)
        self._safe_parent_columns = set(safe_parent_columns)
        self._protected_constraint_columns = {
            name for rule in approved_rules for name in rule.referenced_columns
        }
        self._protected_targets = {
            name
            for rule in approved_rules
            if rule.rule_type == "conditional_missingness"
            for name in rule.referenced_columns
            if name in source.columns and name != rule.condition_column
        }
        eligible = {
            name: kind for name, kind in eligible_columns.items()
            if name in source.columns and source[name].isna().any()
            and min(int(source[name].isna().sum()), int(source[name].notna().sum())) >= self.min_state_rows
        }
        safe_parents = [
            name for name in safe_parent_columns
            if name in source.columns
            and 2 <= int(source[name].nunique(dropna=True)) <= self.max_parent_cardinality
            and profile_column(profile, name) is not None
            and profile_column(profile, name).semantic is not None
            and profile_column(profile, name).semantic.sensitivity != "direct_identifier"
            and profile_column(profile, name).semantic.role not in {"free_text", "key", "unknown"}
        ]
        unsupported_group_counts = {
            name: int((source[name].value_counts(dropna=True) < self.min_group_rows).sum())
            for name in safe_parents
            if bool((source[name].value_counts(dropna=True) < self.min_group_rows).any())
        }
        profile_missing_pairs = {
            frozenset(relationship.columns): float(relationship.strength)
            for relationship in profile.relationships
            if relationship.nature == "missingness_association"
            and relationship.strength is not None
            and len(relationship.columns) == 2
        }

        joint_candidates: list[_JointDependency] = []
        targets = sorted(eligible)
        for left_index, left in enumerate(targets):
            for right in targets[left_index + 1:]:
                evidence_strength = profile_missing_pairs.get(frozenset((left, right)))
                if evidence_strength is None or evidence_strength < self.joint_strength:
                    continue
                if left in self._protected_targets or right in self._protected_targets:
                    self._conflicts.append(
                        f"Skipped joint dependency for {left},{right}; an approved hard conditional-missingness rule controls a target."
                    )
                    continue
                left_mask = source[left].isna()
                right_mask = source[right].isna()
                overall = self._pattern_distribution(left_mask, right_mask, None)
                parent, by_parent, supports, conditional_strength = self._conditional_joint(
                    source, left, right, safe_parents
                )
                if parent is not None:
                    pattern_probabilities = {**by_parent, "__global__": overall}
                    strength = max(evidence_strength, conditional_strength)
                else:
                    pattern_probabilities = {"__global__": overall}
                    supports = {"__global__": len(source)}
                    strength = evidence_strength
                value_distributions: dict[str, dict[str, _ValueDistribution]] = {left: {}, right: {}}
                fallback_distributions: dict[str, _ValueDistribution | None] = {
                    left: self._distribution(source[left], eligible[left]),
                    right: self._distribution(source[right], eligible[right]),
                }
                if parent is not None:
                    for parent_key in by_parent:
                        source_group = source[parent].map(self._key).eq(parent_key)
                        if int(source_group.sum()) < self.min_group_rows:
                            continue
                        for target in (left, right):
                            value_distributions[target][parent_key] = self._distribution(
                                source.loc[source_group, target], eligible[target]
                            )
                joint_candidates.append(_JointDependency(
                    targets=(left, right),
                    parent=parent,
                    pattern_probabilities=pattern_probabilities,
                    supports=supports,
                    strength=float(strength),
                    value_distributions=value_distributions,
                    fallback_distributions=fallback_distributions,
                ))

        joint_candidates.sort(key=lambda item: (-item.strength, item.targets))
        used_targets: set[str] = set()
        for candidate in joint_candidates:
            overlap = used_targets.intersection(candidate.targets)
            if overlap:
                self._conflicts.append(
                    f"Overlapping joint missingness candidates for {','.join(sorted(overlap))}; kept the strongest supported pair."
                )
                continue
            if len(self._joint) >= self.max_dependencies:
                self._conflicts.append("Joint dependency limit reached; remaining candidates use marginal fallback.")
                break
            self._joint.append(candidate)
            used_targets.update(candidate.targets)

        conditional_candidates: list[_ConditionalDependency] = []
        for target in sorted(eligible):
            if target in used_targets or target in self._protected_targets:
                continue
            candidates: list[_ConditionalDependency] = []
            for parent in safe_parents:
                if parent == target:
                    continue
                group_counts = source[parent].value_counts(dropna=True)
                supported_values = [value for value, count in group_counts.items() if int(count) >= self.min_group_rows]
                if len(supported_values) < 2:
                    continue
                source_missing = source[target].isna()
                strength = _cramers_v(source_missing, source[parent])
                if strength is None or strength < self.minimum_strength:
                    continue
                global_rate = float(source_missing.mean())
                probabilities: dict[str, float] = {}
                supports: dict[str, int] = {}
                distributions: dict[str, _ValueDistribution] = {}
                for value in supported_values:
                    key = self._key(value)
                    group_mask = source[parent].eq(value).fillna(False)
                    count = int(group_mask.sum())
                    missing = int(source_missing[group_mask].sum())
                    probabilities[key] = (missing + self.smoothing_strength * global_rate) / (count + self.smoothing_strength)
                    supports[key] = count
                    distributions[key] = self._distribution(source[target][group_mask], eligible[target])
                candidates.append(_ConditionalDependency(
                    target=target,
                    parent=parent,
                    probabilities=probabilities,
                    supports=supports,
                    strength=float(strength),
                    value_distributions=distributions,
                    fallback_distribution=self._distribution(source[target], eligible[target]),
                ))
            candidates.sort(key=lambda item: (-item.strength, item.parent))
            if candidates:
                conditional_candidates.append(candidates[0])
                if len(candidates) > 1:
                    ignored = ",".join(item.parent for item in candidates[1:])
                    self._conflicts.append(
                        f"Multiple parent candidates for {target}; selected strongest evidence and ignored: {ignored}."
                    )

        conditional_candidates.sort(key=lambda item: (-item.strength, item.target, item.parent))
        self._conditional = conditional_candidates[:max(0, self.max_dependencies - len(self._joint))]
        if len(conditional_candidates) > len(self._conditional):
            self._conflicts.append("Conditional dependency limit reached; remaining targets use Gaussian Copula indicators.")

        self._date_offsets = self._fit_date_offsets(source, eligible_columns, approved_rules)
        self._conditional_dates = self._fit_conditional_dates(source, eligible_columns, approved_rules)
        self._diagnostics = {
            "method": "aggregate smoothed Bernoulli and joint-pattern distributions; no source-row masks retained",
            "conditional_dependencies": [
                {"target": item.target, "parent": item.parent, "strength": item.strength,
                 "supported_group_count": len(item.probabilities), "minimum_group_rows": min(item.supports.values(), default=0)}
                for item in self._conditional
            ],
            "joint_dependencies": [
                {"targets": list(item.targets), "parent": item.parent, "strength": item.strength,
                 "supported_pattern_group_count": len(item.pattern_probabilities)}
                for item in self._joint
            ],
            "date_offsets": [
                {"reference": item.reference, "event": item.event, "supported_pairs": item.supported_pairs,
                 "supported_reference_group_count": len(item.conditional_event_distributions)}
                for item in self._date_offsets
            ],
            "conditional_date_distributions": [
                {"target": item.target, "condition": item.condition, "method": "aggregate conditional date histogram"}
                for item in self._conditional_dates
            ],
            "conflicts_and_fallbacks": list(self._conflicts),
            "unsupported_source_category_group_counts": unsupported_group_counts,
            "protected_approved_missingness_targets": sorted(self._protected_targets),
            "minimum_state_support": self.min_state_rows,
            "minimum_group_support": self.min_group_rows,
            "minimum_conditional_strength": self.minimum_strength,
            "minimum_joint_strength": self.joint_strength,
            "smoothing_strength": self.smoothing_strength,
        }

    def apply(self, source: pd.DataFrame, output: pd.DataFrame, seed: int | None) -> dict[str, Any]:
        """Sample synthetic masks, fill only null values required to exist, then sample date offsets."""
        rng = np.random.default_rng(None if seed is None else seed + 7919)
        parent_names = {
            item.parent for item in self._conditional
        } | {item.parent for item in self._joint if item.parent is not None}
        rebalanced_parent_counts: dict[str, dict[str, int]] = {}
        for parent in sorted(parent_names):
            if parent not in self._safe_parent_columns or parent in self._protected_constraint_columns:
                continue
            if source[parent].isna().any() or output[parent].isna().any():
                self._conflicts.append(f"Skipped marginal balancing for {parent}; conditioning parent has missing values.")
                continue
            source_counts = source[parent].value_counts(dropna=True)
            if source_counts.empty:
                continue
            categories = list(source_counts.index)
            desired = self._allocate_counts(source_counts.to_numpy(dtype=float) / source_counts.sum(), len(output), rng)
            values = output[parent].astype(object).to_numpy(copy=True)
            current = Counter(value for value in values if pd.notna(value))
            excess: list[Any] = []
            deficits: list[Any] = []
            for category, target_count in zip(categories, desired):
                difference = int(current.get(category, 0) - target_count)
                if difference > 0:
                    candidates = [i for i, value in enumerate(values) if value == category]
                    excess.extend(rng.choice(candidates, size=min(difference, len(candidates)), replace=False).tolist())
                elif difference < 0:
                    deficits.extend([category] * (-difference))
            if len(excess) != len(deficits):
                continue
            rng.shuffle(deficits)
            for position, category in zip(excess, deficits):
                values[int(position)] = category
            output[parent] = pd.Series(values, index=output.index).astype(source[parent].dtype)
            rebalanced_parent_counts[parent] = {
                "source_categories": int(len(categories)),
                "updated_synthetic_rows": int(len(excess)),
            }
        self._diagnostics["conditioning_parent_margin_adjustments"] = rebalanced_parent_counts
        masks: dict[str, np.ndarray] = {}
        for dependency in self._conditional:
            result = np.zeros(len(output), dtype=bool)
            parent_keys = output[dependency.parent].map(self._key)
            for key, positions in parent_keys.groupby(parent_keys, sort=False).groups.items():
                probability = dependency.probabilities.get(str(key))
                if probability is None:
                    # Sparse/unseen synthetic categories use the smoothed global missing rate.
                    global_rate = float(source[dependency.target].isna().mean())
                    probability = global_rate
                local_positions = np.asarray(list(positions), dtype=int)
                missing_count = self._stochastic_count(float(probability), len(local_positions), rng)
                if missing_count:
                    result[rng.choice(local_positions, size=missing_count, replace=False)] = True
            masks[dependency.target] = result

        for dependency in self._joint:
            first, second = dependency.targets
            first_mask = np.zeros(len(output), dtype=bool)
            second_mask = np.zeros(len(output), dtype=bool)
            parent_keys = output[dependency.parent].map(self._key) if dependency.parent else pd.Series(["__global__"] * len(output))
            grouped_positions = {
                str(group_key): np.asarray(list(positions), dtype=int)
                for group_key, positions in parent_keys.groupby(parent_keys, sort=False).groups.items()
            }
            global_probabilities = dependency.pattern_probabilities.get("__global__", {})
            patterns = list(global_probabilities)
            group_probabilities: dict[str, np.ndarray] = {}
            for group_key in grouped_positions:
                probabilities = dependency.pattern_probabilities.get(group_key, global_probabilities)
                vector = np.asarray([probabilities.get(pattern, 0.0) for pattern in patterns], dtype=float)
                if vector.sum() <= 0:
                    vector = np.asarray([global_probabilities.get(pattern, 0.0) for pattern in patterns], dtype=float)
                group_probabilities[group_key] = vector / vector.sum()
            if dependency.parent and patterns:
                target_global = np.asarray([global_probabilities[pattern] for pattern in patterns], dtype=float)
                group_weights = {
                    group_key: len(positions) / max(1, len(output))
                    for group_key, positions in grouped_positions.items()
                }
                for _iteration in range(50):
                    current_global = sum(
                        group_weights[group_key] * group_probabilities[group_key]
                        for group_key in grouped_positions
                    )
                    factors = np.divide(
                        target_global,
                        current_global,
                        out=np.ones_like(target_global),
                        where=current_global > 0,
                    )
                    for group_key, vector in group_probabilities.items():
                        adjusted = vector * factors
                        if adjusted.sum() > 0:
                            group_probabilities[group_key] = adjusted / adjusted.sum()
                    if np.max(np.abs(current_global - target_global)) < 1e-8:
                        break
                desired_group_counts = {
                    group_key: self._allocate_counts(
                        group_probabilities[group_key], len(grouped_positions[group_key]), rng
                    )
                    for group_key in grouped_positions
                }
                desired_global_counts = self._allocate_counts(target_global, len(output), rng)
                # Resolve independent rounding discrepancies by moving low-cost assignments
                # between categories while preserving each parent's group-size total.
                for pattern_index in range(len(patterns)):
                    while sum(counts[pattern_index] for counts in desired_group_counts.values()) < desired_global_counts[pattern_index]:
                        candidates = [
                            group_key for group_key, counts in desired_group_counts.items()
                            if counts.sum() > 0 and np.flatnonzero(counts).size > 1
                        ]
                        if not candidates:
                            break
                        group_key = max(candidates, key=lambda key: len(grouped_positions[key]))
                        donor = int(np.argmax(np.where(np.arange(len(patterns)) == pattern_index, -1, desired_group_counts[group_key])))
                        desired_group_counts[group_key][donor] -= 1
                        desired_group_counts[group_key][pattern_index] += 1
                    while sum(counts[pattern_index] for counts in desired_group_counts.values()) > desired_global_counts[pattern_index]:
                        candidates = [
                            group_key for group_key, counts in desired_group_counts.items()
                            if counts[pattern_index] > 0
                        ]
                        if not candidates:
                            break
                        group_key = max(candidates, key=lambda key: desired_group_counts[key][pattern_index])
                        receivers = np.arange(len(patterns)) != pattern_index
                        receiver = int(np.argmax(np.where(receivers, group_probabilities[group_key], -1)))
                        desired_group_counts[group_key][pattern_index] -= 1
                        desired_group_counts[group_key][receiver] += 1
                group_probabilities = {
                    group_key: counts.astype(float) / max(1, int(counts.sum()))
                    for group_key, counts in desired_group_counts.items()
                }
            for group_key, positions in grouped_positions.items():
                probabilities = group_probabilities[group_key]
                if not patterns:
                    first_missing = float(source[first].isna().mean())
                    second_missing = float(source[second].isna().mean())
                    first_count = self._stochastic_count(first_missing, len(positions), rng)
                    second_count = self._stochastic_count(second_missing, len(positions), rng)
                    if first_count:
                        first_mask[rng.choice(positions, size=first_count, replace=False)] = True
                    if second_count:
                        second_mask[rng.choice(positions, size=second_count, replace=False)] = True
                else:
                    counts = self._allocate_counts(probabilities, len(positions), rng)
                    labels = np.repeat(np.arange(len(patterns)), counts)
                    rng.shuffle(labels)
                    for position, label in zip(positions, labels):
                        first_mask[position], second_mask[position] = patterns[int(label)]
            masks[first] = first_mask
            masks[second] = second_mask

        self._expected_masks = {name: values.copy() for name, values in masks.items()}
        self._mask_managed_targets = set(masks)
        repaired_values = 0
        for name, mask in masks.items():
            values = output[name].astype(object).copy()
            values.loc[mask] = np.nan
            distribution_by_group: Mapping[str, _ValueDistribution] = {}
            fallback: _ValueDistribution | None = None
            dependency = next((item for item in self._conditional if item.target == name), None)
            parent_name: str | None = None
            if dependency is not None:
                distribution_by_group = dependency.value_distributions
                fallback = dependency.fallback_distribution
                parent_name = dependency.parent
            else:
                joint = next((item for item in self._joint if name in item.targets), None)
                if joint is not None:
                    parent_name = joint.parent
                    distribution_by_group = joint.value_distributions.get(name, {})
                    fallback = joint.fallback_distributions.get(name)
            missing_to_fill = np.flatnonzero(~mask & values.isna().to_numpy())
            for position in missing_to_fill:
                group_key = self._key(output.iloc[position][parent_name]) if parent_name else "__global__"
                distribution = distribution_by_group.get(group_key) or fallback
                if distribution is None:
                    continue
                value = distribution.sample(rng)
                if value is not None:
                    values.iloc[position] = value
                    repaired_values += 1
            output[name] = values

        date_offset_updates: dict[str, int] = {}
        conditional_date_updates: dict[str, int] = {}
        for dependency in self._conditional_dates:
            condition = output[dependency.condition].astype("string")
            matches = condition.eq(dependency.condition_value).fillna(False)
            if dependency.condition_operator == "!=":
                matches = condition.ne(dependency.condition_value).fillna(False)
            rows_to_fill = np.flatnonzero(matches.to_numpy() & output[dependency.target].isna().to_numpy())
            for position in rows_to_fill:
                value = dependency.distribution.sample(rng)
                if value is not None:
                    output.iloc[position, output.columns.get_loc(dependency.target)] = value
            conditional_date_updates[f"{dependency.target}|{dependency.condition}"] = int(len(rows_to_fill))

        for dependency in self._date_offsets:
            reference = pd.to_datetime(output[dependency.reference], errors="coerce", format="mixed", dayfirst=True)
            event = pd.to_datetime(output[dependency.event], errors="coerce", format="mixed", dayfirst=True)
            positions = np.flatnonzero(
                reference.notna().to_numpy()
                & event.notna().to_numpy()
                & (not dependency.event in self._mask_managed_targets)
            )
            updated = 0
            grouped_positions: dict[int, list[int]] = {}
            for position in positions:
                reference_days = reference.iloc[position].value / 86_400_000_000_000
                group_index = int(np.searchsorted(dependency.reference_edges[1:-1], reference_days, side="right"))
                grouped_positions.setdefault(group_index, []).append(int(position))
            for group_index, group_positions in grouped_positions.items():
                group_positions.sort(key=lambda position: reference.iloc[position].value)
                conditional = dependency.conditional_histograms.get(group_index)
                edges, probabilities = conditional if conditional is not None else (dependency.edges, dependency.probabilities)
                event_distribution = dependency.conditional_event_distributions.get(group_index)
                event_values, event_probabilities = event_distribution if event_distribution is not None else (
                    dependency.event_values, dependency.event_probabilities
                )
                phase = float(rng.random())
                for rank, position in enumerate(group_positions):
                    reference_days = reference.iloc[position].value / 86_400_000_000_000
                    quantile = (rank + phase) / len(group_positions)
                    sampled_event_day = self._sample_aggregate_event_day(
                        event_values, event_probabilities, reference_days,
                        dependency.maximum.value / 86_400_000_000_000, rng, quantile=quantile
                    )
                    if sampled_event_day is None:
                        index = int(rng.choice(len(probabilities), p=np.asarray(probabilities)))
                        low, high = edges[index], edges[index + 1]
                        duration = low if high <= low else float(rng.uniform(low, high))
                        candidate = reference.iloc[position] + pd.to_timedelta(int(round(duration)), unit="D")
                    else:
                        candidate = pd.Timestamp("1970-01-01") + pd.to_timedelta(int(round(sampled_event_day)), unit="D")
                    candidate = min(max(candidate, dependency.minimum), dependency.maximum)
                    output.iloc[position, output.columns.get_loc(dependency.event)] = candidate
                    updated += 1
            date_offset_updates[f"{dependency.reference}|{dependency.event}"] = updated

        mask_integrity = {
            name: int(np.count_nonzero(output[name].isna().to_numpy() != mask))
            for name, mask in self._expected_masks.items()
        }
        self._diagnostics["filled_non_null_values_from_aggregate_distribution"] = repaired_values
        self._diagnostics["conditional_date_filled_rows"] = conditional_date_updates
        self._diagnostics["date_offset_updated_rows"] = date_offset_updates
        self._diagnostics["mask_changes_immediately_after_sampling"] = mask_integrity
        self._diagnostics["mask_changes_after_enforcement"] = mask_integrity
        self._diagnostics["mask_integrity_preserved"] = all(value == 0 for value in mask_integrity.values())
        return self.diagnostics

    def update_integrity_after_repairs(self, output: pd.DataFrame) -> dict[str, Any]:
        mask_integrity = {
            name: int(np.count_nonzero(output[name].isna().to_numpy() != mask))
            for name, mask in self._expected_masks.items()
        }
        self._diagnostics["mask_changes_after_enforcement"] = mask_integrity
        self._diagnostics["mask_integrity_preserved"] = all(value == 0 for value in mask_integrity.values())
        return self.diagnostics

    @property
    def diagnostics(self) -> dict[str, Any]:
        return dict(self._diagnostics)

    def _conditional_joint(
        self,
        source: pd.DataFrame,
        first: str,
        second: str,
        safe_parents: Sequence[str],
    ) -> tuple[str | None, dict[str, dict[tuple[bool, bool], float]], dict[str, int], float]:
        best: tuple[float, str, dict[str, dict[tuple[bool, bool], float]], dict[str, int]] | None = None
        first_mask, second_mask = source[first].isna(), source[second].isna()
        pattern_series = pd.Series([self._pattern_key(a, b) for a, b in zip(first_mask, second_mask)], index=source.index)
        global_distribution = self._pattern_distribution(first_mask, second_mask, None)
        pattern_lookup = {self._pattern_key(*key): key for key in global_distribution}
        for parent in safe_parents:
            if parent in {first, second}:
                continue
            counts = source[parent].value_counts(dropna=True)
            values = [value for value, count in counts.items() if int(count) >= self.min_group_rows]
            if len(values) < 2:
                continue
            strength = _cramers_v(pattern_series, source[parent])
            if strength is None or strength < self.minimum_strength:
                continue
            grouped: dict[str, dict[tuple[bool, bool], float]] = {}
            supports: dict[str, int] = {}
            for value in values:
                group_mask = source[parent].eq(value).fillna(False)
                n = int(group_mask.sum())
                keys = [pattern_lookup[item] for item in pattern_series[group_mask].tolist()]
                observed = Counter(keys)
                denom = n + self.smoothing_strength
                grouped[self._key(value)] = {
                    pattern: (observed.get(pattern, 0) + self.smoothing_strength * global_distribution.get(pattern, 0.0)) / denom
                    for pattern in global_distribution
                }
                supports[self._key(value)] = n
            if best is None or strength > best[0]:
                best = (float(strength), parent, grouped, supports)
        if best is None:
            return None, {}, {}, 0.0
        return best[1], best[2], best[3], best[0]

    def _pattern_distribution(
        self,
        first: pd.Series,
        second: pd.Series,
        mask: pd.Series | None,
    ) -> dict[tuple[bool, bool], float]:
        values = [self._pattern_key(a, b) for a, b in zip(first, second)]
        if mask is not None:
            values = [value for value, keep in zip(values, mask) if keep]
        counts = Counter(values)
        total = max(1, len(values))
        observed_patterns = sorted(counts)
        baseline = {pattern: counts[pattern] / total for pattern in observed_patterns}
        denominator = total + self.smoothing_strength
        return {
            pattern: (counts[pattern] + self.smoothing_strength * baseline[pattern]) / denominator
            for pattern in observed_patterns
        }

    def _distribution(self, series: pd.Series, kind: str) -> _ValueDistribution | None:
        values = series.dropna()
        if values.empty:
            return None
        if kind in {"categorical", "discrete_numeric", "boolean"}:
            counts = values.value_counts(dropna=True, sort=False)
            categories = tuple(counts.index.tolist())
            probabilities = tuple((counts.to_numpy(dtype=float) / float(counts.sum())).tolist())
            return _ValueDistribution(kind="categorical", values=categories, probabilities=probabilities)
        if kind == "datetime":
            dates = pd.to_datetime(values, errors="coerce", format="mixed", dayfirst=True).dropna()
            nanoseconds = dates.astype("datetime64[ns]").astype("int64")
            numbers = nanoseconds.to_numpy(dtype=float) / 86_400_000_000_000
        else:
            numbers = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
        numbers = numbers[np.isfinite(numbers)]
        if not len(numbers):
            return None
        if kind == "datetime":
            bins = min(128, max(1, int(np.sqrt(len(numbers)) * 4)))
        else:
            bins = min(20, max(1, int(np.sqrt(len(numbers)))))
        counts, edges = np.histogram(numbers, bins=bins)
        if len(edges) < 2:
            edges = np.asarray([numbers[0], numbers[0]])
            probabilities = np.asarray([1.0])
        else:
            probabilities = counts.astype(float) / float(counts.sum())
        return _ValueDistribution(
            kind=kind,
            probabilities=tuple(probabilities.tolist()),
            edges=tuple(edges.tolist()),
            minimum=float(np.min(numbers)),
            maximum=float(np.max(numbers)),
        )

    @staticmethod
    def _stochastic_count(probability: float, size: int, rng: np.random.Generator) -> int:
        expected = min(1.0, max(0.0, probability)) * size
        count = int(np.floor(expected))
        return min(size, count + int(rng.random() < expected - count))

    @staticmethod
    def _allocate_counts(probabilities: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
        expected = probabilities * size
        counts = np.floor(expected).astype(int)
        remainder = int(size - counts.sum())
        fractions = expected - counts
        if remainder > 0 and fractions.sum() > 0:
            counts += rng.multinomial(remainder, fractions / fractions.sum())
        return counts

    def _fit_date_offsets(
        self,
        source: pd.DataFrame,
        eligible_columns: Mapping[str, str],
        approved_rules: Sequence[BusinessRuleCandidate],
    ) -> list[_DateOffsetDependency]:
        offsets: list[_DateOffsetDependency] = []
        for rule in approved_rules:
            if rule.rule_type != "date_ordering" or len(rule.referenced_columns) != 2 or rule.operator not in {None, "<="}:
                continue
            reference, event = rule.referenced_columns
            if eligible_columns.get(reference) != "datetime" or eligible_columns.get(event) != "datetime":
                continue
            reference_dates = pd.to_datetime(source[reference], errors="coerce", format="mixed", dayfirst=True)
            event_dates = pd.to_datetime(source[event], errors="coerce", format="mixed", dayfirst=True)
            valid = reference_dates.notna() & event_dates.notna()
            if int(valid.sum()) < self.min_group_rows:
                continue
            durations = (event_dates[valid] - reference_dates[valid]).dt.total_seconds().to_numpy(dtype=float) / 86400
            if rule.operator == "<=" and np.any(durations < 0):
                durations = durations[durations >= 0]
            if len(durations) < self.min_group_rows:
                continue
            bins = min(128, max(1, int(np.sqrt(len(durations)) * 4)))
            counts, edges = np.histogram(durations, bins=bins)
            probabilities = counts.astype(float) / float(counts.sum())
            reference_days = reference_dates[valid].astype("datetime64[ns]").astype("int64").to_numpy(dtype=float) / 86_400_000_000_000
            reference_group_count = min(5, max(1, len(reference_days) // self.min_group_rows))
            reference_quantiles = np.linspace(0.0, 1.0, reference_group_count + 1)
            reference_edges = np.unique(np.quantile(reference_days, reference_quantiles))
            conditional_histograms: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}
            event_days = event_dates[valid].astype("datetime64[ns]").astype("int64").to_numpy(dtype=float) / 86_400_000_000_000
            event_values, event_counts = np.unique(np.rint(event_days).astype(int), return_counts=True)
            event_probabilities = event_counts.astype(float) / float(event_counts.sum())
            conditional_event_distributions: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}
            if len(reference_edges) >= 3:
                group_ids = np.searchsorted(reference_edges[1:-1], reference_days, side="right")
                for group_index in np.unique(group_ids):
                    group_durations = durations[group_ids == group_index]
                    group_event_days = event_days[group_ids == group_index]
                    if len(group_durations) < self.min_group_rows or len(group_event_days) < self.min_group_rows:
                        continue
                    group_bins = min(128, max(1, int(np.sqrt(len(group_durations)) * 4)))
                    group_counts, group_edges = np.histogram(group_durations, bins=group_bins)
                    group_probabilities = group_counts.astype(float) / float(group_counts.sum())
                    conditional_histograms[int(group_index)] = (
                        tuple(group_edges.tolist()), tuple(group_probabilities.tolist())
                    )
                    event_group_values, event_group_counts = np.unique(np.rint(group_event_days).astype(int), return_counts=True)
                    event_group_probabilities = event_group_counts.astype(float) / float(event_group_counts.sum())
                    conditional_event_distributions[int(group_index)] = (
                        tuple(event_group_values.astype(float).tolist()), tuple(event_group_probabilities.tolist())
                    )
            minimum = event_dates[valid].min()
            maximum = event_dates[valid].max()
            offsets.append(_DateOffsetDependency(
                reference=reference,
                event=event,
                edges=tuple(edges.tolist()),
                probabilities=tuple(probabilities.tolist()),
                reference_edges=tuple(reference_edges.tolist()),
                conditional_histograms=conditional_histograms,
                event_values=tuple(event_values.astype(float).tolist()),
                event_probabilities=tuple(event_probabilities.tolist()),
                conditional_event_distributions=conditional_event_distributions,
                supported_pairs=int(len(durations)),
                minimum=minimum,
                maximum=maximum,
            ))
        return offsets

    @staticmethod
    def _sample_aggregate_event_day(
        values: Sequence[float],
        probabilities: Sequence[float],
        lower: float,
        upper: float,
        rng: np.random.Generator,
        *,
        quantile: float | None = None,
    ) -> float | None:
        event_days = np.asarray(values, dtype=float)
        weights = np.asarray(probabilities, dtype=float)
        supported = (event_days >= np.ceil(lower)) & (event_days <= np.floor(upper))
        if not supported.any():
            return None
        event_days = event_days[supported]
        weights = weights[supported]
        weights /= weights.sum()
        if quantile is None:
            index = int(rng.choice(len(event_days), p=weights))
        else:
            index = min(int(np.searchsorted(np.cumsum(weights), quantile, side="right")), len(event_days) - 1)
        return float(event_days[index])

    def _fit_conditional_dates(
        self,
        source: pd.DataFrame,
        eligible_columns: Mapping[str, str],
        approved_rules: Sequence[BusinessRuleCandidate],
    ) -> list[_ConditionalDateDependency]:
        dependencies: list[_ConditionalDateDependency] = []
        for rule in approved_rules:
            if rule.rule_type != "conditional_missingness" or rule.expected_missing is not False:
                continue
            condition = str(rule.condition_column)
            target = next((name for name in rule.referenced_columns if name != condition), None)
            if target is None or eligible_columns.get(target) != "datetime" or condition not in source:
                continue
            condition_values = source[condition].astype("string")
            matches = condition_values.eq(str(rule.condition_value)).fillna(False)
            if rule.condition_operator == "!=":
                matches = condition_values.ne(str(rule.condition_value)).fillna(False)
            values = source.loc[matches, target].dropna()
            if len(values) < self.min_group_rows:
                continue
            distribution = self._distribution(values, "datetime")
            if distribution is None:
                continue
            dependencies.append(_ConditionalDateDependency(
                target=target,
                condition=condition,
                condition_value=str(rule.condition_value),
                condition_operator=rule.condition_operator,
                distribution=distribution,
            ))
        return dependencies

    @staticmethod
    def _kind_for_series(series: pd.Series) -> str:
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            return "datetime"
        if pd.api.types.is_numeric_dtype(series.dtype):
            return "numeric"
        return "categorical"

    @staticmethod
    def _key(value: Any) -> str:
        if pd.isna(value):
            return "__missing_parent__"
        return str(value)

    @staticmethod
    def _pattern_key(first_missing: Any, second_missing: Any) -> tuple[bool, bool]:
        return bool(first_missing), bool(second_missing)


def profile_column(profile: DatasetProfile, name: str) -> Any:
    return next((column for column in profile.columns if column.name == name), None)
