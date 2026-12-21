"""Local measurement and bounded calibration for approved statistical targets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from datasynth.core.contracts import FidelityTarget

MINIMUM_SUPPORT = 10


def _numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    return values.where(np.isfinite(values))


def _eligible(frame: pd.DataFrame, target: FidelityTarget) -> tuple[pd.Series, int]:
    if target.kind == "numeric_mean":
        valid = _numeric(frame[target.value_column]).notna()
        return valid, int((~valid).sum())
    assert target.condition_column is not None and target.condition_operator is not None
    condition = frame[target.condition_column]
    if target.condition_operator == "==" and isinstance(target.condition_value, str):
        text = condition.astype("string")
        known = text.notna()
        selected = text.eq(target.condition_value).fillna(False)
    else:
        numeric = _numeric(condition)
        known = numeric.notna()
        threshold = float(str(target.condition_value))
        compare = {">": numeric.gt, ">=": numeric.ge, "<": numeric.lt, "<=": numeric.le, "==": numeric.eq}
        selected = compare[target.condition_operator](threshold)
    present = frame[target.value_column].notna()
    return known & selected & present, int((~known | (selected & ~present)).sum())


def measure(frame: pd.DataFrame, target: FidelityTarget) -> dict[str, Any]:
    valid, excluded_missing = _eligible(frame, target)
    values = frame.loc[valid, target.value_column]
    denominator = len(values)
    value = None
    if denominator >= MINIMUM_SUPPORT:
        value = float(_numeric(values).mean()) if target.kind == "numeric_mean" else float(values.astype("string").eq(target.category_value).mean())
    return {"value": value, "denominator": denominator, "missing_or_invalid_excluded": excluded_missing,
            "outside_subgroup": len(frame) - denominator - excluded_missing}


def report_target(source: pd.DataFrame, output: pd.DataFrame, target: FidelityTarget) -> dict[str, Any]:
    baseline, actual = measure(source, target), measure(output, target)
    source_value, actual_value = baseline["value"], actual["value"]
    measurable = source_value is not None and actual_value is not None
    delta = actual_value - target.target_value if measurable else None
    return {"target_id": target.target_id, "kind": target.kind, "target": target.target_value,
            "tolerance": target.tolerance, "minimum_support": MINIMUM_SUPPORT,
            "source": baseline, "output": actual, "difference_from_target": delta,
            "difference_from_source": actual_value - source_value if measurable else None,
            "status": "unmeasurable" if delta is None else "met" if abs(delta) <= target.tolerance + 1e-12 else "missed"}


def calibrate(source: pd.DataFrame, output: pd.DataFrame, target: FidelityTarget, rng: np.random.Generator) -> None:
    """Change only eligible output values; never fill missing cells or use raw rows as donors."""
    if report_target(source, output, target)["status"] != "missed":
        return
    valid, _ = _eligible(output, target)
    source_valid, _ = _eligible(source, target)
    name = target.value_column
    if target.kind == "numeric_mean":
        baseline = _numeric(source.loc[source_valid, name])
        lower, upper = float(baseline.min()), float(baseline.max())
        if not lower <= target.target_value <= upper:
            return
        values = _numeric(output.loc[valid, name]).to_numpy()
        integral = pd.api.types.is_integer_dtype(source[name].dtype)
        if integral:
            # Exact integer-domain calibration when aggregate rounding permits it.
            values = np.rint(values)
        lo, hi = lower - float(values.max()), upper - float(values.min())
        for _ in range(40):
            shift = (lo + hi) / 2
            candidate = np.clip(values + shift, lower, upper)
            if candidate.mean() < target.target_value:
                lo = shift
            else:
                hi = shift
        adjusted = np.clip(values + (lo + hi) / 2, lower, upper)
        if integral:
            rounded = np.floor(adjusted)
            count = int(round(adjusted.sum())) - int(rounded.sum())
            if count > 0:
                rounded[np.argsort(-(adjusted - rounded), kind="stable")[:count]] += 1
            adjusted = rounded.astype(output[name].dtype if isinstance(output[name].dtype, np.dtype) else np.int64)
        output.loc[valid, name] = adjusted
        return

    observed = source.loc[source_valid, name].dropna()
    observed_matches = observed.astype("string").eq(target.category_value)
    current = output.loc[valid, name]
    matches = current.astype("string").eq(target.category_value)
    delta = int(round(len(current) * target.target_value)) - int(matches.sum())
    donors = observed.loc[observed_matches if delta > 0 else ~observed_matches]
    if not delta or donors.empty:
        return
    candidates = current.index[~matches if delta > 0 else matches]
    distribution = donors.value_counts(normalize=True)
    selected = rng.choice(candidates, size=min(abs(delta), len(candidates)), replace=False)
    output.loc[selected, name] = rng.choice(distribution.index.to_numpy(), size=len(selected), p=distribution.to_numpy())
