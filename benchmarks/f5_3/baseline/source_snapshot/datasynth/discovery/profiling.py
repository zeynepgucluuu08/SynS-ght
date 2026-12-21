"""Deterministic per-column summaries separated into measured and inferred facts."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from datasynth.core.contracts import ColumnProfile

_IDENTIFIER_TERMS = ("id", "identifier", "key", "code", "number", "no", "uuid", "ref", "kod", "numara", "kimlik")
_DATE_SHAPE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}-\d{2}-\d{2}t", re.IGNORECASE)


def _python_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _numeric_values(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _parse_dates(series: pd.Series) -> pd.Series:
    non_missing = series.dropna()
    if non_missing.empty:
        return pd.to_datetime(series, errors="coerce")
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    string_values = non_missing.astype(str)
    date_like = string_values.str.contains(_DATE_SHAPE).mean()
    if date_like < 0.8:
        return pd.to_datetime(pd.Series([pd.NaT] * len(series), index=series.index), errors="coerce")
    return pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=True)


def _identifier_hint(name: object, values: pd.Series, unique_count: int, count: int) -> bool:
    normalized = re.sub(r"[^a-z0-9ğüşöçıİ]", "", str(name).casefold())
    hinted = any(term in normalized for term in _IDENTIFIER_TERMS)
    strings = values.dropna().astype(str)
    leading_zero = bool(len(strings) and strings.str.match(r"^0\d+$").mean() >= 0.5)
    unique_like = count > 0 and unique_count / count >= 0.95 and not pd.api.types.is_numeric_dtype(values)
    return hinted or leading_zero or unique_like


def profile_columns(frame: pd.DataFrame) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    row_count = len(frame)
    for name in frame.columns:
        series = frame[name]
        missing_count = int(series.isna().sum())
        non_missing = series.dropna()
        unique_count = int(non_missing.nunique(dropna=True))
        count = len(non_missing)
        physical_dtype = str(series.dtype)
        python_types = {type(value).__name__ for value in non_missing.tolist()}
        mixed_type = len(python_types) > 1
        numeric = _numeric_values(series)
        numeric_success = int(numeric.notna().sum())
        date_values = _parse_dates(series)
        date_success = int(date_values.notna().sum())
        is_identifier = _identifier_hint(name, non_missing, unique_count, count)

        if count == 0:
            inferred_type = "unknown"
        elif pd.api.types.is_bool_dtype(series):
            inferred_type = "boolean"
        elif date_success == count and date_success > 0 and (pd.api.types.is_datetime64_any_dtype(series) or non_missing.astype(str).str.contains(_DATE_SHAPE).mean() >= 0.8):
            inferred_type = "datetime"
        elif numeric_success == count and not is_identifier:
            inferred_type = "numeric"
        elif is_identifier:
            inferred_type = "identifier"
        else:
            inferred_type = "categorical" if unique_count <= min(100, max(20, int(count * 0.5))) else "text"

        categories = None
        if inferred_type in {"categorical", "boolean"}:
            categories = {str(key): int(value) for key, value in non_missing.astype(str).value_counts(dropna=False).head(500).items()}
        numeric_stats: dict[str, Any] = {}
        if inferred_type == "numeric" and numeric_success:
            numeric_valid = numeric.dropna()
            quantiles = numeric_valid.quantile([0.0, 0.25, 0.5, 0.75, 1.0])
            numeric_stats = {
                "min": _python_value(numeric_valid.min()),
                "max": _python_value(numeric_valid.max()),
                "mean": _python_value(numeric_valid.mean()),
                "std": _python_value(numeric_valid.std()),
                "quantiles": {str(float(q)): _python_value(value) for q, value in quantiles.items()},
            }
        date_stats: dict[str, Any] = {}
        if inferred_type == "datetime" and date_success:
            valid_dates = date_values.dropna()
            date_stats = {
                "min": valid_dates.min().isoformat(),
                "max": valid_dates.max().isoformat(),
                "span_days": int((valid_dates.max() - valid_dates.min()).days),
                "distinct_years": int(valid_dates.dt.year.nunique()),
                "distinct_months": int(valid_dates.dt.to_period("M").nunique()),
            }

        roles: list[str] = []
        if is_identifier:
            roles.append("candidate_identifier")
        if inferred_type in {"categorical", "boolean"}:
            roles.append("candidate_categorical")
        if inferred_type == "text":
            roles.append("candidate_free_text")
        if inferred_type == "numeric" and unique_count <= min(50, max(10, int(count * 0.2))):
            roles.append("candidate_categorical")

        measured: dict[str, Any] = {
            "missing_count": missing_count,
            "missing_ratio": missing_count / row_count if row_count else 0.0,
            "unique_count": unique_count,
            "cardinality": unique_count / count if count else 0.0,
            "constant": bool(count > 0 and unique_count <= 1),
            "mixed_type": mixed_type,
            "observed_python_types": sorted(python_types),
        }
        inferred_mixed_representation = bool(
            count > 0 and 0 < numeric_success < count and len(python_types) == 1 and "str" in python_types
        )
        if numeric_stats:
            measured["numeric_summary"] = numeric_stats
        if categories is not None:
            measured["categorical_frequencies"] = categories
        if date_stats:
            measured["date_characteristics"] = date_stats
        if count and inferred_type in {"text", "categorical", "identifier"}:
            lengths = non_missing.astype(str).str.len()
            measured["text_length_distribution"] = {
                "min": int(lengths.min()),
                "max": int(lengths.max()),
                "mean": float(lengths.mean()),
                "p50": float(lengths.quantile(0.5)),
                "p95": float(lengths.quantile(0.95)),
            }

        profiles.append(
            ColumnProfile(
                name=str(name),
                dtype=physical_dtype,
                nullable=missing_count > 0,
                measured=measured,
                inferred={
                    "data_type": inferred_type,
                    "role_candidates": roles,
                    "mixed_type": mixed_type or inferred_mixed_representation,
                },
            )
        )
    return profiles
