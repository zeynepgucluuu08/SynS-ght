"""Private in-memory category values for validated rule checks."""

from __future__ import annotations

import pandas as pd

from datasynth.core.contracts import DatasetProfile

_PROTECTED_ROLES = {"direct_identifier", "key", "quasi_identifier", "free_text", "unknown"}
_PROTECTED_SENSITIVITIES = {"direct_identifier", "personal_data", "quasi_identifier", "unknown"}


def local_safe_category_values(frame: pd.DataFrame, profile: DatasetProfile) -> dict[str, set[str]]:
    """Return locally held categories only for resolved, non-identifying dimensions.

    Category literals are derived from the source frame on demand and are never
    stored in the serialized profile. Business-sensitive categories remain local
    to rule validation; personal, identifying, unresolved, and narrative fields
    are excluded.
    """
    protected_columns = {finding.column for finding in profile.sensitive_findings}
    result: dict[str, set[str]] = {}
    for column in profile.columns:
        name = column.name
        if name not in frame.columns or name in protected_columns:
            continue
        if column.inferred.get("data_type") not in {"categorical", "boolean"}:
            continue
        semantic = column.semantic
        if semantic is None:
            continue
        if semantic.role in _PROTECTED_ROLES or semantic.sensitivity in _PROTECTED_SENSITIVITIES:
            continue
        result[name] = set(frame[name].dropna().astype(str).unique())
    return result
