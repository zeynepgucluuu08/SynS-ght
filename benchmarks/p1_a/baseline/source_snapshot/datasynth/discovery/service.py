"""Public deterministic dataset discovery entry point for F1."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd

from datasynth.core.contracts import DatasetProfile
from datasynth.discovery.io import DatasetInputError, _unique_headers, load_dataset
from datasynth.discovery.profiling import profile_columns
from datasynth.discovery.relationships import discover_relationships
from datasynth.discovery.sensitive import discover_sensitive_content


def profile_dataframe(frame: pd.DataFrame, *, source_name: str | None = None) -> DatasetProfile:
    """Profile a dataframe without changing it or retaining raw sensitive matches."""
    if not isinstance(frame, pd.DataFrame):
        raise DatasetInputError("Discovery expects a pandas DataFrame or a supported CSV/XLSX input.")
    working = frame.copy(deep=True)
    headers, header_warnings = _unique_headers(list(working.columns))
    working.columns = headers

    ingestion = dict(working.attrs.get("datasynth_ingestion", {}))
    warnings = list(ingestion.pop("warnings", [])) + header_warnings
    profiles = profile_columns(working)
    sensitive_findings, unresolved = discover_sensitive_content(working)
    relationships, constraints = discover_relationships(working, profiles)
    if not sensitive_findings:
        warnings.append("No supported pattern matches found; this is not evidence that the dataset is free of sensitive data.")
    warnings.append("Deterministic patterns cannot reliably classify names, addresses, or all context-dependent sensitive content.")

    return DatasetProfile(
        row_count=len(working),
        columns=profiles,
        relationships=relationships,
        metadata={
            **ingestion,
            "source_name": source_name or ingestion.get("source_name"),
            "column_count": len(working.columns),
            "column_order": headers,
            "discovery_method": "deterministic_local",
            "llm_enrichment_ready": True,
        },
        sensitive_findings=sensitive_findings,
        candidate_constraints=constraints,
        unresolved_findings=unresolved,
        warnings=warnings,
    )


def discover_dataset(source: pd.DataFrame | str | Path | bytes | bytearray | BinaryIO) -> DatasetProfile:
    """Load supported tabular input if needed, then create the unified validated profile."""
    if isinstance(source, pd.DataFrame):
        return profile_dataframe(source)
    frame = load_dataset(source)
    source_name = frame.attrs.get("datasynth_ingestion", {}).get("source_name")
    return profile_dataframe(frame, source_name=source_name)
