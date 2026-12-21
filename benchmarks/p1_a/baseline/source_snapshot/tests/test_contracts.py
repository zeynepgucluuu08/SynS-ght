"""Tests for shared Pydantic contracts."""

import pytest
from pydantic import ValidationError

from datasynth.core.contracts import (
    ColumnProfile,
    ColumnRelationship,
    DatasetProfile,
    GenerationResult,
)


def test_dataset_profile_serializes_minimal_metadata_and_allows_extensions() -> None:
    profile = DatasetProfile(
        row_count=1000,
        columns=[ColumnProfile(name="age", dtype="int64", nullable=False, semantic_type="age")],
        relationships=[ColumnRelationship(columns=["age", "salary"], kind="correlation", strength=0.7)],
        locale_hint="tr-EN",
    )

    serialized = profile.model_dump()
    assert serialized["row_count"] == 1000
    assert serialized["columns"][0]["semantic_type"] == "age"
    assert serialized["relationships"][0]["strength"] == 0.7
    assert serialized["locale_hint"] == "tr-EN"
    assert profile.model_dump_json()


def test_profile_rejects_invalid_counts_and_relationship_strength() -> None:
    with pytest.raises(ValidationError):
        DatasetProfile(row_count=-1, columns=[])
    with pytest.raises(ValidationError):
        ColumnRelationship(columns=["age", "salary"], kind="correlation", strength=1.5)


def test_generation_result_has_independent_default_metadata() -> None:
    first = GenerationResult(records=[{"employee_id": "EMP-00001"}], engine="synthetic")
    second = GenerationResult(records=[], engine="anonymization")

    first.metadata["seed"] = 42
    assert first.records == [{"employee_id": "EMP-00001"}]
    assert first.metadata == {"seed": 42}
    assert second.metadata == {}
