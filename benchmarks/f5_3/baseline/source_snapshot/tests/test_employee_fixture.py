"""Tests for the deterministic fictional employee fixture."""

import json
from datetime import date
from pathlib import Path

from tests.fixtures.employee_dataset import COLUMNS, generate_employee_dataset

GROUND_TRUTH_PATH = Path(__file__).parent / "fixtures" / "employee_ground_truth.json"


def _ground_truth() -> dict:
    return json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))


def test_generator_is_deterministic_and_matches_declared_shape() -> None:
    expected = _ground_truth()
    first = generate_employee_dataset()
    second = generate_employee_dataset()

    assert first.equals(second)
    assert len(first) == expected["row_count"]
    assert first.columns.tolist() == COLUMNS == expected["columns"]


def test_fixture_obeys_ground_truth_constraints() -> None:
    expected = _ground_truth()
    data = generate_employee_dataset()
    constraints = expected["invariants"]

    assert data["employee_id"].is_unique is True
    assert data["email"].is_unique is True
    assert data["age"].between(*constraints["age_range_inclusive"]).all()
    assert (data["salary"] >= constraints["salary_minimum"]).all()
    assert data["performance_score"].dropna().between(*constraints["performance_score_range_inclusive"]).all()
    assert (data["hire_date"] <= constraints["hire_date_not_after_reference_date"]).all()

    terminated = data["employment_status"].eq("terminated")
    assert data.loc[terminated, "termination_date"].notna().all()
    assert data.loc[~terminated, "termination_date"].isna().all()
    for hire_date, termination_date in data.loc[terminated, ["hire_date", "termination_date"]].itertuples(index=False):
        assert date.fromisoformat(termination_date) > date.fromisoformat(hire_date)


def test_fixture_contains_repeated_entities_missing_values_and_bilingual_artificial_pii() -> None:
    expected = _ground_truth()
    data = generate_employee_dataset()
    categories = expected["expected_categories"]

    for column, values in categories.items():
        assert set(data[column].unique()) == set(values)
    assert any(data[column].isna().any() for column in expected["intended_missing_columns"])
    assert all(data[column].nunique() < len(data) for column in expected["repeated_entity_columns"])

    notes = data["employee_note"].dropna()
    assert any(note.startswith(expected["note_language_prefixes"][0]) for note in notes)
    assert any(note.startswith(expected["note_language_prefixes"][1]) for note in notes)
    assert any(expected["artificial_pii_markers"][0] in note for note in notes)
    assert any(expected["artificial_pii_markers"][1] in note for note in notes)


def test_different_seed_changes_generated_records() -> None:
    assert not generate_employee_dataset(seed=42).equals(generate_employee_dataset(seed=7))
