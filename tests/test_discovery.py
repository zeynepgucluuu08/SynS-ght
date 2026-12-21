"""F1 ingestion, profiling, sensitive discovery, and relationship tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook
from pydantic import ValidationError

from datasynth.core.contracts import DatasetProfile
from datasynth.discovery import DatasetInputError, discover_dataset, load_dataset, profile_dataframe
from datasynth.discovery.sensitive import _is_iban, _is_tckn, _is_vkn
from tests.fixtures.employee_dataset import generate_employee_dataset
from tests.fixtures.order_dataset import generate_order_dataset

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _ground_truth(filename: str) -> dict:
    return json.loads((FIXTURE_DIR / filename).read_text(encoding="utf-8"))


def _predicted_rows(profile: DatasetProfile, category: str) -> set[tuple[str, int]]:
    return {
        (finding.column, row_position)
        for finding in profile.sensitive_findings
        if finding.category == category and finding.classification == "confirmed_pattern"
        for row_position in finding.row_positions
    }


def _annotated_rows(frame: pd.DataFrame, annotation: dict) -> set[tuple[str, int]]:
    expected: set[tuple[str, int]] = set()
    for column in annotation.get("columns", []):
        expected.update((column, index) for index, value in enumerate(frame[column]) if pd.notna(value))
    marker = annotation.get("embedded_marker")
    if marker:
        for column in frame.columns:
            for index, value in enumerate(frame[column]):
                if pd.notna(value) and marker in str(value):
                    expected.add((str(column), index))
    for index in annotation.get("embedded_rows", []):
        # An embedded-row annotation applies to free-text columns, regardless of naming.
        text_columns = [column for column in frame.columns if frame[column].dtype == object and any(len(str(value)) > 40 for value in frame[column].dropna())]
        expected.update((str(column), index) for column in text_columns)
    return expected


def _assert_annotated_precision_recall(frame: pd.DataFrame, profile: DatasetProfile, truth: dict) -> dict[str, dict[str, float | int]]:
    metrics: dict[str, dict[str, float | int]] = {}
    for category, annotation in truth["sensitive_annotations"].items():
        actual = _annotated_rows(frame, annotation)
        predicted = _predicted_rows(profile, category)
        true_positive = len(actual & predicted)
        false_positive = len(predicted - actual)
        false_negative = len(actual - predicted)
        metrics[category] = {
            "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0,
            "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
        }
    return metrics


def test_employee_fixture_profile_is_valid_and_preserves_input() -> None:
    source = generate_employee_dataset()
    before = source.copy(deep=True)
    before_attrs = source.attrs.copy()
    profile = profile_dataframe(source, source_name="employees.csv")

    assert isinstance(profile, DatasetProfile)
    assert profile.row_count == 1000
    assert profile.metadata["column_order"] == source.columns.tolist()
    assert source.equals(before)
    assert source.attrs == before_attrs
    assert [column.name for column in profile.columns] == source.columns.tolist()
    by_name = {column.name: column for column in profile.columns}
    assert by_name["employee_id"].inferred["data_type"] == "identifier"
    assert by_name["salary"].inferred["data_type"] == "numeric"
    assert by_name["hire_date"].inferred["data_type"] == "datetime"
    assert by_name["phone"].measured["missing_count"] > 0
    assert any("name" in finding["reason"] for finding in profile.unresolved_findings)
    assert any(
        finding.category == "potential_name" and finding.classification == "unresolved_semantic"
        for finding in profile.sensitive_findings
    )
    assert profile.warnings


def test_pii_detection_metrics_against_employee_annotations() -> None:
    frame = generate_employee_dataset()
    profile = profile_dataframe(frame)
    metrics = _assert_annotated_precision_recall(frame, profile, _ground_truth("employee_ground_truth.json"))

    assert metrics["email"]["precision"] == 1.0
    assert metrics["email"]["recall"] == 1.0
    assert metrics["telephone"]["precision"] == 1.0
    assert metrics["telephone"]["recall"] == 1.0


def test_order_fixture_proves_domain_independence_and_reports_metrics() -> None:
    frame = generate_order_dataset()
    profile = profile_dataframe(frame)
    truth = _ground_truth("order_ground_truth.json")
    metrics = _assert_annotated_precision_recall(frame, profile, truth)

    assert profile.row_count == truth["row_count"]
    assert profile.metadata["column_order"] == frame.columns.tolist()
    assert metrics["email"]["precision"] == 1.0 and metrics["email"]["recall"] == 1.0
    for category in ("telephone", "tckn", "vkn", "iban", "ip_address", "credit_card"):
        assert metrics[category]["precision"] == 1.0, (category, metrics[category])
        assert metrics[category]["recall"] == 1.0, (category, metrics[category])

    relation_keys = {(item.kind, tuple(item.columns)) for item in profile.relationships}
    for expected in truth["expected_statistical_relationships"]:
        assert (expected["kind"], tuple(expected["columns"])) in relation_keys
    for expected in truth["expected_candidate_relationships"]:
        relationship_kind = "candidate_functional_dependency" if expected["kind"] == "functional_dependency" else "candidate_date_ordering"
        assert (relationship_kind, tuple(expected["columns"])) in relation_keys
    assert any(item.kind == "correlation_ratio_eta" and set(item.columns) == {"item_family", "unit_cost"} for item in profile.relationships)
    assert any(item.kind == "missingness_dependency" and set(item.columns) == {"dispatched_on", "campaign_code"} for item in profile.relationships)
    assert not any(item.kind == "candidate_functional_dependency" and "order_ref" in item.columns for item in profile.relationships)
    assert any(item.get("column") == "contact_note" and item["classification"] == "unresolved_semantic" for item in profile.unresolved_findings)


def test_invalid_check_digits_are_suspected_not_confirmed() -> None:
    assert _is_tckn("10000000146")
    assert not _is_tckn("12345678901")
    assert _is_vkn("1234567899")
    assert not _is_vkn("1234567890")
    assert _is_iban("TR330006100519786457841326")
    frame = pd.DataFrame({"note": ["Invalid TCKN 12345678901, card 4111111111111112, IP 999.1.1.1"]})
    profile = profile_dataframe(frame)

    confirmed = {(item.category, item.classification) for item in profile.sensitive_findings}
    assert ("suspected_tckn", "suspected_sensitive") in confirmed
    assert ("suspected_credit_card", "suspected_sensitive") in confirmed
    assert ("suspected_ip_address", "suspected_sensitive") in confirmed
    assert not any(item.classification == "confirmed_pattern" for item in profile.sensitive_findings)


def test_ipv6_is_validated_and_reported_as_ip_address() -> None:
    profile = profile_dataframe(pd.DataFrame({"note": ["Endpoint 2001:db8::1."]}))
    assert ("ip_address", "confirmed_pattern") in {
        (item.category, item.classification) for item in profile.sensitive_findings
    }


def test_empty_constant_mixed_and_missing_columns_are_handled() -> None:
    frame = pd.DataFrame(
        {
            "empty": pd.Series([None, None, None], dtype=object),
            "constant": ["same", "same", "same"],
            "mixed": pd.Series([1, "two", None], dtype=object),
            "optional": [1.0, None, 3.0],
        }
    )
    profile = profile_dataframe(frame)
    columns = {column.name: column for column in profile.columns}

    assert columns["empty"].measured["missing_count"] == 3
    assert columns["empty"].inferred["data_type"] == "unknown"
    assert columns["constant"].measured["constant"] is True
    assert columns["mixed"].measured["mixed_type"] is True
    assert columns["optional"].measured["missing_ratio"] == pytest.approx(1 / 3)
    assert all(item.strength is None or 0 <= item.strength <= 1 for item in profile.relationships)


def test_csv_delimiters_encodings_duplicate_headers_and_leading_zeroes(tmp_path: Path) -> None:
    source = tmp_path / "sample.csv"
    source.write_bytes("kod;değer;değer\n0012;İzmir;test\n0007;Bursa;örnek\n".encode("cp1254"))
    loaded = load_dataset(source)

    assert loaded.columns.tolist() == ["kod", "değer", "değer__2"]
    assert loaded["kod"].tolist() == ["0012", "0007"]
    assert loaded.attrs["datasynth_ingestion"]["encoding"] == "cp1254"
    assert loaded.attrs["datasynth_ingestion"]["delimiter"] == ";"
    assert any("Duplicate header" in warning for warning in loaded.attrs["datasynth_ingestion"]["warnings"])

    mixed_path = tmp_path / "mixed.csv"
    mixed_path.write_text("key;value\n0001;12\n0002;not-a-number\n", encoding="utf-8")
    mixed_profile = discover_dataset(mixed_path)
    mixed_column = next(column for column in mixed_profile.columns if column.name == "value")
    assert mixed_column.inferred["mixed_type"] is True


def test_numeric_text_measures_are_not_misclassified_as_identifiers_and_csv_xlsx_agree(tmp_path: Path) -> None:

    rows = [
        {
            "claim_id": f"{index + 1:06d}",
            "customer_id": f"{index // 2 + 1:06d}",
            "parts_cost": f"{index * 10 + 100:.2f}",
            "labor_cost": f"{index * 5 + 50:.2f}",
            "claim_amount": f"{index * 15 + 150:.2f}",
            "paid_amount": "" if index >= 28 else f"{index * 12 + 120:.2f}",
        }
        for index in range(30)
    ]
    csv_path = tmp_path / "numeric_text.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(list(rows[0]))
    for row in rows:
        sheet.append([
            int(row["claim_id"]),
            int(row["customer_id"]),
            float(row["parts_cost"]),
            float(row["labor_cost"]),
            float(row["claim_amount"]),
            None if not row["paid_amount"] else float(row["paid_amount"]),
        ])
    for row_index in range(2, len(rows) + 2):
        sheet.cell(row=row_index, column=1).number_format = "000000"
        sheet.cell(row=row_index, column=2).number_format = "000000"
    xlsx_path = tmp_path / "numeric_text.xlsx"
    workbook.save(xlsx_path)

    csv_profile = discover_dataset(csv_path)
    xlsx_profile = discover_dataset(xlsx_path)
    csv_columns = {column.name: column for column in csv_profile.columns}
    xlsx_columns = {column.name: column for column in xlsx_profile.columns}

    for name in ("parts_cost", "labor_cost", "claim_amount", "paid_amount"):
        assert csv_columns[name].inferred["data_type"] == "numeric"
        assert xlsx_columns[name].inferred["data_type"] == "numeric"
    for columns in (csv_columns, xlsx_columns):
        assert columns["claim_id"].inferred["data_type"] == "identifier"
        assert "candidate_identifier" in columns["claim_id"].inferred["role_candidates"]
        assert columns["customer_id"].inferred["data_type"] == "identifier"
        assert columns["paid_amount"].measured["missing_count"] == 2

    for profile in (csv_profile, xlsx_profile):
        cost_relationship = next(
            item for item in profile.relationships
            if item.kind == "spearman" and set(item.columns) == {"parts_cost", "labor_cost"}
        )
        assert cost_relationship.evidence["rho"] == pytest.approx(1.0)
        assert cost_relationship.sample_size == 30
        paid_relationship = next(
            item for item in profile.relationships
            if item.kind == "spearman" and set(item.columns) == {"parts_cost", "paid_amount"}
        )
        assert paid_relationship.sample_size == 28


def test_numeric_strings_use_value_evidence_not_identifier_header_tokens() -> None:
    profile = profile_dataframe(pd.DataFrame({
        "claim_id": ["100001", "100002", "100003"],
        "account": ["000101", "000102", "000103"],
        "paid_amount": ["101.50", "202.75", "303.25"],
    }))
    columns = {column.name: column for column in profile.columns}

    assert columns["claim_id"].inferred["data_type"] == "numeric"
    renamed = profile_dataframe(pd.DataFrame({"neutral": ["100001", "100002", "100003"]}))
    assert renamed.columns[0].inferred["data_type"] == columns["claim_id"].inferred["data_type"]
    assert "candidate_identifier" not in columns["claim_id"].inferred["role_candidates"]
    assert columns["account"].inferred["data_type"] == "identifier"
    assert columns["paid_amount"].inferred["data_type"] == "numeric"


def test_xlsx_preserves_zero_format_and_rejects_multiple_sheets(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Records"
    sheet.append(["reference", "amount"])
    sheet.append([12, 4.5])
    sheet["A2"].number_format = "000000"
    single_path = tmp_path / "single.xlsx"
    workbook.save(single_path)

    loaded = load_dataset(single_path)
    assert loaded.loc[0, "reference"] == "000012"
    assert loaded.loc[0, "amount"] == 4.5

    workbook.create_sheet("Second")
    multi_path = tmp_path / "multi.xlsx"
    workbook.save(multi_path)
    with pytest.raises(DatasetInputError, match="single-sheet"):
        load_dataset(multi_path)


def test_unsupported_invalid_and_malformed_inputs_are_reported(tmp_path: Path) -> None:
    unsupported = tmp_path / "data.json"
    unsupported.write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetInputError, match="Unsupported input"):
        load_dataset(unsupported)

    invalid = tmp_path / "invalid.xlsx"
    invalid.write_bytes(b"not an xlsx archive")
    with pytest.raises(DatasetInputError, match="Invalid XLSX"):
        load_dataset(invalid)

    malformed = tmp_path / "malformed.csv"
    malformed.write_text("a,b\n1,2,3\n", encoding="utf-8")
    with pytest.raises(DatasetInputError, match="Invalid CSV"):
        load_dataset(malformed)


def test_short_or_constant_data_does_not_fabricate_relationship_scores() -> None:
    profile = profile_dataframe(pd.DataFrame({"left": [1, 1, None], "right": ["x", "x", "x"]}))
    assert profile.relationships == []
    assert profile.candidate_constraints == []
