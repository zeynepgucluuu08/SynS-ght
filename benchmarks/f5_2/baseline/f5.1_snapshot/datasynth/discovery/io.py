"""Local CSV/XLSX ingestion with explicit format and parse diagnostics."""

from __future__ import annotations

import csv
import io
import re
from zipfile import BadZipFile
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException


class DatasetInputError(ValueError):
    """Raised when an input is unsupported or cannot be parsed safely."""


_DELIMITERS = [",", ";", "\t", "|"]
_ENCODINGS = ["utf-8-sig", "utf-8", "cp1254", "latin-1"]


def _read_bytes(source: str | Path | bytes | bytearray | BinaryIO) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DatasetInputError(f"Input file does not exist: {path.name}")
        return path.read_bytes(), path.name
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "<memory>"
    if hasattr(source, "read"):
        name = Path(str(getattr(source, "name", "<memory>"))).name
        content = source.read()
        if isinstance(content, str):
            content = content.encode("utf-8")
        if not isinstance(content, (bytes, bytearray)):
            raise DatasetInputError("Input stream must provide bytes or text.")
        return bytes(content), name
    raise DatasetInputError("Unsupported input; provide a CSV/XLSX path, bytes, or binary stream.")


def _unique_headers(headers: list[object]) -> tuple[list[str], list[str]]:
    seen: dict[str, int] = {}
    result: list[str] = []
    warnings: list[str] = []
    for index, value in enumerate(headers):
        base = "" if value is None else str(value)
        if not base.strip():
            base = f"unnamed_{index + 1}"
            warnings.append(f"Blank header at position {index + 1} was named {base!r}.")
        occurrence = seen.get(base, 0) + 1
        seen[base] = occurrence
        name = base if occurrence == 1 else f"{base}__{occurrence}"
        if occurrence > 1:
            warnings.append(f"Duplicate header {base!r} at position {index + 1} was disambiguated as {name!r}.")
        result.append(name)
    return result, warnings


def _csv_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:30])
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(_DELIMITERS)).delimiter
    except csv.Error:
        counts = {delimiter: sample.splitlines()[0].count(delimiter) for delimiter in _DELIMITERS}
        delimiter = max(counts, key=counts.get)
        if counts[delimiter] == 0:
            raise DatasetInputError("Could not detect a supported CSV delimiter.")
        return delimiter


def _load_csv(data: bytes) -> tuple[pd.DataFrame, dict[str, object]]:
    decoded: str | None = None
    encoding: str | None = None
    for candidate in _ENCODINGS:
        try:
            decoded = data.decode(candidate)
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    if decoded is None or not decoded.strip():
        raise DatasetInputError("CSV is empty or uses an unsupported text encoding.")
    delimiter = _csv_delimiter(decoded)
    try:
        parsed_rows = list(csv.reader(io.StringIO(decoded), delimiter=delimiter, strict=True))
        headers_raw = parsed_rows[0]
        if not headers_raw:
            raise DatasetInputError("CSV has no header row.")
        for row_number, row in enumerate(parsed_rows[1:], start=2):
            if row and len(row) != len(headers_raw):
                raise DatasetInputError(f"Invalid CSV input: row {row_number} has {len(row)} fields; expected {len(headers_raw)}.")
        headers, warnings = _unique_headers(headers_raw)
        frame = pd.read_csv(
            io.StringIO(decoded),
            sep=delimiter,
            header=None,
            skiprows=1,
            names=headers,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            engine="python",
            on_bad_lines="error",
        )
    except DatasetInputError:
        raise
    except (csv.Error, pd.errors.ParserError, StopIteration, ValueError) as exc:
        raise DatasetInputError(f"Invalid CSV input: {exc}") from exc
    frame = frame.replace(r"^\s*$", pd.NA, regex=True)
    return frame, {"format": "csv", "encoding": encoding, "delimiter": delimiter, "warnings": warnings}


def _excel_cell_value(cell: object) -> object:
    value = cell.value
    if value is None:
        return pd.NA
    number_format = getattr(cell, "number_format", "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if re.fullmatch(r"0+", number_format or "") and float(value).is_integer():
            return f"{int(value):0{len(number_format)}d}"
    return value


def _load_xlsx(data: bytes) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except (InvalidFileException, OSError, ValueError, KeyError, BadZipFile) as exc:
        raise DatasetInputError(f"Invalid XLSX input: {exc}") from exc
    try:
        sheet_names = workbook.sheetnames
        if len(sheet_names) != 1:
            raise DatasetInputError("Only single-sheet XLSX workbooks are supported.")
        worksheet = workbook[sheet_names[0]]
        rows = worksheet.iter_rows(values_only=False)
        try:
            header_cells = next(rows)
        except StopIteration as exc:
            raise DatasetInputError("XLSX sheet is empty.") from exc
        headers, warnings = _unique_headers([cell.value for cell in header_cells])
        records: list[list[object]] = []
        for row_number, cells in enumerate(rows, start=2):
            values = [_excel_cell_value(cell) for cell in cells]
            if len(values) > len(headers):
                if any(value is not pd.NA and pd.notna(value) for value in values[len(headers):]):
                    raise DatasetInputError(f"XLSX row {row_number} contains values beyond the header width.")
                values = values[: len(headers)]
            records.append(values + [pd.NA] * (len(headers) - len(values)))
        frame = pd.DataFrame(records, columns=headers, dtype=object)
        frame = frame.dropna(how="all").reset_index(drop=True)
        return frame, {"format": "xlsx", "sheet_name": sheet_names[0], "warnings": warnings}
    finally:
        workbook.close()


def load_dataset(source: str | Path | bytes | bytearray | BinaryIO) -> pd.DataFrame:
    """Load one CSV or single-sheet XLSX, preserving values as far as source permits."""
    data, name = _read_bytes(source)
    suffix = Path(name).suffix.casefold()
    if suffix == ".csv" or (name == "<memory>" and not data.startswith(b"PK\x03\x04")):
        frame, metadata = _load_csv(data)
    elif suffix == ".xlsx" or (name == "<memory>" and data.startswith(b"PK\x03\x04")):
        frame, metadata = _load_xlsx(data)
    else:
        raise DatasetInputError(f"Unsupported input type {suffix or '(no extension)'}; use CSV or XLSX.")
    if frame.empty and len(frame.columns) == 0:
        raise DatasetInputError("The dataset has no columns.")
    metadata["source_name"] = name
    frame.attrs["datasynth_ingestion"] = metadata
    return frame
