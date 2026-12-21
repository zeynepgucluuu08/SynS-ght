"""Deterministic, local-only sensitive-data pattern discovery."""

from __future__ import annotations

import ipaddress
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import pandas as pd

from datasynth.core.contracts import SensitiveFinding

_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w-]|\.(?=\w))", re.IGNORECASE),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}\b", re.IGNORECASE),
    "tckn_candidate": re.compile(r"(?<!\d)\d{11}(?!\d)"),
    "vkn_candidate": re.compile(r"(?<!\d)\d{10}(?!\d)"),
    "phone_candidate": re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)"),
    "ip_candidate": re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)"),
    "ipv6_candidate": re.compile(r"(?<![\w:])(?:[A-F0-9]{0,4}:){2,7}[A-F0-9]{0,4}(?![\w:])", re.IGNORECASE),
    "credit_card_candidate": re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
}

_HEADER_TERMS: dict[str, tuple[str, ...]] = {
    "potential_name": ("name", "firstname", "lastname", "fullname", "first_name", "last_name", "ad", "soyad", "isim", "adi"),
    "potential_address": ("address", "street", "postal", "postcode", "addressline", "adres", "mahalle", "cadde", "sokak", "posta_kodu"),
    "potential_personal_identifier": ("tckn", "nationalid", "personalid", "identitynumber", "passport", "kimlik", "pasaport"),
    "potential_business_identifier": ("vkn", "taxid", "taxnumber", "companyid", "businessid", "verginumarasi", "vergino"),
    "potential_quasi_identifier": ("age", "birth", "dob", "gender", "sex", "city", "region", "location", "zipcode", "department", "yas", "dogum", "cinsiyet", "sehir", "il", "ilce"),
}


def _normalize_header(value: object) -> str:
    return re.sub(r"[^a-z0-9ğüşöçıİ]+", "", str(value).casefold())


def _header_matches(header_value: object, term: str) -> bool:
    normalized_header = _normalize_header(header_value)
    normalized_term = _normalize_header(term)
    if len(normalized_term) <= 2:
        tokens = re.findall(r"[a-z0-9ğüşöçıİ]+", str(header_value).casefold())
        return normalized_header == normalized_term or normalized_term in tokens
    return normalized_term in normalized_header


def _is_tckn(value: str) -> bool:
    if not re.fullmatch(r"[1-9]\d{10}", value):
        return False
    digits = [int(char) for char in value]
    odd = sum(digits[0:9:2])
    even = sum(digits[1:8:2])
    return (7 * odd - even) % 10 == digits[9] and sum(digits[:10]) % 10 == digits[10]


def _is_vkn(value: str) -> bool:
    if not re.fullmatch(r"\d{10}", value):
        return False
    digits = [int(char) for char in value]
    total = 0
    for index, digit in enumerate(digits[:9]):
        unmodded = digit + (9 - index)
        shifted = unmodded % 10
        transformed = (shifted * (2 ** (9 - index))) % 9
        if transformed == 0 and unmodded != 0:
            transformed = 9
        total += transformed
    return (10 - total % 10) % 10 == digits[9]


def _is_iban(value: str) -> bool:
    compact = re.sub(r"\s+", "", value).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(char) - 55) if char.isalpha() else char for char in rearranged)
    remainder = 0
    for char in expanded:
        remainder = (remainder * 10 + int(char)) % 97
    return remainder == 1


def _luhn(value: str) -> bool:
    digits = [int(char) for char in re.sub(r"[ -]", "", value)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


@dataclass(frozen=True)
class SensitiveSpan:
    start: int
    end: int
    category: str
    validation_status: str
    confidence: float


def detect_sensitive_spans(value: str) -> list[SensitiveSpan]:
    """Return local deterministic spans with no persisted or logged raw values."""
    findings: list[SensitiveSpan] = []
    for match in _PATTERNS["email"].finditer(value):
        findings.append(SensitiveSpan(match.start(), match.end(), "email", "validated", 1.0))
    for key, positive, suspected, validator in (
        ("iban", "iban", "suspected_iban", _is_iban),
        ("tckn_candidate", "tckn", "suspected_tckn", _is_tckn),
        ("vkn_candidate", "vkn", "suspected_vkn", _is_vkn),
        ("credit_card_candidate", "credit_card", "suspected_credit_card", _luhn),
    ):
        for match in _PATTERNS[key].finditer(value):
            valid = validator(match.group())
            findings.append(SensitiveSpan(match.start(), match.end(), positive if valid else suspected, "validated" if valid else "review_required", 1.0 if valid else 0.4))
    for match in _PATTERNS["phone_candidate"].finditer(value):
        digits = re.sub(r"\D", "", match.group())
        # A plain digit run is ambiguous with national/tax identifiers and card numbers.
        if 10 <= len(digits) <= 15 and re.search(r"[+ ()-]", match.group()) and not re.fullmatch(r"0+", digits):
            findings.append(SensitiveSpan(match.start(), match.end(), "telephone", "validated", 0.9))
    for match in _PATTERNS["ip_candidate"].finditer(value):
        try:
            ipaddress.ip_address(match.group())
        except ValueError:
            findings.append(SensitiveSpan(match.start(), match.end(), "suspected_ip_address", "review_required", 0.4))
        else:
            findings.append(SensitiveSpan(match.start(), match.end(), "ip_address", "validated", 1.0))
    for match in _PATTERNS["ipv6_candidate"].finditer(value):
        try:
            ipaddress.ip_address(match.group())
        except ValueError:
            continue
        findings.append(SensitiveSpan(match.start(), match.end(), "ip_address", "validated", 1.0))
    return sorted(findings, key=lambda span: (span.start, span.end, span.category))


def _findings_for_value(value: str) -> list[tuple[str, str, float]]:
    return [
        (span.category, value[span.start:span.end], span.confidence)
        for span in detect_sensitive_spans(value)
    ]


def discover_sensitive_content(frame: pd.DataFrame) -> tuple[list[SensitiveFinding], list[dict[str, Any]]]:
    """Find checksummed/patterned values and report semantic candidates unresolved.

    Findings contain row positions and counts only; matched raw values are never retained.
    """
    grouped: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"rows": set(), "occurrences": 0, "patterns": set(), "whole_cells": 0})
    unresolved: list[dict[str, Any]] = []
    for column in frame.columns:
        matching_semantics = [kind for kind, terms in _HEADER_TERMS.items() if any(_header_matches(column, term) for term in terms)]
        for semantic in matching_semantics:
            classification = "potential_quasi_identifier" if semantic == "potential_quasi_identifier" else "unresolved_semantic"
            unresolved.append({"column": str(column), "classification": classification, "reason": f"Header suggests {semantic.removeprefix('potential_').replace('_', ' ')}; deterministic discovery cannot confirm semantics."})
            if semantic != "potential_quasi_identifier":
                grouped[(str(column), semantic)]["patterns"].add("header_semantics")
        for row_position, raw in enumerate(frame[column].tolist()):
            if pd.isna(raw):
                continue
            text = str(raw)
            for category, matched, _confidence in _findings_for_value(text):
                entry = grouped[(str(column), category)]
                entry["rows"].add(row_position)
                entry["occurrences"] += 1
                entry["patterns"].add(category)
                if matched == text.strip():
                    entry["whole_cells"] += 1

    findings = [
        SensitiveFinding(
            column=column,
            category=category,
            classification=(
                "unresolved_semantic"
                if category.startswith("potential_")
                else "suspected_sensitive"
                if category.startswith("suspected_")
                else "confirmed_pattern"
            ),
            occurrences=data["occurrences"],
            sample_size=len(data["rows"]),
            row_positions=sorted(data["rows"]),
            evidence={
                "validator": "header_hint" if category.startswith("potential_") else
                "candidate_only" if category.startswith("suspected_") else
                "checksum" if category in {"tckn", "vkn", "iban", "credit_card"} else "syntax",
                "ownership_verified": False,
                "matched_values_retained": False,
                "whole_cell_matches": data["whole_cells"],
            },
        )
        for (column, category), data in sorted(grouped.items())
    ]
    for column in frame.columns:
        non_missing = frame[column].dropna()
        if len(non_missing) and non_missing.astype(str).str.len().ge(40).any():
            unresolved.append({"column": str(column), "classification": "unresolved_semantic", "reason": "Long-form text may contain names, addresses, or other sensitive entities not covered by deterministic patterns."})
    return findings, unresolved
