"""Application-level safeguards and artifact-specific release helpers."""

from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from datasynth.core.contracts import ColumnSemantics, DatasetContext, DiscoveryCoverage, SemanticEvidence
from datasynth.discovery import profile_dataframe
from datasynth.discovery.io import DatasetInputError, load_dataset
from datasynth.discovery.semantic import dataset_fingerprint


@dataclass(frozen=True)
class UploadLimits:
    max_upload_bytes: int = 10 * 1024 * 1024
    max_expanded_xlsx_bytes: int = 64 * 1024 * 1024
    max_rows: int = 10_000
    max_columns: int = 100
    max_zip_ratio: int = 100


def load_limited_upload(name: str, data: bytes, limits: UploadLimits = UploadLimits()) -> pd.DataFrame:
    """Apply byte and XLSX expansion limits before parsing, then bound table shape."""
    if len(data) > limits.max_upload_bytes:
        raise DatasetInputError("Dosya boyutu izin verilen uygulama sınırını aşıyor.")
    if not data:
        raise DatasetInputError("Dosya boş.")
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                entries = archive.infolist()
                expanded = sum(item.file_size for item in entries)
                largest_ratio = max((item.file_size / max(item.compress_size, 1) for item in entries), default=0)
                if expanded > limits.max_expanded_xlsx_bytes or largest_ratio > limits.max_zip_ratio:
                    raise DatasetInputError("XLSX açılmış içerik sınırını aşıyor; dosya güvenli biçimde işlenmedi.")
                if len(entries) > 2_000:
                    raise DatasetInputError("XLSX çok fazla bileşen içeriyor.")
        except zipfile.BadZipFile as exc:
            raise DatasetInputError("XLSX arşivi geçersiz.") from exc
    parse_started = time.perf_counter()
    frame = load_dataset(io.BytesIO(data))
    frame.attrs.setdefault("datasynth_ingestion", {})["file_parsing_ms"] = (time.perf_counter() - parse_started) * 1000
    frame.attrs["datasynth_ingestion"]["source_name"] = Path(name).name
    _enforce_shape(frame, limits)
    return frame


def _enforce_shape(frame: pd.DataFrame, limits: UploadLimits) -> None:
    if len(frame) > limits.max_rows:
        raise DatasetInputError(f"Satır sınırı aşıldı (en fazla {limits.max_rows:,}).")
    if len(frame.columns) > limits.max_columns:
        raise DatasetInputError(f"Sütun sınırı aşıldı (en fazla {limits.max_columns}).")
    if frame.empty or not len(frame.columns):
        raise DatasetInputError("Veri kümesi boş.")


def split_training_holdout(frame: pd.DataFrame, *, seed: int = 2026, holdout_fraction: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split before profiling or fitting; holdout records are never passed to engines."""
    if not 0.05 <= holdout_fraction <= 0.40:
        raise ValueError("holdout_fraction must be between 0.05 and 0.40.")
    holdout_count = max(1, int(round(len(frame) * holdout_fraction)))
    if len(frame) - holdout_count < 10 or holdout_count < 5:
        raise ValueError("Sentez değerlendirmesi için en az 10 eğitim ve 5 ayrılmış satır gerekir.")
    order = np.random.default_rng(seed).permutation(len(frame))
    holdout_positions = order[:holdout_count]
    training_positions = order[holdout_count:]
    training = frame.iloc[training_positions].copy(deep=True).reset_index(drop=True)
    holdout = frame.iloc[holdout_positions].copy(deep=True).reset_index(drop=True)
    training.attrs = dict(frame.attrs)
    holdout.attrs = dict(frame.attrs)
    return training, holdout


def add_holdout_evidence(generated: Any, training: pd.DataFrame, holdout: pd.DataFrame, profile: Any,
                         *, seed: int = 2026, max_output_sample: int = 256,
                         max_reference_sample: int = 512, max_features: int = 20) -> dict[str, Any]:
    """Screen the exact final artifact against untouched holdout rows using bounded mixed-type distances."""
    output = generated.dataframe
    candidates = [
        column.name for column in profile.columns
        if column.name in training and column.name in output and column.name in holdout
        and column.semantic is not None
        and column.semantic.role not in {"direct_identifier", "free_text", "key"}
        and column.semantic.sensitivity != "direct_identifier"
    ][:max_features]
    if not candidates or holdout.empty or training.empty or output.empty:
        raise ValueError("Sentez gizlilik taraması için desteklenen karşılaştırma alanı yok.")

    rng = np.random.default_rng(seed)
    out_positions = np.arange(len(output))
    train_positions = np.arange(len(training))
    held_positions = np.arange(len(holdout))
    if len(out_positions) > max_output_sample:
        out_positions = np.sort(rng.choice(out_positions, max_output_sample, replace=False))
    if len(train_positions) > max_reference_sample:
        train_positions = np.sort(rng.choice(train_positions, max_reference_sample, replace=False))
    if len(held_positions) > max_reference_sample:
        held_positions = np.sort(rng.choice(held_positions, max_reference_sample, replace=False))

    synthetic = output.iloc[out_positions][candidates].reset_index(drop=True)
    training_reference = training.iloc[train_positions][candidates].reset_index(drop=True)
    holdout_reference = holdout.iloc[held_positions][candidates].reset_index(drop=True)
    train_distances = _distance_matrix(synthetic, training_reference)
    holdout_distances = _distance_matrix(synthetic, holdout_reference)
    ratios = train_distances.min(axis=1) / np.maximum(holdout_distances.min(axis=1), 1e-8)
    ratio = float(np.median(ratios))
    # Predeclared heuristic; this bounded screen is not a formal privacy guarantee.
    risk = "low" if ratio >= 0.80 else "elevated" if ratio >= 0.50 else "high"
    evidence = {
        "available": True,
        "fit_excluded_holdout": True,
        "training_holdout_separated": True,
        "train_rows": len(training),
        "holdout_rows": len(holdout),
        "metric": "median-nearest-training-to-holdout-distance-ratio",
        "median_distance_ratio": ratio,
        "risk": risk,
        "risk_threshold_documentation": "Fixed heuristic before scoring: low >= 0.80; elevated >= 0.50 and < 0.80; high < 0.50. Mixed-type Gower-like normalized distance; bounded deterministic samples. This is not a formal privacy guarantee.",
        "training_source_sha256": dataset_fingerprint(training),
        "profile_sha256": _profile_digest(profile),
        "generated_output_sha256": dataset_fingerprint(output),
        "holdout_sha256": dataset_fingerprint(holdout),
        "split_method": f"Seeded random row split; seed={seed}; holdout_fraction={len(holdout) / (len(training) + len(holdout)):.6f}",
        "sampled_output_rows": len(synthetic),
        "sampled_training_rows": len(training_reference),
        "sampled_holdout_rows": len(holdout_reference),
        "feature_count": len(candidates),
    }
    generated.summary.nearest_neighbor_privacy = evidence
    return evidence


def _distance_matrix(left: pd.DataFrame, right: pd.DataFrame) -> np.ndarray:
    distances = np.zeros((len(left), len(right)), dtype=np.float64)
    used = 0
    for name in left.columns:
        a, b = left[name], right[name]
        numeric_a = pd.to_numeric(a, errors="coerce")
        numeric_b = pd.to_numeric(b, errors="coerce")
        nonmissing_a = max(int(a.notna().sum()), 1)
        nonmissing_b = max(int(b.notna().sum()), 1)
        numeric_parse_rate = min(float(numeric_a.notna().sum()) / nonmissing_a,
                                 float(numeric_b.notna().sum()) / nonmissing_b)
        if (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)) or numeric_parse_rate >= 0.90:
            av = numeric_a.to_numpy(dtype=float)
            bv = numeric_b.to_numpy(dtype=float)
            finite = np.concatenate((av[np.isfinite(av)], bv[np.isfinite(bv)]))
            scale = float(np.subtract(*np.percentile(finite, [75, 25]))) if len(finite) else 0.0
            if not np.isfinite(scale) or scale <= 0:
                scale = float(np.std(finite)) if len(finite) else 0.0
            scale = scale if scale > 1e-12 else 1.0
            both = np.isfinite(av)[:, None] & np.isfinite(bv)[None, :]
            delta = np.minimum(np.abs(av[:, None] - bv[None, :]) / scale, 1.0)
            delta[~both] = 1.0
        else:
            date_a = pd.to_datetime(a, errors="coerce", format="mixed", utc=True)
            date_b = pd.to_datetime(b, errors="coerce", format="mixed", utc=True)
            date_parse_rate = min(float(date_a.notna().sum()) / nonmissing_a,
                                  float(date_b.notna().sum()) / nonmissing_b)
            if date_parse_rate >= 0.90:
                av = date_a.astype("int64", copy=False).to_numpy(dtype=float)
                bv = date_b.astype("int64", copy=False).to_numpy(dtype=float)
                av[date_a.isna().to_numpy()] = np.nan
                bv[date_b.isna().to_numpy()] = np.nan
                finite = np.concatenate((av[np.isfinite(av)], bv[np.isfinite(bv)]))
                scale = float(np.subtract(*np.percentile(finite, [75, 25]))) if len(finite) else 0.0
                scale = scale if np.isfinite(scale) and scale > 1e-12 else 1.0
                both = np.isfinite(av)[:, None] & np.isfinite(bv)[None, :]
                delta = np.minimum(np.abs(av[:, None] - bv[None, :]) / scale, 1.0)
                delta[~both] = 1.0
            else:
                av = a.astype("string").fillna("<missing>").str.casefold().to_numpy()
                bv = b.astype("string").fillna("<missing>").str.casefold().to_numpy()
                delta = (av[:, None] != bv[None, :]).astype(float)
        distances += delta
        used += 1
    return distances / max(used, 1)


def _profile_digest(profile: Any) -> str:
    payload = profile.model_dump(mode="json")
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def demo_employee_profile(frame: pd.DataFrame) -> Any:
    """Create an explicitly mocked profile for the bundled fictional employee fixture."""
    profile = profile_dataframe(frame, source_name="demo_fictional_employee")
    definitions = {
        "employee_id": ("direct_identifier", "direct_identifier", "pseudonymize", "preserve_relationship"),
        "full_name": ("direct_identifier", "direct_identifier", "pseudonymize", "preserve_relationship"),
        "email": ("direct_identifier", "direct_identifier", "pseudonymize", "preserve_relationship"),
        "phone": ("direct_identifier", "direct_identifier", "pseudonymize", "preserve_relationship"),
        "department": ("dimension", "non_sensitive", "retain", "categorical_resample"),
        "age": ("quasi_identifier", "quasi_identifier", "generalize", "parametric"),
        "salary": ("sensitive_attribute", "sensitive_business_attribute", "generalize", "parametric"),
        "hire_date": ("temporal", "quasi_identifier", "generalize", "preserve_relationship"),
        "termination_date": ("temporal", "quasi_identifier", "generalize", "preserve_relationship"),
        "employment_status": ("dimension", "sensitive_business_attribute", "generalize", "categorical_resample"),
        "city": ("quasi_identifier", "quasi_identifier", "generalize", "categorical_resample"),
        "performance_score": ("sensitive_attribute", "sensitive_business_attribute", "generalize", "parametric"),
        "employee_note": ("free_text", "personal_data", "redact_entities", "generate_text"),
    }
    for column in profile.columns:
        role, sensitivity, anonymization, synthesis = definitions.get(
            column.name, ("other", "unknown", "review_required", "review_required")
        )
        column.semantic = ColumnSemantics(
            meaning=f"Mocked demo classification: {column.name}", role=role, sensitivity=sensitivity,
            identity_scope="row_key" if column.name == "employee_id" else "attribute",
            recommended_anonymization_strategy=anonymization, recommended_synthesis_strategy=synthesis,
            validation_status="validated",
            decision_source="user",
            source_collision_check_required=role in {"direct_identifier", "free_text"},
            source_collision_check_reason=(
                "Direct identifiers or source free text may be copied verbatim; verify separately after transformation."
                if role in {"direct_identifier", "free_text"}
                else "Natural category, boolean, date, and numeric overlap is expected; zero collision is not required."
            ),
            evidence=[SemanticEvidence(source="user", supporting_facts=["Bundled fictional demo preset; no model call."], validation_status="user_approved")],
        )
    profile.context = DatasetContext(
        domain="human_resources", business_context="Kurgusal çalışan kayıtları (demo preset)",
        validation_status="validated",
        evidence=[SemanticEvidence(source="user", supporting_facts=["Fictional bundled fixture; mocked demo semantics."], validation_status="user_approved")],
    )
    text_cells = sum(int(frame[name].dropna().astype(str).str.strip().ne("").sum()) for name in frame if name == "employee_note")
    profile.coverage = DiscoveryCoverage(
        text_cells_total=text_cells, deterministic_text_cells_processed=text_cells,
        llm_calls=0, status="complete", summary_status="complete",
        deterministic_scan_status="complete", llm_content_scan_status="not_required",
        content_scan_scope="none",
        operation_readiness={"anonymization": "ready", "synthesis": "ready"},
    )
    profile.unresolved_findings = []
    return profile


def demo_general_profile(frame: pd.DataFrame) -> Any:
    """Mock deterministic semantics for the bundled fictional quality fixture."""
    profile = profile_dataframe(frame, source_name="demo_fictional_quality")
    for column in profile.columns:
        if column.name in {"segment", "facility", "state"}:
            role, anonymization, synthesis = "dimension", "retain", "categorical_resample"
        elif column.name.endswith("_date"):
            role, anonymization, synthesis = "temporal", "generalize", "preserve_relationship"
        else:
            role, anonymization, synthesis = "measure", "retain", "parametric"
        column.semantic = ColumnSemantics(
            meaning=f"Mocked demo classification: {column.name}", role=role, sensitivity="non_sensitive",
            recommended_anonymization_strategy=anonymization, recommended_synthesis_strategy=synthesis,
            validation_status="validated",
            decision_source="user",
            source_collision_check_required=False,
            source_collision_check_reason="Natural category, boolean, date, and numeric overlap is expected; zero collision is not required.",
            evidence=[SemanticEvidence(source="user", supporting_facts=["Bundled fictional demo preset; no model call."], validation_status="user_approved")],
        )
    profile.context = DatasetContext(
        domain="operations", business_context="Kurgusal operasyon verisi (demo preset)",
        validation_status="validated",
        evidence=[SemanticEvidence(source="user", supporting_facts=["Fictional bundled fixture; mocked demo semantics."], validation_status="user_approved")],
    )
    profile.coverage = DiscoveryCoverage(
        status="complete", summary_status="complete", deterministic_scan_status="complete",
        llm_content_scan_status="not_required", content_scan_scope="none",
        operation_readiness={"anonymization": "ready", "synthesis": "ready"},
    )
    profile.unresolved_findings = []
    return profile


def safe_export_bytes(frame: pd.DataFrame, file_type: str) -> bytes:
    """Serialize an authorized copy and neutralize spreadsheet formula-leading text."""
    safe = frame.copy(deep=True)
    for column in safe.columns:
        safe[column] = safe[column].map(_spreadsheet_safe_value)
    if file_type == "csv":
        return safe.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    if file_type == "xlsx":
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            safe.to_excel(writer, index=False, sheet_name="Data")
        return buffer.getvalue()
    raise ValueError("file_type must be csv or xlsx")


def _spreadsheet_safe_value(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
