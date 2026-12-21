from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from datasynth.core.contracts import ColumnSemantics
from datasynth.discovery import profile_dataframe
from datasynth.discovery.semantic import dataset_fingerprint
from datasynth.discovery.io import DatasetInputError
from datasynth.workflow import (
    UploadLimits,
    add_holdout_evidence,
    load_limited_upload,
    safe_export_bytes,
    split_training_holdout,
)


def test_upload_size_and_shape_limits_are_enforced():
    with pytest.raises(DatasetInputError, match="boyutu"):
        load_limited_upload("sample.csv", b"x" * 20, UploadLimits(max_upload_bytes=10))
    with pytest.raises(DatasetInputError, match="Satır sınırı"):
        load_limited_upload("sample.csv", b"a,b\n1,2\n3,4\n", UploadLimits(max_rows=1))


def test_seeded_holdout_is_disjoint_and_repeatable():
    frame = pd.DataFrame({"measure": np.arange(100), "category": ["a", "b"] * 50})
    train, holdout = split_training_holdout(frame, seed=7)
    train_again, holdout_again = split_training_holdout(frame, seed=7)
    assert len(train) == 80 and len(holdout) == 20
    assert train.equals(train_again) and holdout.equals(holdout_again)
    assert set(train.measure).isdisjoint(set(holdout.measure))


def test_holdout_evidence_binds_training_profile_and_exact_output():
    training = pd.DataFrame({"segment": ["a", "b"] * 20, "amount": np.arange(40, dtype=float)})
    holdout = pd.DataFrame({"segment": ["a", "b"] * 5, "amount": np.arange(40, 50, dtype=float)})
    output = pd.DataFrame({"segment": ["a", "b"] * 10, "amount": np.arange(60, 80, dtype=float)})
    profile = profile_dataframe(training)
    for column in profile.columns:
        column.semantic = ColumnSemantics(
            meaning=column.name,
            role="dimension" if column.name == "segment" else "measure",
            sensitivity="non_sensitive",
            recommended_anonymization_strategy="retain",
            recommended_synthesis_strategy="categorical_resample" if column.name == "segment" else "parametric",
        )
    generated = SimpleNamespace(dataframe=output, summary=SimpleNamespace())
    evidence = add_holdout_evidence(generated, training, holdout, profile)
    assert evidence["training_source_sha256"] == dataset_fingerprint(training)
    assert evidence["generated_output_sha256"] == dataset_fingerprint(output)
    assert evidence["holdout_sha256"] == dataset_fingerprint(holdout)
    assert generated.summary.nearest_neighbor_privacy is evidence
    assert evidence["risk"] in {"low", "elevated", "high"}


def test_exports_neutralize_spreadsheet_formulas_without_mutating_source():
    frame = pd.DataFrame({"text": ["=1+1", "normal", " @SUM(A1:A2)"], "number": [1, 2, 3]})
    original = frame.copy(deep=True)
    csv_bytes = safe_export_bytes(frame, "csv")
    assert b"'=1+1" in csv_bytes
    assert b"' @SUM" in csv_bytes
    assert frame.equals(original)
    with pytest.raises(ValueError):
        safe_export_bytes(frame, "json")
