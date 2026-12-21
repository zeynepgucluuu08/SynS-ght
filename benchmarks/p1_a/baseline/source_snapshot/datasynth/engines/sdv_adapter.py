"""Narrow SDV 2.2 adapter for local Gaussian Copula fitting and sampling."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer

SDV_VERSION_PIN = "2.2.0"
TABLE_NAME = "synthetic_records"
_RANDOM_STATE_LOCK = threading.Lock()


@dataclass(frozen=True)
class SDVRunTimes:
    fit_seconds: float
    sample_seconds: float


def build_sdv_metadata(frame: pd.DataFrame, sdtypes: dict[str, str]) -> Metadata:
    """Construct and validate SDV metadata from an already-reviewed training frame."""
    if list(frame.columns) != list(sdtypes):
        raise ValueError("Training columns and approved SDV type declarations do not match.")
    if frame.empty or not len(frame.columns):
        raise ValueError("SDV requires at least one eligible training column.")

    metadata = Metadata()
    metadata.add_table(TABLE_NAME)
    for name in frame.columns:
        sdtype = sdtypes[name]
        if sdtype not in {"numerical", "categorical", "datetime", "boolean"}:
            raise ValueError("Unsupported SDV statistical type in training metadata.")
        metadata.add_column(
            column_name=name,
            table_name=TABLE_NAME,
            sdtype=sdtype,
            range_is_nullable=bool(frame[name].isna().any()),
        )
    metadata.validate()
    metadata.validate_data({TABLE_NAME: frame})
    return metadata


class GaussianCopulaAdapter:
    """Keep SDV-specific 2.x data/API shapes out of engine orchestration."""

    def fit_sample(
        self,
        training_frame: pd.DataFrame,
        metadata: Metadata,
        num_rows: int,
        seed: int | None,
    ) -> tuple[pd.DataFrame, SDVRunTimes]:
        if num_rows < 1:
            raise ValueError("num_rows must be positive.")

        with _RANDOM_STATE_LOCK:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            try:
                if seed is not None:
                    random.seed(seed)
                    np.random.seed(seed)
                synthesizer = GaussianCopulaSynthesizer(
                    metadata,
                    enforce_min_max_values=True,
                    enforce_rounding=True,
                )
                fit_started = time.perf_counter()
                synthesizer.fit({TABLE_NAME: training_frame})
                fit_seconds = time.perf_counter() - fit_started
                if seed is not None:
                    synthesizer._set_random_state(seed)
                sample_started = time.perf_counter()
                sampled = synthesizer.sample(num_rows=num_rows, main_table_name=TABLE_NAME)
                sample_seconds = time.perf_counter() - sample_started
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)

        if not isinstance(sampled, dict) or set(sampled) != {TABLE_NAME}:
            raise RuntimeError("SDV returned an unexpected table mapping.")
        result = sampled[TABLE_NAME]
        if not isinstance(result, pd.DataFrame):
            raise RuntimeError("SDV returned a non-DataFrame table.")
        return result, SDVRunTimes(fit_seconds=fit_seconds, sample_seconds=sample_seconds)
