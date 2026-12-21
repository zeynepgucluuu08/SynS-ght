"""Benchmark-only SDV 2.2 adapters for the fixed F5.3 backend comparison."""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sdv.metadata import Metadata

from datasynth.engines.sdv_adapter import (
    TABLE_NAME,
    GaussianCopulaAdapter,
    SDVRunTimes,
)


_TRAINING_BUDGET = {
    "gaussian_copula": {
        "enforce_min_max_values": True,
        "enforce_rounding": True,
        "configured_training_budget": "existing F5.2 defaults",
    },
    "ctgan": {
        "epochs": 100,
        "batch_size": 100,
        "pac": 10,
        "embedding_dim": 64,
        "generator_dim": [128, 128],
        "discriminator_dim": [128, 128],
        "enable_gpu": False,
        "enforce_min_max_values": True,
        "enforce_rounding": True,
    },
    "tvae": {
        "epochs": 100,
        "batch_size": 100,
        "embedding_dim": 64,
        "compress_dims": [128, 128],
        "decompress_dims": [128, 128],
        "enable_gpu": False,
        "enforce_min_max_values": True,
        "enforce_rounding": True,
    },
}


class BenchmarkBackendAdapter(GaussianCopulaAdapter):
    """Use the production fit/sample contract and retain raw samples in memory only."""

    def __init__(self, backend: str, overrides: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        if backend not in _TRAINING_BUDGET:
            raise ValueError(f"Unsupported F5.3 backend: {backend}")
        self.backend = backend
        self.last_raw_sample: pd.DataFrame | None = None
        self.parameters = dict(_TRAINING_BUDGET[backend])
        if overrides:
            allowed = self.parameters.keys() - {"configured_training_budget"}
            unexpected = set(overrides) - allowed
            if unexpected:
                raise ValueError(f"Unsupported {backend} training parameter override.")
            self.parameters.update(overrides)
        self._random_lock = threading.Lock()

    def fit_sample(
        self,
        training_frame: pd.DataFrame,
        metadata: Metadata,
        num_rows: int,
        seed: int | None,
    ) -> tuple[pd.DataFrame, SDVRunTimes]:
        if self.backend == "gaussian_copula":
            sampled, times = super().fit_sample(training_frame, metadata, num_rows, seed)
            self.last_raw_sample = sampled.copy(deep=True)
            return sampled, times
        if num_rows < 1:
            raise ValueError("num_rows must be positive.")

        with self._random_lock:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            torch_state: Any = None
            try:
                import torch

                torch_state = torch.random.get_rng_state()
                if seed is not None:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                if self.backend == "ctgan":
                    from sdv.single_table import CTGANSynthesizer

                    synthesizer = CTGANSynthesizer(metadata, **self._model_parameters())
                else:
                    from sdv.single_table import TVAESynthesizer

                    synthesizer = TVAESynthesizer(metadata, **self._model_parameters())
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
                if torch_state is not None:
                    torch.random.set_rng_state(torch_state)

        if not isinstance(sampled, dict) or set(sampled) != {TABLE_NAME}:
            raise RuntimeError("SDV returned an unexpected table mapping.")
        result = sampled[TABLE_NAME]
        if not isinstance(result, pd.DataFrame):
            raise RuntimeError("SDV returned a non-DataFrame table.")
        self.last_raw_sample = result.copy(deep=True)
        return result, SDVRunTimes(fit_seconds=fit_seconds, sample_seconds=sample_seconds)

    def _model_parameters(self) -> dict[str, Any]:
        return {
            key: value for key, value in self.parameters.items()
            if key != "configured_training_budget"
        }


def training_configuration() -> dict[str, dict[str, Any]]:
    """Return JSON-ready fixed parameters used before any full-run outcomes."""
    return {name: dict(parameters) for name, parameters in _TRAINING_BUDGET.items()}
