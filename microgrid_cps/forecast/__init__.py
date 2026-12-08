"""Forecaster registry.

The rest of the system only ever sees :class:`~.base.Scenarios`, so the
forecasting method is a one-word configuration change - which is what makes the
"how much is a better forecast worth?" experiment possible.
"""

from __future__ import annotations

from pathlib import Path

from .base import ForecastContext, Forecaster, Scenarios, point_forecast
from .correlated import CorrelatedScenarioForecaster
from .simple import IndependentQuantileForecaster, PersistenceForecaster

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "diffusion.npz"

NAMES = ("persistence", "quantile", "copula", "diffusion")


def build_forecaster(
    name: str, seed: int = 0, model_path: str | Path | None = None, denoise_steps: int | None = None,
    strict_model: bool = False,
) -> Forecaster:
    if name == "persistence":
        return PersistenceForecaster()
    if name == "quantile":
        return IndependentQuantileForecaster(seed=seed)
    if name == "copula":
        return CorrelatedScenarioForecaster(seed=seed)
    if name == "diffusion":
        from .diffusion import DiffusionForecaster  # imported lazily: heavier module

        path = Path(model_path or DEFAULT_MODEL_PATH)
        if not path.exists():
            if strict_model:
                raise FileNotFoundError(f"diffusion checkpoint not found: {path}")
            print(f"[forecast] {path} not found - run scripts/train_diffusion.py; using 'copula'")
            return CorrelatedScenarioForecaster(seed=seed)
        return DiffusionForecaster.from_file(path, seed=seed, n_denoise_steps=denoise_steps)
    raise KeyError(f"unknown forecaster {name!r}; known: {NAMES}")


__all__ = [
    "ForecastContext",
    "Forecaster",
    "Scenarios",
    "build_forecaster",
    "point_forecast",
    "NAMES",
]
