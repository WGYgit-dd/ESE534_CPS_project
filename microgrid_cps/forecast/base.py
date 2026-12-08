"""Shared types for forecasting.

Every forecaster answers the same question - *what could the next H steps look
like?* - and answers it with an ensemble of complete trajectories rather than a
single curve.  Trajectories (not per-step intervals) are what the stochastic
MPC and the safety filter need, because the risk that matters is a multi-step
energy deficit, not a single bad hour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class ForecastContext:
    """Everything the controller legitimately knows at decision time."""

    t: int
    hour_of_year: float  # real (UTC) clock of step t; never derive it from ``t``
    horizon: int
    dt_hours: float
    pv_history: np.ndarray  # (K,) measured available PV
    wind_history: np.ndarray  # (K,)
    load_history: np.ndarray  # (K,)
    clearsky_kw: np.ndarray  # (H,) geometry, always available
    clearsky_history: np.ndarray  # (K,)
    # Absolute step index of ``*_history[-1]``.  The simulator measures step t
    # before deciding, so its history ends at t; offline scripts stop at t - 1.
    # Anything that needs "the LAGS steps before the horizon" must use this,
    # never assume which convention the caller followed.
    history_last_step: int
    weather: dict | None  # NWP over the horizon, None if the feed is down
    pv_capacity_kw: float
    wind_capacity_kw: float


@dataclass
class Scenarios:
    """Ensemble of possible futures, shape (n_scenarios, horizon)."""

    pv: np.ndarray
    wind: np.ndarray
    load: np.ndarray
    name: str = ""

    @property
    def n(self) -> int:
        return self.pv.shape[0]

    @property
    def horizon(self) -> int:
        return self.pv.shape[1]

    @property
    def renewable(self) -> np.ndarray:
        return self.pv + self.wind

    def quantile(self, series: str, q: float) -> np.ndarray:
        """Per-step quantile of ``renewable`` | ``load`` | ``pv`` | ``wind``."""
        data = self.renewable if series == "renewable" else getattr(self, series)
        return np.quantile(data, q, axis=0)

    def reduce(self, k: int, rng: np.random.Generator) -> "Scenarios":
        """Keep ``k`` representative trajectories (k-medoids on the net power).

        The MPC cost grows linearly in the scenario count, so a large ensemble
        is generated for honest statistics and a small one is optimised over.
        """
        if self.n <= k:
            return self
        net = self.renewable - self.load
        centres = [int(rng.integers(self.n))]
        for _ in range(k - 1):  # k-means++ style spread
            d = np.min([np.sum((net - net[c]) ** 2, axis=1) for c in centres], axis=0)
            centres.append(int(np.argmax(d)))
        idx = np.array(centres)
        return Scenarios(self.pv[idx], self.wind[idx], self.load[idx], self.name)


class Forecaster(Protocol):
    name: str

    def predict(self, ctx: ForecastContext, n_scenarios: int) -> Scenarios: ...


def daily_profile(history: np.ndarray, dt_hours: float, horizon: int, t: int) -> np.ndarray:
    """Average the last whole days of ``history`` and extend it over the horizon.

    Used as the deterministic backbone of the load forecast: demand is far more
    repeatable than generation, so a profile plus noise is already a strong
    baseline and keeps the learned part focused on the weather.
    """
    period = max(1, int(round(24.0 / dt_hours)))
    if len(history) < period:
        return np.full(horizon, float(np.mean(history)) if len(history) else 0.0)
    days = len(history) // period
    profile = history[len(history) - days * period :].reshape(days, period).mean(axis=0)
    phase = (t % period + np.arange(horizon)) % period
    return profile[phase]


def recent_clearsky_index(ctx: ForecastContext) -> float:
    """Mean clear-sky index over the daylight hours we just observed."""
    day = ctx.clearsky_history > 0.05 * max(ctx.pv_capacity_kw, 1e-6)
    if not day.any():
        return 0.6
    return float(np.clip((ctx.pv_history[day] / ctx.clearsky_history[day]).mean(), 0.0, 1.1))


def point_forecast(ctx: ForecastContext) -> dict[str, np.ndarray]:
    """Deterministic backbone shared by every forecaster.

    PV is predicted as *clear-sky index x clear-sky power*, which keeps the
    diurnal shape exact and leaves only the cloud effect to be predicted - and
    the cloud effect is exactly what the NWP provides.
    """
    if ctx.weather is not None:
        k = 1.0 - 0.80 * np.asarray(ctx.weather["cloud"], dtype=float)
    else:  # forecast feed down: persist the clear-sky index we last observed
        k = np.full(ctx.horizon, recent_clearsky_index(ctx))
    pv = ctx.clearsky_kw * np.clip(k, 0.0, 1.1)

    load = daily_profile(ctx.load_history, ctx.dt_hours, ctx.horizon, ctx.t)
    if ctx.weather is not None and len(ctx.load_history):
        # demand follows temperature; a cold forecast lifts the profile
        anomaly = np.asarray(ctx.weather["temp_c"], dtype=float) - float(np.mean(ctx.weather["temp_c"]))
        load = load * (1.0 - 0.02 * anomaly)

    # wind: relax from the last observation towards the recent mean
    recent = float(np.mean(ctx.wind_history[-24:])) if len(ctx.wind_history) else 0.0
    last = float(ctx.wind_history[-1]) if len(ctx.wind_history) else recent
    decay = np.exp(-np.arange(ctx.horizon) * ctx.dt_hours / 8.0)
    wind = recent + (last - recent) * decay

    out = {
        "pv": np.maximum(pv, 0.0),
        "wind": np.clip(wind, 0.0, ctx.wind_capacity_kw),
        "load": np.maximum(load, 0.0),
    }
    # The first step of the horizon is the step about to be served, and its
    # power is measured, not predicted.  Anchoring it keeps the reserve logic
    # from treating the present as if it were a day away.
    if len(ctx.pv_history):
        out["pv"][0] = ctx.pv_history[-1]
        out["wind"][0] = ctx.wind_history[-1]
        out["load"][0] = ctx.load_history[-1]
    return out
