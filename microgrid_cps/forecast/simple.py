"""Baseline forecasters.

They exist to be beaten, and to make the comparison honest: if the scenario
model cannot improve the *operational* metrics over these, it is not earning
its complexity.
"""

from __future__ import annotations

import numpy as np

from .base import ForecastContext, Scenarios, point_forecast


class PersistenceForecaster:
    """One deterministic trajectory - the classic operational baseline."""

    name = "persistence"

    def predict(self, ctx: ForecastContext, n_scenarios: int) -> Scenarios:
        mean = point_forecast(ctx)
        tile = lambda a: np.tile(a, (max(n_scenarios, 1), 1))
        return Scenarios(tile(mean["pv"]), tile(mean["wind"]), tile(mean["load"]), self.name)


class IndependentQuantileForecaster:
    """Per-step uncertainty with **no** temporal correlation.

    This is the instructive failure case: its marginal intervals can look well
    calibrated while it badly understates the probability of a *sustained*
    deficit, because independent errors cancel when summed over a horizon.
    """

    name = "quantile"

    def __init__(self, seed: int = 0, pv_sigma: float = 0.18, load_sigma: float = 0.08):
        self.rng = np.random.default_rng(seed)
        self.pv_sigma = pv_sigma
        self.load_sigma = load_sigma

    def predict(self, ctx: ForecastContext, n_scenarios: int) -> Scenarios:
        mean = point_forecast(ctx)
        lead = 0.2 + np.arange(ctx.horizon) * ctx.dt_hours / 12.0
        shape = (n_scenarios, ctx.horizon)

        k = np.clip(
            np.divide(mean["pv"], ctx.clearsky_kw, out=np.zeros(ctx.horizon), where=ctx.clearsky_kw > 1e-6)
            + self.rng.normal(0.0, self.pv_sigma * lead, shape),
            0.0,
            1.1,
        )
        pv = k * ctx.clearsky_kw
        load = mean["load"] * (1.0 + self.rng.normal(0.0, self.load_sigma * lead, shape))
        wind = np.clip(
            mean["wind"] * (1.0 + self.rng.normal(0.0, 0.25 * lead, shape)), 0.0, ctx.wind_capacity_kw
        )
        return Scenarios(np.maximum(pv, 0.0), wind, np.maximum(load, 0.0), self.name)
