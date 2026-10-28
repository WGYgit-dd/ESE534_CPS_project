"""Temporally correlated scenario generator (the default).

Same deterministic backbone as the baselines, but the forecast error is an
AR(1) process instead of white noise, and the PV error lives in clear-sky-index
space so every trajectory stays physically admissible (never negative, never
above the geometric ceiling, exactly zero at night).

The correlation time is what makes multi-day deficits appear in the ensemble at
a realistic rate, which is what the reserve decision is sensitive to.
"""

from __future__ import annotations

import numpy as np

from .base import ForecastContext, Scenarios, point_forecast


def ar1_noise(
    rng: np.random.Generator, shape: tuple[int, int], rho: float, sigma: np.ndarray
) -> np.ndarray:
    """AR(1) innovations with a lead-dependent standard deviation."""
    n, horizon = shape
    out = np.empty(shape)
    x = rng.normal(0.0, 1.0, n)
    for t in range(horizon):
        x = rho * x + np.sqrt(1.0 - rho**2) * rng.normal(0.0, 1.0, n)
        out[:, t] = x * sigma[t]
    return out


class CorrelatedScenarioForecaster:
    name = "copula"

    def __init__(
        self,
        seed: int = 0,
        pv_sigma: float = 0.16,
        load_sigma: float = 0.06,
        wind_sigma: float = 0.30,
        correlation_hours: float = 10.0,
    ):
        self.rng = np.random.default_rng(seed)
        self.pv_sigma = pv_sigma
        self.load_sigma = load_sigma
        self.wind_sigma = wind_sigma
        self.correlation_hours = correlation_hours

    def predict(self, ctx: ForecastContext, n_scenarios: int) -> Scenarios:
        mean = point_forecast(ctx)
        shape = (n_scenarios, ctx.horizon)
        rho = float(np.exp(-ctx.dt_hours / self.correlation_hours))
        # Uncertainty grows with lead time; at lead 0 it is small because
        # that step is measured rather than predicted.
        lead = np.sqrt(0.04 + np.arange(ctx.horizon) * ctx.dt_hours / 6.0)

        k_mean = np.divide(
            mean["pv"], ctx.clearsky_kw, out=np.zeros(ctx.horizon), where=ctx.clearsky_kw > 1e-6
        )
        k = np.clip(k_mean + ar1_noise(self.rng, shape, rho, self.pv_sigma * lead), 0.0, 1.1)
        pv = k * ctx.clearsky_kw

        load = mean["load"] * (1.0 + ar1_noise(self.rng, shape, rho, self.load_sigma * lead))
        wind = np.clip(
            mean["wind"] * (1.0 + ar1_noise(self.rng, shape, rho, self.wind_sigma * lead)),
            0.0,
            ctx.wind_capacity_kw,
        )
        return Scenarios(np.maximum(pv, 0.0), wind, np.maximum(load, 0.0), self.name)
