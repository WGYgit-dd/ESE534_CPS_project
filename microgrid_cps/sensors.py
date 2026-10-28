"""Sensing layer: what the controller is told about the plant.

Nothing downstream of this module may read :class:`~microgrid_cps.plant.Plant`
state directly - that separation is what lets a spoofed measurement actually
mislead the controller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .plant import PlantState


@dataclass
class Measurement:
    soc_kwh: float
    pv_kw: float
    wind_kw: float
    load_kw: float
    battery_kw: float  # realised battery power of the previous step
    diesel_on: bool
    valid: bool = True  # False when the telemetry link is down
    tampered: bool = False  # ground truth, for scoring the detector only


class SensorSuite:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.sim.seed + 991)
        self.last: Measurement | None = None

    def read(
        self,
        state: PlantState,
        pv_kw: float,
        wind_kw: float,
        load_kw: float,
        last_battery_kw: float,
    ) -> Measurement:
        """Sample the plant at the *start* of a step, before anything is decided.

        Power channels report the resource and demand of the step about to be
        served; ``last_battery_kw`` is the realised battery power of the step
        just finished, which is what the estimator propagates the energy with.
        """
        s = self.cfg.sensor
        noise = lambda value: value * (1.0 + self.rng.normal(0.0, s.power_noise_frac))
        self.last = Measurement(
            soc_kwh=state.soc_kwh + self.rng.normal(0.0, s.soc_noise_kwh),
            pv_kw=max(noise(pv_kw), 0.0),
            wind_kw=max(noise(wind_kw), 0.0),
            load_kw=max(noise(load_kw), 0.0),
            battery_kw=last_battery_kw,
            diesel_on=state.diesel_on,
        )
        return self.last
