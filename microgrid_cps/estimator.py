"""State estimation and anomaly detection.

A Kalman filter tracks the stored energy from the battery power command; the
SOC sensor is only a correction.  A CUSUM test on the innovation flags the
measurement as untrustworthy when it drifts away from what the physics implies
- which is precisely the signature of a false-data-injection attack.

A second, cheaper check compares the reported PV against the clear-sky ceiling:
no array can beat geometry, so a reading above it is impossible, and a reading
frozen while irradiance moves is suspicious.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .config import Config
from .sensors import Measurement


@dataclass
class Estimate:
    soc_kwh: float  # what the controller should believe
    variance: float
    innovation_kwh: float  # measurement - prediction
    cusum: float
    alarm: bool
    reason: str = ""

    @property
    def trusted(self) -> bool:
        return not self.alarm


class EnergyEstimator:
    """Scalar Kalman filter on stored energy + two-sided CUSUM on innovations."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dt = cfg.sim.dt_hours
        self.soc_kwh = cfg.battery.soc_init * cfg.battery.capacity_kwh
        self.variance = cfg.detector.measurement_var
        self.cusum_hi = self.cusum_lo = 0.0
        self.quiet_steps = 0
        self.alarm = False
        self.reason = ""
        self._pv_history: deque[float] = deque(maxlen=4)
        self._last_residual: float | None = None  # recovery == "reanchor" only
        self._steady_steps = 0

    def update(self, meas: Measurement, clearsky_kw: float) -> Estimate:
        d, b = self.cfg.detector, self.cfg.battery

        # --- predict from the energy balance of the previous step ---------- #
        power = meas.battery_kw
        delta = -power * self.dt / b.eta_discharge if power >= 0 else -power * self.dt * b.eta_charge
        predicted = min(max(self.soc_kwh + delta, 0.0), b.capacity_kwh)
        variance = self.variance + d.process_var

        if not meas.valid:  # dead link: coast on the model, do not accuse anyone
            self.soc_kwh, self.variance = predicted, variance
            return Estimate(predicted, variance, 0.0, max(self.cusum_hi, self.cusum_lo), self.alarm, "no telemetry")

        innovation = meas.soc_kwh - predicted

        if self.alarm and d.recovery == "reanchor":
            return self._recover(meas, clearsky_kw, predicted, variance, innovation)
        if d.recovery not in ("none", "reanchor"):
            raise KeyError(f"unknown detector.recovery {d.recovery!r}; known: none, reanchor")

        # --- CUSUM: ignore noise up to the drift allowance ----------------- #
        self.cusum_hi = max(0.0, self.cusum_hi + innovation - d.cusum_drift_kwh)
        self.cusum_lo = max(0.0, self.cusum_lo - innovation - d.cusum_drift_kwh)
        statistic = max(self.cusum_hi, self.cusum_lo)

        reason = self._physical_check(meas, clearsky_kw)
        if statistic > d.cusum_threshold or reason:
            self.alarm = True
            self.reason = reason or "SOC telemetry inconsistent with power flow"
            self.quiet_steps = 0
            self._last_residual, self._steady_steps = None, 0
        elif self.alarm:
            self.quiet_steps += 1
            if self.quiet_steps >= d.clear_steps and statistic < 0.3 * d.cusum_threshold:
                self.alarm, self.reason = False, ""
                self.cusum_hi = self.cusum_lo = 0.0

        # --- correct, but only with a measurement we still believe --------- #
        if self.alarm:
            self.soc_kwh, self.variance = predicted, variance
        else:
            gain = variance / (variance + d.measurement_var)
            self.soc_kwh = predicted + gain * innovation
            self.variance = (1.0 - gain) * variance

        return Estimate(self.soc_kwh, self.variance, innovation, statistic, self.alarm, self.reason)

    def _recover(self, meas: Measurement, clearsky_kw: float, predicted: float, variance: float,
                 residual: float) -> Estimate:
        """One alarmed step under ``detector.recovery = "reanchor"``.

        The CUSUM is frozen: integrating a stale offset is what made the original
        detector lock up.  Instead the residual r = sensor - model is watched.
        With an exact energy model a healthy sensor gives r = constant + noise,
        so "steady" means |r_t - r_{t-1}| within 3 sigma of the difference of
        two readings.  Once steady for ``clear_steps``:

        * |r| within 3 sigma of a healthy innovation -> sensor agrees again: clear.
        * r < 0 -> sensor reads lower than the model.  Believing the lower value
          can only cost fuel or shed load, never hide a deficit: re-anchor.
        * r > 0 -> sensor reads higher, the direction an attacker inflates.  It
          cannot be told apart from a persistent bias, so keep the model.
        """
        d = self.cfg.detector
        reason = self._physical_check(meas, clearsky_kw)
        steady_band = 3.0 * math.sqrt(2.0 * d.measurement_var)
        if reason or self._last_residual is None or abs(residual - self._last_residual) > steady_band:
            self._steady_steps = 0
        else:
            self._steady_steps += 1
        self._last_residual = residual
        statistic = max(self.cusum_hi, self.cusum_lo)  # frozen, reported for continuity

        if not reason and self._steady_steps >= d.clear_steps:
            q, r = d.process_var, d.measurement_var  # steady-state innovation spread
            p_pred = 0.5 * (q + math.sqrt(q * q + 4.0 * q * r))
            agree_band = 3.0 * math.sqrt(p_pred + r)
            if abs(residual) <= agree_band or residual < 0.0:
                self.alarm, self.reason, self.quiet_steps = False, "", 0
                self.cusum_hi = self.cusum_lo = 0.0
                self._last_residual, self._steady_steps = None, 0
                if abs(residual) <= agree_band:  # ordinary Kalman correction
                    gain = variance / (variance + r)
                    self.soc_kwh, self.variance = predicted + gain * residual, (1.0 - gain) * variance
                    note = ""
                else:  # take the lower, sensor value outright
                    self.soc_kwh, self.variance = meas.soc_kwh, r
                    note = f"re-anchored to the lower SOC reading ({residual:+.0f} kWh)"
                return Estimate(self.soc_kwh, self.variance, residual, 0.0, False, note)
            self.reason = "SOC reads above the energy model; holding the model"
        elif reason:
            self.reason = reason

        self.soc_kwh, self.variance = predicted, variance
        return Estimate(self.soc_kwh, self.variance, residual, statistic, True, self.reason)

    def _physical_check(self, meas: Measurement, clearsky_kw: float) -> str:
        """Cheap consistency tests that need no model at all."""
        if meas.pv_kw > 1.2 * clearsky_kw + 2.0:
            return "PV reading exceeds the clear-sky ceiling"
        self._pv_history.append(round(meas.pv_kw, 3))
        daylight = clearsky_kw > 0.15 * max(self.cfg.site.pv_kw, 1e-6)
        if (
            daylight
            and len(self._pv_history) == self._pv_history.maxlen
            and len(set(self._pv_history)) == 1
            and self._pv_history[0] > 1.0  # a genuinely stuck, non-zero reading
        ):
            return "PV reading frozen while irradiance is changing"
        return ""
