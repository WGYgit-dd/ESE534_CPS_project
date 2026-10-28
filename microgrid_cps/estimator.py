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

        # --- CUSUM: ignore noise up to the drift allowance ----------------- #
        self.cusum_hi = max(0.0, self.cusum_hi + innovation - d.cusum_drift_kwh)
        self.cusum_lo = max(0.0, self.cusum_lo - innovation - d.cusum_drift_kwh)
        statistic = max(self.cusum_hi, self.cusum_lo)

        reason = self._physical_check(meas, clearsky_kw)
        if statistic > d.cusum_threshold or reason:
            self.alarm = True
            self.reason = reason or "SOC telemetry inconsistent with power flow"
            self.quiet_steps = 0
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
