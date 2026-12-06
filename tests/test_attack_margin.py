"""Part 3 - the attack margin covers every error the detector cannot see.

    e_N <= e_0 + K (delta N + tau)

is a property of the Kalman filter + CUSUM pair, so it is tested against the
real EnergyEstimator with the worst attacker there is: one that reads the
filter state and reports exactly the SOC that keeps the upper CUSUM just under
its threshold.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.control import SafetyFilter, backup_energy_kwh
from microgrid_cps.control.safety import steady_state_gain, undetectable_error_kwh
from microgrid_cps.estimator import EnergyEstimator
from microgrid_cps.events import EventBook
from microgrid_cps.forecast import build_forecaster
from microgrid_cps.plant import Action, Plant
from microgrid_cps.sensors import Measurement
from microgrid_cps.simulator import Simulation, StackSpec

from test_invariants import context


def reading(soc: float) -> Measurement:
    return Measurement(soc_kwh=soc, pv_kw=0.0, wind_kw=0.0, load_kw=0.0, battery_kw=0.0, diesel_on=False)


def optimal_report(est: EnergyEstimator, slack: float = 0.01) -> float:
    """Battery idle, so the prediction is the last estimate."""
    d = est.cfg.detector
    return est.soc_kwh + max(d.cusum_threshold - slack - est.cusum_hi + d.cusum_drift_kwh, 0.0)


class UndetectableErrorBound(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.truth = 200.0  # mid-range, so nothing saturates

    def settled(self) -> EnergyEstimator:
        est = EnergyEstimator(self.cfg)
        est.soc_kwh = self.truth
        for _ in range(30):
            est.update(reading(self.truth), 0.0)
        return est

    def test_gain_matches_the_filter(self):
        est = self.settled()
        gain, p_post = steady_state_gain(self.cfg)
        self.assertAlmostEqual(est.variance, p_post, places=6)
        self.assertAlmostEqual(gain, 0.618, places=3)

    def test_worst_attacker_never_exceeds_the_bound_and_reaches_it(self):
        sigma3 = undetectable_error_kwh(self.cfg, 0, "tight") - steady_state_gain(self.cfg)[0] * 25.0
        for n in (1, 6, 24, 48):
            est = self.settled()
            for _ in range(n):
                e = est.update(reading(optimal_report(est)), 0.0)
                self.assertFalse(e.alarm, f"optimal attacker was caught at N={n}")
            error = est.soc_kwh - self.truth
            bound = undetectable_error_kwh(self.cfg, n, "tight")
            self.assertLessEqual(error, bound)
            self.assertGreaterEqual(error, bound - sigma3 - 0.1, "bound should be tight")
            self.assertLessEqual(bound, undetectable_error_kwh(self.cfg, n, "naive"))

    def test_ramp_of_delta_per_step_is_caught_but_K_delta_is_not(self):
        d = self.cfg.detector
        gain, _ = steady_state_gain(self.cfg)
        for rate, caught in ((d.cusum_drift_kwh, True), (0.95 * gain * d.cusum_drift_kwh, False)):
            est = self.settled()
            alarms = [est.update(reading(self.truth + rate * (t + 1)), 0.0).alarm for t in range(72)]
            self.assertEqual(any(alarms), caught, f"rate {rate:.2f} kWh/h")


class MarginWiring(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        plant = Plant(self.cfg)
        from microgrid_cps.data import synthesize

        data = synthesize(self.cfg)
        t = self.cfg.sim.start_index
        self.scen = build_forecaster("copula", seed=0).predict(context(self.cfg, data, t), 60)
        self.view = plant.view(150.0)

    def test_default_is_unchanged_and_tight_shifts_everything_by_delta(self):
        base = backup_energy_kwh(self.scen, self.cfg)
        self.cfg.control.attack_margin = "tight"
        delta = undetectable_error_kwh(self.cfg)
        np.testing.assert_allclose(backup_energy_kwh(self.scen, self.cfg), base + delta)
        _, report = SafetyFilter(self.cfg).apply(Action(battery_kw=150.0), self.view, self.scen, base + delta)
        self.assertAlmostEqual(report.required_kwh, base[0], places=6)  # reported without delta
        self.assertAlmostEqual(report.attack_margin_kwh, delta)
        self.assertAlmostEqual(report.margin_kwh, 150.0 - base[0] - delta, places=6)


class AttackBook(EventBook):
    """Worst-case stealthy SOC attack on steps [start, start + duration)."""

    def __init__(self, estimator, start: int, duration: int):
        super().__init__()
        self.estimator, self.start, self.end = estimator, start, start + duration

    def apply_measurement(self, t, meas, capacity_kwh):
        meas = super().apply_measurement(t, meas, capacity_kwh)
        if self.start <= t < self.end:
            est, b = self.estimator, self.estimator.cfg.battery
            p = meas.battery_kw
            step = -p / b.eta_discharge if p >= 0 else -p * b.eta_charge
            d = est.cfg.detector
            nu = max(d.cusum_threshold - 1.0 - est.cusum_hi + d.cusum_drift_kwh, 0.0)
            meas.soc_kwh = min(max(est.soc_kwh + step, 0.0) + nu, capacity_kwh)
        return meas


class NoHiddenViolation(unittest.TestCase):
    """Closed loop: with the margin on, the true reserve is never short while the
    controller believes it is fine - for attacks no longer than N_max.

    A low start and an announced cloudy spell push the rule controller onto the
    reserve, which is where an over-reported SOC bites.
    """

    def run_loop(self, margin: str) -> int:
        cfg = Config()
        cfg.control.attack_margin = margin
        cfg.battery.soc_init = 0.35
        spec = StackSpec("s", "rule-safe", forecaster="persistence", controller="rule", safety_filter=True)
        sim = Simulation(cfg, specs=[spec])
        stack = sim.stacks[0]
        sim.events = AttackBook(stack.estimator, sim.t + 6, cfg.control.attack_window_steps)
        sim.inject("cloudy_spell", at=sim.t, duration=48, forecast_known=True)
        hidden = 0
        for _ in range(48):
            true_soc = stack.plant.state.soc_kwh
            s = sim.step()["stacks"]["s"]
            sf, est = s["safety"], s["estimate"]["soc_kwh"]
            believed = est - sf["required_kwh"] - sf["attack_margin_kwh"]
            hidden += believed >= 0 > true_soc - sf["required_kwh"]
        return hidden

    def test_tight_margin_removes_hidden_violations(self):
        self.assertGreater(self.run_loop("none"), 0, "scenario too easy to show anything")
        self.assertEqual(self.run_loop("tight"), 0)


if __name__ == "__main__":
    unittest.main()
