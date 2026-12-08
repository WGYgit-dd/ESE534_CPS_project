"""Alarm recovery - ``detector.recovery = "reanchor"``.

The original detector keeps integrating the CUSUM while it coasts on the
model, so after a spoofing attack ends it can stay in alarm for hundreds of
steps or forever (Part C E6, Part 3 finding 3).  The re-anchoring mode must:

* clear soon after an attack ends, whichever way the stale offset points;
* never trust a sensor that keeps reading ABOVE the energy model - that is the
  direction an attacker inflates, and it is indistinguishable from a bias;
* leave the default mode ("none") exactly as it was.

The battery is idle in every test, so the true stored energy is constant and
the energy model is exact; only the sensor reading changes.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.estimator import EnergyEstimator
from microgrid_cps.sensors import Measurement

TRUE_KWH = 240.0  # = soc_init 0.60 x 400 kWh, so the filter starts on the truth


def reading(soc: float) -> Measurement:
    return Measurement(soc_kwh=soc, pv_kw=0.0, wind_kw=0.0, load_kw=0.0, battery_kw=0.0, diesel_on=False)


def run(est: EnergyEstimator, offsets, rng: np.random.Generator):
    """Feed TRUE_KWH + offset + sensor noise; return the estimates."""
    sigma = np.sqrt(est.cfg.detector.measurement_var)
    return [est.update(reading(TRUE_KWH + off + rng.normal(0.0, sigma)), 0.0) for off in offsets]


def estimator(recovery: str) -> EnergyEstimator:
    cfg = Config()
    cfg.detector.recovery = recovery
    return EnergyEstimator(cfg)


class AlarmRecovery(unittest.TestCase):
    def test_original_mode_locks_up_after_a_bias_attack(self):
        """Reproduces the bug the new mode fixes (keep: it documents why)."""
        rng = np.random.default_rng(0)
        out = run(estimator("none"), [0.35 * 400] * 6 + [0.0] * 48, rng)
        self.assertTrue(all(e.alarm for e in out[6:]), "original detector was expected to stay in alarm")

    def test_reanchor_clears_soon_after_a_bias_attack_ends(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                cfg = Config()
                out = run(estimator("reanchor"), [0.35 * 400] * 6 + [0.0] * 48, rng)
                self.assertTrue(out[5].alarm)  # the attack itself is caught
                cleared = next(i for i, e in enumerate(out[6:]) if not e.alarm)
                self.assertLessEqual(cleared, cfg.detector.clear_steps + 2)
                self.assertLess(abs(out[-1].soc_kwh - TRUE_KWH), 6.0)

    def test_persistent_inflation_is_never_trusted(self):
        rng = np.random.default_rng(1)
        out = run(estimator("reanchor"), [0.35 * 400] * 200, rng)
        self.assertTrue(all(e.alarm for e in out[1:]))
        self.assertLess(max(abs(e.soc_kwh - TRUE_KWH) for e in out), 10.0)  # the model is held

    def test_stale_overestimate_is_reanchored_to_the_lower_reading(self):
        """Stealthy ramp builds an over-estimate, then a jump trips the alarm,
        then the sensor turns honest: the estimate must come back down."""
        rng = np.random.default_rng(2)
        cfg = Config()
        ramp = [1.2 * k for k in range(1, 25)]  # ~K*delta per step, under the CUSUM
        est = estimator("reanchor")
        out = run(est, ramp + [ramp[-1] + 60.0] * 3 + [0.0] * 30, rng)
        stale = out[26].soc_kwh - TRUE_KWH
        self.assertGreater(stale, 10.0, "the ramp should have inflated the estimate")
        self.assertTrue(out[26].alarm)
        tail = out[27:]
        cleared = next(i for i, e in enumerate(tail) if not e.alarm)
        self.assertLessEqual(cleared, cfg.detector.clear_steps + 2)
        self.assertIn("re-anchored", tail[cleared].reason)
        self.assertLess(abs(out[-1].soc_kwh - TRUE_KWH), 6.0)

    def test_default_is_the_original_detector(self):
        self.assertEqual(Config().detector.recovery, "none")
        rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
        offsets = [0.0] * 10 + [0.1 * 400] * 6 + [0.0] * 30
        a = run(EnergyEstimator(Config()), offsets, rng_a)
        b = run(estimator("none"), offsets, rng_b)
        self.assertEqual([(e.soc_kwh, e.alarm, e.cusum) for e in a], [(e.soc_kwh, e.alarm, e.cusum) for e in b])


if __name__ == "__main__":
    unittest.main(verbosity=2)
