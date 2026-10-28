"""Invariant tests - run with ``python -m unittest discover tests``.

These check the properties the design claims, not the numbers it happens to
produce, so they stay meaningful while the models are being tuned.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.control import SafetyFilter, backup_energy_kwh, build_controller
from microgrid_cps.forecast import build_forecaster
from microgrid_cps.forecast.base import ForecastContext
from microgrid_cps.plant import Action, Plant
from microgrid_cps.simulator import Simulation, StackSpec


def context(cfg: Config, dataset, t: int) -> ForecastContext:
    history = slice(t - cfg.sim.history, t)
    return ForecastContext(
        t=t,
        horizon=cfg.control.horizon,
        dt_hours=cfg.sim.dt_hours,
        pv_history=dataset.pv_kw[history],
        wind_history=dataset.wind_kw[history],
        load_history=dataset.load_kw[history],
        clearsky_kw=dataset.clearsky_kw[t : t + cfg.control.horizon],
        clearsky_history=dataset.clearsky_kw[history],
        weather=dataset.weather_forecast(t, cfg.control.horizon),
        pv_capacity_kw=cfg.site.pv_kw,
        wind_capacity_kw=cfg.site.wind_kw,
    )


class PlantPhysics(unittest.TestCase):
    """The plant must stay physical whatever it is commanded."""

    def setUp(self):
        self.cfg = Config()
        self.plant = Plant(self.cfg)

    def test_absurd_commands_cannot_break_the_battery(self):
        rng = np.random.default_rng(0)
        b = self.cfg.battery
        for _ in range(300):
            action = Action(
                battery_kw=float(rng.uniform(-5_000, 5_000)),
                diesel_on=bool(rng.integers(2)),
                diesel_kw=float(rng.uniform(-500, 5_000)),
                shed_kw=float(rng.uniform(-100, 5_000)),
            )
            flows = self.plant.step(action, *rng.uniform(0, 200, 3))
            self.assertGreaterEqual(flows.soc_kwh, -1e-9)
            self.assertLessEqual(flows.soc_kwh, b.capacity_kwh + 1e-9)
            self.assertLessEqual(abs(flows.battery_kw), b.power_kw + 1e-6)
            self.assertGreaterEqual(flows.fuel_litres_left, -1e-9)

    def test_critical_load_is_never_shed(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            load = float(rng.uniform(10, 150))
            flows = self.plant.step(Action(shed_kw=1e6), 0.0, 0.0, load)
            self.assertLessEqual(flows.shed_kw, load * (1 - self.cfg.site.critical_load_frac) + 1e-6)

    def test_power_balance_closes(self):
        rng = np.random.default_rng(2)
        for _ in range(200):
            pv, wind, load = rng.uniform(0, 150, 3)
            action = Action(diesel_on=True, diesel_kw=float(rng.uniform(0, 120)))
            f = self.plant.step(action, pv, wind, load)
            supply = f.pv_kw + f.wind_kw + f.diesel_kw + max(f.battery_kw, 0.0)
            demand = f.load_kw + max(-f.battery_kw, 0.0) + f.dumped_kw
            self.assertAlmostEqual(supply, demand, places=6)

    def test_genset_cannot_run_without_fuel(self):
        self.plant.state.fuel_litres = 0.0
        flows = self.plant.step(Action(diesel_on=True, diesel_kw=100.0), 0.0, 0.0, 80.0)
        self.assertEqual(flows.diesel_kw, 0.0)
        self.assertEqual(flows.fuel_l, 0.0)


class SafetyBarrier(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.simulation = Simulation(self.cfg)
        self.dataset = self.simulation.dataset

    def test_filter_never_relaxes_an_action(self):
        """Filtering may add genset output or shedding, never remove them."""
        plant = Plant(self.cfg)
        forecaster = build_forecaster("copula", seed=0)
        filt = SafetyFilter(self.cfg)
        t = self.cfg.sim.start_index
        scenarios = forecaster.predict(context(self.cfg, self.dataset, t), 40)
        backup = backup_energy_kwh(scenarios, self.cfg)

        for soc_frac in (0.95, 0.6, 0.3, 0.18):
            plant.state.soc_kwh = soc_frac * self.cfg.battery.capacity_kwh
            view = plant.view(plant.state.soc_kwh)
            action = Action(battery_kw=view.max_discharge_kw)
            filtered, report = filt.apply(action, view, scenarios, backup)
            self.assertGreaterEqual(filtered.diesel_kw, action.diesel_kw - 1e-9)
            self.assertGreaterEqual(filtered.shed_kw, action.shed_kw - 1e-9)
            self.assertEqual(report.intervened, filtered != action)

    def test_backup_energy_is_monotone_in_criticality(self):
        forecaster = build_forecaster("copula", seed=0)
        scenarios = forecaster.predict(context(self.cfg, self.dataset, self.cfg.sim.start_index), 40)
        low = backup_energy_kwh(scenarios, self.cfg)
        harsher = Config()
        harsher.site.critical_load_frac = 0.9
        high = backup_energy_kwh(scenarios, harsher)
        self.assertTrue(np.all(high >= low - 1e-9))


class ScenarioForecasts(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.dataset = Simulation(self.cfg).dataset
        self.ctx = context(self.cfg, self.dataset, self.cfg.sim.start_index + 60)

    def test_every_forecaster_is_physically_admissible(self):
        for name in ("persistence", "quantile", "copula"):
            with self.subTest(name):
                s = build_forecaster(name, seed=0).predict(self.ctx, 30)
                self.assertTrue(np.all(s.pv >= -1e-9), "negative PV")
                self.assertTrue(np.all(s.pv <= 1.2 * self.ctx.clearsky_kw[None, :] + 1e-6), "beats geometry")
                self.assertTrue(np.all(s.load >= -1e-9))
                self.assertTrue(np.all(s.wind <= self.cfg.site.wind_kw + 1e-6))
                self.assertEqual(s.pv.shape, (30, self.cfg.control.horizon))

    def test_correlated_errors_persist_but_independent_ones_do_not(self):
        """The property the whole reserve argument rests on."""
        daily = lambda s: s.renewable.sum(axis=1)
        spread = lambda s: float(np.std(daily(s)))
        independent = build_forecaster("quantile", seed=0).predict(self.ctx, 200)
        correlated = build_forecaster("copula", seed=0).predict(self.ctx, 200)
        self.assertGreater(spread(correlated), spread(independent))


class ClosedLoop(unittest.TestCase):
    def test_cyber_event_changes_information_not_physics(self):
        """A spoofed sensor may mislead the controller; it cannot move energy."""
        cfg = Config()
        spec = StackSpec("s", "test", forecaster="copula", controller="rule", safety_filter=False)
        clean, attacked = Simulation(cfg, specs=[spec]), Simulation(cfg, specs=[spec])
        attacked.inject("soc_spoof", at=attacked.t, duration=4, offset_frac=0.4)

        for _ in range(3):
            a = clean.step()["stacks"]["s"]
            b = attacked.step()["stacks"]["s"]
            self.assertAlmostEqual(
                b["estimate"]["true_soc_kwh"], a["estimate"]["true_soc_kwh"], delta=1.0
            )

    def test_detector_refuses_a_spoofed_soc(self):
        """The defence that the safety barrier depends on."""
        cfg = Config()
        spec = StackSpec("s", "test", forecaster="copula", controller="rule", safety_filter=False)
        simulation = Simulation(cfg, specs=[spec])
        offset = 0.4 * cfg.battery.capacity_kwh
        simulation.inject("soc_spoof", at=simulation.t, duration=4, offset_frac=0.4)

        for _ in range(3):
            estimate = simulation.step()["stacks"]["s"]["estimate"]
            self.assertTrue(estimate["alarm"], "spoof went undetected")
            # the controller keeps believing the model, not the sensor
            error = abs(estimate["soc_kwh"] - estimate["true_soc_kwh"])
            self.assertLess(error, offset / 2, "estimate followed the spoofed reading")

    def test_mpc_produces_feasible_actions(self):
        cfg = Config()
        simulation = Simulation(cfg, specs=[StackSpec("s", "mpc", controller="mpc")])
        for _ in range(6):
            stack = simulation.step()["stacks"]["s"]
            self.assertEqual(stack["plan"]["status"], "ok")
            self.assertGreaterEqual(stack["flows"]["soc_frac"], 0.0)
            self.assertLessEqual(stack["action"]["diesel_kw"], cfg.diesel.power_kw + 1e-6)

    def test_stl_monitor_flags_a_real_violation(self):
        cfg = Config()
        cfg.battery.soc_init = 0.16  # start nearly empty ...
        simulation = Simulation(cfg, specs=[StackSpec("s", "rule", controller="rule", safety_filter=False)])
        simulation.inject("cloudy_spell", at=simulation.t, duration=48)
        simulation.inject("diesel_failure", at=simulation.t, duration=48)  # ... with no way out
        result = simulation.run(12)
        self.assertFalse(result["stl"]["s"]["supply"]["satisfied"])
        self.assertGreater(result["s"]["unserved_kwh"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
