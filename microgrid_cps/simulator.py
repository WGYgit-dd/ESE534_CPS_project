"""The closed loop.

One :class:`Stack` is a complete energy-management system - plant, sensors,
estimator, forecaster, controller, safety filter, monitor - and a
:class:`Simulation` runs several stacks side by side on the *same* exogenous
data and the *same* injected events.  That is what makes the A/B comparison
fair: the two systems differ only in their computation, never in their weather.

Order within one step, and the reason for it:

    events -> plant availability      (the world changes first)
    sensors -> cyber events           (then what we are told about it)
    estimator                         (then what we choose to believe)
    forecaster -> scenarios           (then what we expect next)
    controller -> safety filter       (then what we decide)
    plant.step                        (and finally what physically happens)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
from time import perf_counter

from .config import Config
from .control import SafetyFilter, backup_energy_kwh, build_controller
from .control.safety import SafetyReport, undetectable_error_kwh
from .data import Dataset, sun_elevation_deg, synthesize
from .estimator import EnergyEstimator
from .events import CATALOG, EventBook
from .forecast import ForecastContext, build_forecaster
from .monitor import STLMonitor, Sample
from .plant import Action, Flows, Plant
from .sensors import SensorSuite

@dataclass
class StackSpec:
    key: str
    label: str
    forecaster: str = "copula"
    controller: str = "mpc"
    safety_filter: bool = True
    model_path: str | None = None
    strict_forecaster: bool = False


@dataclass
class KPIs:
    unserved_kwh: float = 0.0
    shed_kwh: float = 0.0
    curtailed_kwh: float = 0.0
    fuel_l: float = 0.0
    diesel_hours: float = 0.0
    interventions: int = 0
    min_soc_frac: float = 1.0
    fuel_left_l: float = 0.0
    alarm_steps: int = 0

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in asdict(self).items()}


class Stack:
    def __init__(self, cfg: Config, spec: StackSpec, dataset: Dataset, seed_offset: int = 0,
                 forecast_cache=None):
        self.cfg = cfg
        self.spec = spec
        self.dataset = dataset
        self.forecast_cache = forecast_cache
        seed = cfg.sim.seed + seed_offset
        self.plant = Plant(cfg)
        self.sensors = SensorSuite(cfg)
        self.estimator = EnergyEstimator(cfg)
        self.forecaster = build_forecaster(
            spec.forecaster,
            seed=seed,
            model_path=spec.model_path,
            denoise_steps=cfg.control.denoise_steps,
            strict_model=spec.strict_forecaster,
        )
        self.controller = build_controller(spec.controller, cfg)
        self.safety = SafetyFilter(cfg) if spec.safety_filter else None
        self.monitor = STLMonitor(cfg)
        self.rng = np.random.default_rng(seed + 17)
        self.kpis = KPIs(fuel_left_l=cfg.diesel.tank_litres)
        self.last_flows = Flows(soc_kwh=self.plant.state.soc_kwh, soc_frac=cfg.battery.soc_init)
        self._history: dict[str, deque] = {
            k: deque(maxlen=cfg.sim.history) for k in ("pv", "wind", "load", "clearsky")
        }

    def warm_start(self, t0: int) -> None:
        """Seed the forecaster's memory with the data just before the window."""
        start = max(t0 - self.cfg.sim.history, 0)
        for t in range(start, t0):
            self._history["pv"].append(self.dataset.pv_kw[t])
            self._history["wind"].append(self.dataset.wind_kw[t])
            self._history["load"].append(self.dataset.load_kw[t])
            self._history["clearsky"].append(self.dataset.clearsky_kw[t])

    def step(self, t: int, events: EventBook) -> dict:
        step_started = perf_counter()
        cfg, data = self.cfg, self.dataset
        dt, horizon = cfg.sim.dt_hours, cfg.control.horizon

        # 1. the world
        events.apply_plant(t, self.plant.state)
        pv_kw, wind_kw, load_kw = events.apply_physical(
            t, float(data.pv_kw[t]), float(data.wind_kw[t]), float(data.load_kw[t])
        )

        # 2. what we are told, 3. what we believe
        measurement = events.apply_measurement(
            t,
            self.sensors.read(self.plant.state, pv_kw, wind_kw, load_kw, self.last_flows.battery_kw),
            cfg.battery.capacity_kwh,
        )
        estimate = self.estimator.update(measurement, float(data.clearsky_kw[t]))
        self._remember(measurement, float(data.clearsky_kw[t]))
        true_soc_before = self.plant.state.soc_kwh

        # 4. what we expect
        weather = events.apply_forecast(t, data.weather_forecast(t, horizon))
        ctx = ForecastContext(
            t=t,
            hour_of_year=float(data.hour_of_year[t]),
            horizon=horizon,
            dt_hours=dt,
            pv_history=np.array(self._history["pv"]),
            wind_history=np.array(self._history["wind"]),
            load_history=np.array(self._history["load"]),
            clearsky_kw=data.clearsky_kw[t : t + horizon],
            clearsky_history=np.array(self._history["clearsky"]),
            history_last_step=t,  # _remember() above already stored step t
            weather=weather,
            pv_capacity_kw=cfg.site.pv_kw,
            wind_capacity_kw=cfg.site.wind_kw,
        )
        if len(ctx.clearsky_kw) < horizon:  # end of dataset
            ctx.clearsky_kw = np.pad(ctx.clearsky_kw, (0, horizon - len(ctx.clearsky_kw)), mode="edge")
        started = perf_counter()
        cache_hit = False
        if self.forecast_cache is None:
            ensemble = self.forecaster.predict(ctx, cfg.control.ensemble_size)
        else:
            ensemble, cache_hit = self.forecast_cache.predict(self.forecaster, ctx, cfg.control.ensemble_size)
        forecast_ms = (perf_counter() - started) * 1000.0
        backup = backup_energy_kwh(ensemble, cfg)

        # 5. what we decide
        view = self.plant.view(estimate.soc_kwh)
        started = perf_counter()
        reduced = ensemble.reduce(cfg.control.n_scenarios, self.rng)
        reduction_ms = (perf_counter() - started) * 1000.0
        started = perf_counter()
        action = self.controller.decide(view, reduced, backup)
        controller_ms = (perf_counter() - started) * 1000.0
        delta = undetectable_error_kwh(cfg)  # already inside backup; report it apart
        report = SafetyReport(
            margin_kwh=estimate.soc_kwh - backup[0], required_kwh=backup[0] - delta, attack_margin_kwh=delta
        )
        safety_ms = 0.0
        if self.safety is not None:
            started = perf_counter()
            action, report = self.safety.apply(action, view, ensemble, backup)
            safety_ms = (perf_counter() - started) * 1000.0

        # 6. what happens
        started = perf_counter()
        flows = self.plant.step(action, pv_kw, wind_kw, load_kw)
        plant_ms = (perf_counter() - started) * 1000.0
        self.last_flows = flows
        mode = self._mode(measurement, weather, estimate, report)
        self._accumulate(flows, estimate, report, dt)
        self.monitor.update(
            Sample(
                t=t,
                unserved_kw=flows.unserved_kw,
                soc_frac=flows.soc_frac,
                load_kw=load_kw,
                served_kw=flows.load_kw,
                alarm=estimate.alarm,
                safe_mode=mode != "normal",
            )
        )
        next_backup = backup[1] if len(backup) > 1 else backup[0]
        evaluation = {
            "critical_unserved_kw": max(load_kw * cfg.site.critical_load_frac - flows.load_kw, 0.0),
            "h_estimate_pre_kwh": estimate.soc_kwh - backup[0],
            "h_true_pre_kwh": true_soc_before - backup[0],
            "h_true_post_kwh": flows.soc_kwh - next_backup,
            "cbf_constraint_violation": (
                self.safety is not None and flows.soc_kwh < report.required_next_kwh - 1e-6
            ),
            "cbf_infeasible": self.safety is not None and report.constraint_slack_kw > 1e-6,
        }
        if delta > 0 and self.safety is not None:
            evaluation["part3_sensor_pre_kwh"] = measurement.soc_kwh
            evaluation["part3_true_energy_pre_kwh"] = true_soc_before
            evaluation["part3_estimated_tight_pre_kwh"] = report.margin_kwh
            evaluation["part3_true_physical_pre_kwh"] = true_soc_before - report.required_kwh
            evaluation["part3_hidden_violation"] = report.margin_kwh >= 0 and true_soc_before < report.required_kwh
        timings = {
            "diffusion_inference_ms": round(forecast_ms, 3),
            "scenario_reduction_ms": round(reduction_ms, 3),
            "mpc_solve_ms": round(controller_ms, 3) if self.spec.controller == "mpc" else 0.0,
            "controller_ms": round(controller_ms, 3),
            "cbf_ms": round(safety_ms, 3),
            "plant_ms": round(plant_ms, 3),
            "forecast_cache_hit": cache_hit,
            "total_ms": round((perf_counter() - step_started) * 1000.0, 3),
        }
        return self._telemetry(flows, estimate, report, ensemble, backup, mode, action, evaluation, timings)

    # -- helpers ----------------------------------------------------------- #

    def _remember(self, measurement, clearsky_kw: float) -> None:
        self._history["pv"].append(measurement.pv_kw)
        self._history["wind"].append(measurement.wind_kw)
        self._history["load"].append(measurement.load_kw)
        self._history["clearsky"].append(clearsky_kw)

    def _mode(self, measurement, weather, estimate, report: SafetyReport) -> str:
        if not measurement.valid:
            return "degraded"
        if estimate.alarm:
            return "guarded"
        if weather is None:
            return "degraded"
        return "protected" if report.intervened else "normal"

    def _accumulate(self, flows: Flows, estimate, report: SafetyReport, dt: float) -> None:
        k = self.kpis
        k.unserved_kwh += flows.unserved_kw * dt
        k.shed_kwh += flows.shed_kw * dt
        k.curtailed_kwh += flows.curtailed_kw * dt
        k.fuel_l += flows.fuel_l
        k.diesel_hours += dt if flows.diesel_kw > 0 else 0.0
        k.interventions += int(report.intervened)
        k.alarm_steps += int(estimate.alarm)
        k.min_soc_frac = min(k.min_soc_frac, flows.soc_frac)
        k.fuel_left_l = flows.fuel_litres_left

    def _telemetry(self, flows, estimate, report, ensemble, backup, mode, action: Action,
                   evaluation: dict, timings: dict) -> dict:
        quantile = lambda series, q: np.round(ensemble.quantile(series, q), 2).tolist()
        return {
            "label": self.spec.label,
            "mode": mode,
            "flows": {k: round(v, 2) for k, v in asdict(flows).items()},
            "action": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(action).items()},
            "estimate": {
                "soc_kwh": round(estimate.soc_kwh, 2),
                "true_soc_kwh": round(self.plant.state.soc_kwh, 2),
                "innovation_kwh": round(estimate.innovation_kwh, 2),
                "cusum": round(estimate.cusum, 2),
                "alarm": estimate.alarm,
                "reason": estimate.reason,
            },
            "safety": {
                "intervened": report.intervened,
                "reason": report.reason,
                "margin_kwh": round(report.margin_kwh, 2),
                "required_kwh": round(report.required_kwh, 2),
                "attack_margin_kwh": round(report.attack_margin_kwh, 2),
                "forced_diesel": report.forced_diesel,
                "forced_shed_kw": round(report.forced_shed_kw, 2),
                "required_next_kwh": round(report.required_next_kwh, 2),
                "constraint_slack_kw": round(report.constraint_slack_kw, 3),
                "constraint_feasible": report.constraint_slack_kw <= 1e-6,
            },
            "forecast": {
                "renewable": {q: quantile("renewable", v) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
                "pv": {q: quantile("pv", v) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
                "wind": {q: quantile("wind", v) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
                "load": {q: quantile("load", v) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
                "backup_kwh": np.round(backup, 1).tolist(),
                "method": ensemble.name,
                "n": ensemble.n,
            },
            "plan": getattr(self.controller, "last_plan", None),
            "kpis": self.kpis.as_dict(),
            "stl": self.monitor.summary(),
            "evaluation": evaluation,
            "timing_ms": timings,
        }


class Simulation:
    def __init__(self, cfg: Config | None = None, dataset: Dataset | None = None,
                 specs: list[StackSpec] | None = None, forecast_cache=None):
        self.cfg = cfg or Config()
        self.dataset = dataset or synthesize(self.cfg)
        self.specs = specs or default_specs(self.cfg)
        self.forecast_cache = forecast_cache
        self.events = EventBook()
        self.reset()

    def reset(self, keep_events: bool = False) -> None:
        if not keep_events:
            self.events.clear()
        self.t = self.cfg.sim.start_index
        self.stacks = [Stack(self.cfg, s, self.dataset, i * 101, self.forecast_cache)
                       for i, s in enumerate(self.specs)]
        for stack in self.stacks:
            stack.warm_start(self.t)

    @property
    def finished(self) -> bool:
        return self.t >= len(self.dataset) - self.cfg.control.horizon - 1

    def inject(self, name: str, at: int | None = None, **params):
        return self.events.add(name, self.t if at is None else at, **params)

    def step(self) -> dict:
        t = self.t
        payload = {
            "t": t,
            "hour": float(self.dataset.hour_of_year[t]),
            "clock": _clock(self.dataset.hour_of_year[t]),
            "exogenous": {
                "pv_available_kw": round(float(self.dataset.pv_kw[t]), 2),
                "wind_available_kw": round(float(self.dataset.wind_kw[t]), 2),
                "load_kw": round(float(self.dataset.load_kw[t]), 2),
                "clearsky_kw": round(float(self.dataset.clearsky_kw[t]), 2),
                "cloud": round(float(self.dataset.cloud[t]), 2),
                "cloud_effective": round(self._effective_cloud(t), 2),
                "temp_c": round(float(self.dataset.temp_c[t]), 1),
                "sun_elevation_deg": round(float(self._sun(self.dataset.hour_of_year[t])), 1),
                "sun_path_deg": np.round(
                    self._sun(np.floor(self.dataset.hour_of_year[t] / 24.0) * 24.0 + np.arange(0.0, 24.5, 0.5)), 1
                ).tolist(),
            },
            "events": [
                {
                    "name": e.name,
                    "label": CATALOG[e.name][1],
                    "family": e.family,
                    "remaining": e.end - t,
                }
                for e in self.events.active(t)
            ],
            "stacks": {s.spec.key: s.step(t, self.events) for s in self.stacks},
        }
        self.t += 1
        return payload

    def run(self, steps: int, progress: bool = False) -> dict:
        last = {}
        for i in range(steps):
            if self.finished:
                break
            last = self.step()
            if progress and i % 24 == 0:
                print(f"  step {i:4d}  {last['clock']}", flush=True)
        return {key: stack.kpis.as_dict() for key, stack in zip(self._keys(), self.stacks)} | {
            "stl": {key: stack.monitor.summary() for key, stack in zip(self._keys(), self.stacks)},
            "last": last,
        }

    # -- display-only quantities (never read by any controller) ---------- #

    def _sun(self, hour_of_year):
        return sun_elevation_deg(hour_of_year, self.cfg.site.latitude, self.dataset.longitude)

    def _effective_cloud(self, t: int) -> float:
        """Cloud fraction the sky actually has, including injected weather events.

        An injected overcast spell or cloud edge cuts PV by ``severity`` but
        leaves the dataset's ``cloud`` column untouched.  Fold the events in
        through the generator's own relation k = 1 - 0.8 * cloud, so the sky
        drawn matches the PV the plant sees.  Equipment faults (pv_fault) are
        deliberately excluded: they dim the array, not the sky.
        """
        k = 1.0 - 0.8 * float(self.dataset.cloud[t])
        for e in self.events.active(t):
            if e.name in ("cloudy_spell", "pv_ramp"):
                k *= 1.0 - float(e.get("severity"))
        return float(np.clip((1.0 - k) / 0.8, 0.0, 1.0))

    def _keys(self) -> list[str]:
        return [s.key for s in self.specs]


def default_specs(cfg: Config) -> list[StackSpec]:
    """Baseline vs the full CPS stack - the comparison the dashboard shows."""
    return [
        StackSpec("baseline", "Rule-based EMS", forecaster="persistence", controller="rule", safety_filter=False),
        StackSpec(
            "cps",
            "Scenario MPC + safety filter",
            forecaster=cfg.control.forecaster,
            controller=cfg.control.controller,
            safety_filter=cfg.control.safety_filter,
        ),
    ]


def _clock(hour_of_year: float) -> str:
    day = int(hour_of_year // 24) + 1
    return f"Day {day}  {int(hour_of_year % 24):02d}:00"
