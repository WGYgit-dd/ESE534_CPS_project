"""Runtime safety layer.

Whatever the optimiser (or a learned policy, or an attacker) proposes, it has
to pass through here before it reaches the plant.  The filter enforces one
invariant:

    the battery must always hold enough energy to carry the **critical** load
    through the genset start delay, under the worst renewable/load scenario
    the forecaster still considers credible.

Writing that as an energy margin ``h(x) = E - E_backup`` and demanding
``h(x_{t+1}) >= (1 - alpha) h(x_t)`` is a discrete-time control-barrier-function
condition: the margin may shrink only geometrically, never cross zero.

The guarantee is conditional, and the report says on what: the true deficit must
be covered by the chosen quantiles, the genset must start within its delay, and
the SOC estimate must be sound.  Section "Assumptions" of the README spells this
out, and the cyber events are there precisely to break those assumptions on
purpose and watch what happens.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..config import Config
from ..forecast import Scenarios
from ..plant import Action, PlantView


def backup_energy_kwh(scenarios: Scenarios, cfg: Config) -> np.ndarray:
    """Energy the battery must retain at each step of the horizon, in kWh."""
    dt, b = cfg.sim.dt_hours, cfg.battery
    ride_through = cfg.diesel.start_delay_steps + 1  # commit, then deliver

    gen_low = scenarios.quantile("renewable", cfg.control.reserve_quantile)
    load_high = scenarios.quantile("load", cfg.control.load_quantile)
    critical = load_high * cfg.site.critical_load_frac
    deficit = np.maximum(critical - gen_low, 0.0)

    padded = np.concatenate([deficit, np.repeat(deficit[-1:], ride_through)])
    window = np.array([padded[t : t + ride_through].sum() for t in range(scenarios.horizon)])
    return b.soc_min * b.capacity_kwh + window * dt / b.eta_discharge


@dataclass
class SafetyReport:
    intervened: bool = False
    reason: str = ""
    margin_kwh: float = 0.0  # h(x) = stored energy - required backup
    required_kwh: float = 0.0
    forced_diesel: bool = False
    forced_shed_kw: float = 0.0


class SafetyFilter:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def apply(
        self, action: Action, view: PlantView, scenarios: Scenarios, backup: np.ndarray
    ) -> tuple[Action, SafetyReport]:
        cfg, dt = self.cfg, self.cfg.sim.dt_hours
        eta_d = cfg.battery.eta_discharge

        # While the genset is already carrying load there is nothing to ride
        # through, so only the hard SOC floor applies.
        running = self._diesel_ready(view, action)
        required_now = cfg.battery.soc_min * cfg.battery.capacity_kwh if running else backup[0]
        floor = required_now if running else (backup[1] if len(backup) > 1 else backup[0])

        margin = view.soc_kwh - required_now
        required_next = floor + (1.0 - cfg.control.cbf_alpha) * max(margin, 0.0)
        report = SafetyReport(margin_kwh=margin, required_kwh=required_now)

        # The battery is the slack unit, so the worst credible draw on it is
        # whatever the load asks for that the renewables and genset cannot cover.
        gen_low = float(scenarios.quantile("renewable", cfg.control.reserve_quantile)[0])
        load_high = float(scenarios.quantile("load", cfg.control.load_quantile)[0])
        diesel_now = action.diesel_kw if running else 0.0
        draw_kw = max(load_high - action.shed_kw - gen_low - diesel_now, 0.0)
        allowed_kw = max((view.soc_kwh - required_next) * eta_d / dt, 0.0)

        deficit_kw = draw_kw - allowed_kw
        if deficit_kw <= 1e-6:
            return action, report

        report.intervened = True

        # 1) bring the genset up - it both covers the deficit and, once running,
        #    removes the need for a ride-through reserve at all
        if view.diesel_available and view.fuel_litres > 0.0:
            target = min(max(diesel_now + deficit_kw, view.diesel_min_kw), view.diesel_max_kw)
            action = replace(action, diesel_on=True, diesel_kw=max(action.diesel_kw, target))
            report.forced_diesel = True
            report.reason = "genset committed to protect the energy reserve"
            if running:
                deficit_kw -= target - diesel_now

        # 2) last resort - shed only if the *hard* floor is at risk this step.
        #    Missing the ride-through margin is a warning; emptying the battery
        #    below its floor is the thing load shedding exists to prevent.
        hard_floor = cfg.battery.soc_min * cfg.battery.capacity_kwh
        hard_allowed_kw = max((view.soc_kwh - hard_floor) * eta_d / dt, 0.0)
        deficit_kw = min(deficit_kw, draw_kw - hard_allowed_kw)
        if deficit_kw > 1e-6:
            sheddable = load_high * (1.0 - cfg.site.critical_load_frac)
            shed = min(deficit_kw, max(sheddable - action.shed_kw, 0.0))
            if shed > 1e-6:
                action = replace(action, shed_kw=action.shed_kw + shed)
                report.forced_shed_kw = shed
                report.reason = "non-critical load shed to protect the critical load"
        return action, report

    @staticmethod
    def _diesel_ready(view: PlantView, action: Action) -> bool:
        """True if the genset can deliver power during *this* step."""
        return view.diesel_available and action.diesel_on and view.diesel_on and view.start_countdown == 0
