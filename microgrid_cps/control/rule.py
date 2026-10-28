"""Threshold controller - the baseline every real remote microgrid still uses.

No look-ahead: it balances the current step and starts the genset when the SOC
falls below a threshold.  Its failure mode is exactly the one the project is
about - by the time the SOC is low, a multi-day overcast spell has already
removed the option of preparing.
"""

from __future__ import annotations

from ..config import Config
from ..forecast import Scenarios
from ..plant import Action, PlantView


class RuleController:
    name = "rule"

    def __init__(self, cfg: Config, start_soc: float = 0.30, stop_soc: float = 0.65):
        self.cfg = cfg
        self.start_soc = start_soc
        self.stop_soc = stop_soc

    def decide(self, view: PlantView, scenarios: Scenarios, backup=None) -> Action:
        renewable = float(scenarios.renewable[:, 0].mean())
        load = float(scenarios.load[:, 0].mean())
        net = renewable - load  # > 0 surplus, < 0 deficit

        if net >= 0:
            charge = min(net, view.max_charge_kw)
            keep_running = view.diesel_on and view.diesel_committed_steps < self.cfg.diesel.min_up_steps
            return Action(
                battery_kw=-charge,
                diesel_on=keep_running,
                diesel_kw=view.diesel_min_kw if keep_running else 0.0,
            )

        deficit = -net
        discharge = min(deficit, view.max_discharge_kw)
        remaining = deficit - discharge
        start_genset = view.diesel_available and (
            remaining > 1e-6 or view.soc_frac < self.start_soc or view.diesel_on and view.soc_frac < self.stop_soc
        )
        diesel_kw = 0.0
        if start_genset:
            diesel_kw = min(max(remaining, view.diesel_min_kw), view.diesel_max_kw)
        return Action(battery_kw=discharge, diesel_on=start_genset, diesel_kw=diesel_kw)
