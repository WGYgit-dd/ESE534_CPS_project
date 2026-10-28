"""Physical layer: battery, diesel genset and the instantaneous power balance.

The plant is the only object allowed to change physical state.  It accepts a
*command* and projects it onto what is physically possible, so a buggy or
malicious controller can never make the simulation violate physics - it can
only cause bad outcomes (unserved energy, wasted fuel), which is exactly the
behaviour we want to study.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .config import Config


@dataclass
class Action:
    """What the controller asks for during one step."""

    battery_kw: float = 0.0  # > 0 discharge, < 0 charge
    diesel_on: bool = False
    diesel_kw: float = 0.0
    shed_kw: float = 0.0


@dataclass
class PlantState:
    soc_kwh: float
    diesel_on: bool = False
    diesel_up_steps: int = 0  # steps the genset has been committed
    start_countdown: int = 0  # steps left before it can deliver power
    diesel_available: bool = True  # cleared by a failure event
    pv_derate: float = 0.0  # fraction of the array lost to a fault
    fuel_litres: float = 0.0  # what is left in the tank


@dataclass
class Flows:
    """Energy accounting for one step, all powers in kW averaged over dt."""

    pv_kw: float = 0.0  # used, i.e. after curtailment
    wind_kw: float = 0.0
    pv_available_kw: float = 0.0  # what the resource offered
    wind_available_kw: float = 0.0
    diesel_kw: float = 0.0
    battery_kw: float = 0.0  # realised, sign as in Action
    battery_setpoint_kw: float = 0.0  # what the EMS planned
    load_kw: float = 0.0  # demand actually served
    shed_kw: float = 0.0
    curtailed_kw: float = 0.0
    dumped_kw: float = 0.0  # surplus the system had to burn off
    unserved_kw: float = 0.0
    fuel_l: float = 0.0
    fuel_litres_left: float = 0.0
    soc_kwh: float = 0.0
    soc_frac: float = 0.0


@dataclass
class PlantView:
    """Read-only picture of the plant, built from the *estimated* SOC.

    Controllers and the safety filter see only this, never :class:`PlantState`,
    so a spoofed SOC propagates exactly as far as it would in a real EMS.
    """

    soc_kwh: float
    soc_frac: float
    max_discharge_kw: float
    max_charge_kw: float
    diesel_on: bool
    diesel_available: bool
    diesel_committed_steps: int
    start_countdown: int
    diesel_min_kw: float  # nameplate minimum load when running
    diesel_max_kw: float
    fuel_litres: float


class Plant:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dt = cfg.sim.dt_hours
        self.state = PlantState(
            soc_kwh=cfg.battery.soc_init * cfg.battery.capacity_kwh,
            fuel_litres=cfg.diesel.tank_litres,
        )

    # -- limits the controller and the safety filter also need to know ------ #

    def battery_limits_kw(self, soc_kwh: float | None = None) -> tuple[float, float]:
        """(max discharge, max charge) honouring both power and energy bounds."""
        b, soc = self.cfg.battery, self.state.soc_kwh if soc_kwh is None else soc_kwh
        usable = max(soc - b.soc_min * b.capacity_kwh, 0.0)
        headroom = max(b.soc_max * b.capacity_kwh - soc, 0.0)
        return (
            min(b.power_kw, usable * b.eta_discharge / self.dt),
            min(b.power_kw, headroom / (b.eta_charge * self.dt)),
        )

    def diesel_limits_kw(self, state: PlantState | None = None) -> tuple[float, float]:
        """(min, max) output of the genset right now; (0, 0) if it cannot run."""
        s, d = state or self.state, self.cfg.diesel
        if not (s.diesel_available and s.diesel_on and s.start_countdown == 0):
            return 0.0, 0.0
        # an empty tank is just as disabling as a mechanical failure
        burnable = s.fuel_litres - d.fuel_noload_l_per_h * self.dt
        if burnable <= 0:
            return 0.0, 0.0
        fuel_limited = burnable / (d.fuel_marginal_l_per_kwh * self.dt)
        max_kw = min(d.power_kw, fuel_limited)
        return min(d.min_load_frac * d.power_kw, max_kw), max_kw

    def view(self, soc_kwh: float) -> PlantView:
        s, d, b = self.state, self.cfg.diesel, self.cfg.battery
        max_dis, max_chg = self.battery_limits_kw(soc_kwh)
        return PlantView(
            soc_kwh=soc_kwh,
            soc_frac=soc_kwh / b.capacity_kwh,
            max_discharge_kw=max_dis,
            max_charge_kw=max_chg,
            diesel_on=s.diesel_on,
            diesel_available=s.diesel_available,
            diesel_committed_steps=s.diesel_up_steps,
            start_countdown=s.start_countdown,
            diesel_min_kw=d.min_load_frac * d.power_kw,
            diesel_max_kw=d.power_kw,
            fuel_litres=s.fuel_litres,
        )

    # -- the one state transition ------------------------------------------ #

    def step(self, action: Action, pv_kw: float, wind_kw: float, load_kw: float) -> Flows:
        """Apply one command.

        The battery inverter is grid-forming, so within a step it is the slack
        unit: it absorbs whatever imbalance the genset and the load leave
        behind, up to its power and energy limits.  ``action.battery_kw`` is
        therefore the EMS's *plan*, reported for comparison, while the realised
        power follows the physics.  What the EMS really controls is the genset
        and the shed - and that is what the reserve decision rests on.
        """
        cfg, s, dt = self.cfg, self.state, self.dt

        s = self._advance_commitment(s, action.diesel_on)
        pv_kw = max(pv_kw * (1.0 - s.pv_derate), 0.0)

        # shedding may never touch the critical fraction of the load
        sheddable = load_kw * (1.0 - cfg.site.critical_load_frac)
        shed = min(max(action.shed_kw, 0.0), sheddable)
        demand = load_kw - shed

        dg_min, dg_max = self.diesel_limits_kw(s)
        diesel = min(max(action.diesel_kw, dg_min), dg_max)

        renewable = pv_kw + wind_kw
        max_dis, max_chg = self.battery_limits_kw(s.soc_kwh)
        imbalance = demand - renewable - diesel  # > 0 deficit, < 0 surplus
        battery = min(max(imbalance, -max_chg), max_dis)
        residual = imbalance - battery

        curtailed = dumped = unserved = 0.0
        if residual > 0:
            unserved = residual
        elif residual < 0:
            surplus = -residual
            backed_off = min(surplus, max(diesel - dg_min, 0.0))  # cut fuel first
            diesel -= backed_off
            surplus -= backed_off
            curtailed = min(surplus, renewable)  # then spill free energy
            dumped = surplus - curtailed  # the rest goes to the dump load

        used_renewable = renewable - curtailed
        pv_used = min(pv_kw, used_renewable)
        wind_used = used_renewable - pv_used

        if battery >= 0:
            s.soc_kwh -= battery * dt / cfg.battery.eta_discharge
        else:
            s.soc_kwh += -battery * dt * cfg.battery.eta_charge
        s.soc_kwh = min(max(s.soc_kwh, 0.0), cfg.battery.capacity_kwh)

        fuel = 0.0
        if diesel > 0 or (s.diesel_on and s.start_countdown == 0 and s.diesel_available):
            fuel = cfg.diesel.fuel_noload_l_per_h * dt + cfg.diesel.fuel_marginal_l_per_kwh * diesel * dt
        s.fuel_litres = max(s.fuel_litres - fuel, 0.0)

        self.state = s
        return Flows(
            pv_kw=pv_used,
            wind_kw=wind_used,
            pv_available_kw=pv_kw,
            wind_available_kw=wind_kw,
            diesel_kw=diesel,
            battery_kw=battery,
            battery_setpoint_kw=action.battery_kw,
            load_kw=demand - unserved,
            shed_kw=shed,
            curtailed_kw=curtailed,
            dumped_kw=dumped,
            unserved_kw=unserved,
            fuel_l=fuel,
            fuel_litres_left=s.fuel_litres,
            soc_kwh=s.soc_kwh,
            soc_frac=s.soc_kwh / cfg.battery.capacity_kwh,
        )

    def _advance_commitment(self, s: PlantState, want_on: bool) -> PlantState:
        """Genset on/off logic: start delay, minimum up-time, availability."""
        d = self.cfg.diesel
        if not s.diesel_available or s.fuel_litres <= 0.0:
            return replace(s, diesel_on=False, diesel_up_steps=0, start_countdown=0)
        if want_on and not s.diesel_on:
            return replace(s, diesel_on=True, diesel_up_steps=1, start_countdown=d.start_delay_steps)
        if s.diesel_on:
            if not want_on and s.diesel_up_steps >= d.min_up_steps:
                return replace(s, diesel_on=False, diesel_up_steps=0, start_countdown=0)
            return replace(
                s,
                diesel_up_steps=s.diesel_up_steps + 1,
                start_countdown=max(s.start_countdown - 1, 0),
            )
        return s
