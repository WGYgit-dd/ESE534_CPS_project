"""All tunable parameters of the islanded-microgrid CPS in one place.

Every module takes a :class:`Config` (or one of its sections) and never hides
magic numbers of its own.  Override anything from a JSON file::

    cfg = Config.load("my_case.json")   # partial overrides are merged
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path


@dataclass
class SiteSpec:
    """Generation and demand sizing of the community."""

    pv_kw: float = 150.0  # PV array nameplate
    wind_kw: float = 100.0  # wind turbine nameplate
    households: int = 60
    critical_load_frac: float = 0.35  # share that must never be shed
    latitude: float = 63.4  # Rye, Norway (used by the clear-sky model)
    longitude: float = 10.11  # degrees east; shifts UTC timestamps to local solar time
    # PV array geometry.  Not published for the Rye dataset: inverted from the
    # measured output envelope by scripts/fit_pv_geometry.py (5 deg / 10 deg grid).
    # Used for measured data only; the synthetic generator keeps a horizontal array.
    pv_tilt_deg: float = 35.0  # from horizontal
    pv_azimuth_deg: float = 170.0  # compass bearing the array faces, 180 = due south


@dataclass
class BatterySpec:
    capacity_kwh: float = 400.0
    power_kw: float = 150.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.15  # fraction of capacity
    soc_max: float = 0.95
    soc_init: float = 0.60


@dataclass
class DieselSpec:
    power_kw: float = 120.0
    min_load_frac: float = 0.30  # a running genset must carry at least this
    start_delay_steps: int = 1  # command -> power available
    min_up_steps: int = 2  # once started, keep running this long
    fuel_marginal_l_per_kwh: float = 0.25
    fuel_noload_l_per_h: float = 3.0
    tank_litres: float = 400.0  # fuel on site; resupply is a boat away


@dataclass
class CostSpec:
    """Economic weights.  Unserved energy dominates by design."""

    unserved_per_kwh: float = 50.0
    fuel_per_litre: float = 1.20
    curtail_per_kwh: float = 0.01
    startup: float = 10.0
    cycle_per_kwh: float = 0.02  # discourages pointless battery churn
    reserve_shortfall_per_kwh: float = 20.0  # soft version of the safety margin


@dataclass
class ControlSpec:
    horizon: int = 24  # steps of look-ahead
    n_scenarios: int = 8  # scenarios kept for the stochastic MPC
    commitment_steps: int = 8  # steps with a binary genset decision; the
    # rest of the horizon is relaxed to [0, 1] because only the near-term
    # commitment is implemented, and it keeps the MILP real-time
    forecaster: str = "copula"  # persistence | quantile | copula | diffusion
    ensemble_size: int = 60  # scenarios drawn per step for statistics, before reduction
    denoise_steps: int | None = None  # diffusion only; None = every trained step
    controller: str = "mpc"  # rule | mpc
    safety_filter: bool = True
    cbf_alpha: float = 0.8  # 0 = never let the margin shrink, 1 = no constraint
    terminal_soc: float = 0.35  # fraction, end-of-horizon reserve
    fuel_reserve_hours: float = 72.0  # the tank must last this long, so the
    # MPC may spend only horizon/fuel_reserve_hours of it per solve
    reserve_quantile: float = 0.10  # worst-case renewable quantile for backup
    load_quantile: float = 0.90  # worst-case load quantile for backup
    # Part 3: extra reserve against SOC errors the detector cannot see.
    # none  - h >= 0 on the estimate (original behaviour)
    # tight - h >= K (delta N + tau) + 3 sigma, the worst error a CUSUM-stealthy
    #         attack can build in N steps (see safety.undetectable_error_kwh)
    # naive - h >= delta N + tau, the looser hand-derived version
    attack_margin: str = "none"
    attack_window_steps: int = 24  # N_max: longest stealthy attack covered


@dataclass
class SensorSpec:
    soc_noise_kwh: float = 2.0
    power_noise_frac: float = 0.02
    weather_available: bool = True


@dataclass
class DetectorSpec:
    """Kalman filter on stored energy + CUSUM on its residual."""

    process_var: float = 4.0  # (kWh)^2
    measurement_var: float = 4.0  # (kWh)^2
    cusum_drift_kwh: float = 2.0  # allowance before the statistic grows
    cusum_threshold: float = 25.0
    clear_steps: int = 3  # consecutive quiet steps needed to clear an alarm
    # What to do once an alarm is raised.
    # none     - original: keep integrating the CUSUM while coasting on the model.
    #            The stale offset keeps feeding it, so recovery can take hundreds
    #            of steps or never happen (Part C E6, Part 3 finding 3).
    # reanchor - freeze the CUSUM, watch the residual sensor - model; once it is
    #            steady for clear_steps, clear if it is back within noise, re-anchor
    #            to the sensor if it reads LOWER (the safe direction), and keep
    #            holding the model if it reads higher (what an attacker wants).
    recovery: str = "none"


@dataclass
class SimSpec:
    dt_hours: float = 1.0
    start_index: int = 24 * 120  # start of the demo window (early May)
    history: int = 48  # steps of past data handed to the forecaster
    seed: int = 7
    days: int = 365  # length of the synthetic dataset


@dataclass
class Config:
    site: SiteSpec = field(default_factory=SiteSpec)
    battery: BatterySpec = field(default_factory=BatterySpec)
    diesel: DieselSpec = field(default_factory=DieselSpec)
    cost: CostSpec = field(default_factory=CostSpec)
    control: ControlSpec = field(default_factory=ControlSpec)
    sensor: SensorSpec = field(default_factory=SensorSpec)
    detector: DetectorSpec = field(default_factory=DetectorSpec)
    sim: SimSpec = field(default_factory=SimSpec)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path:
            _merge(cfg, json.loads(Path(path).read_text()))
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(obj, overrides: dict) -> None:
    """Recursively apply a (possibly partial) dict onto a dataclass instance."""
    known = {f.name for f in fields(obj)}
    for key, value in overrides.items():
        if key not in known:
            raise KeyError(f"unknown config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, value)
