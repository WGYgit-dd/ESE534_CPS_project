"""Exogenous time series: PV, wind, load, weather, and the weather forecast.

Two sources are supported and share the same :class:`Dataset` container:

* :func:`synthesize` - a physically grounded generator (clear-sky geometry +
  a two-state cloud regime + a wind/temperature/load model).  It is the default
  so the project runs with no downloads, and the cloud regime deliberately
  produces multi-day overcast spells, which is the extreme event we care about.
* :func:`load_csv` - real measurements (Rye, Mafate, ...).  See README for the
  column mapping.

The dataset also answers *what the controller could have known at decision
time* through :meth:`Dataset.weather_forecast`, which returns a forecast whose
error grows with lead time.  Nothing else in the code may peek at the future.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config


@dataclass
class Dataset:
    """Ground truth of the physical environment, sampled on a fixed grid."""

    dt_hours: float
    hour_of_year: np.ndarray  # (T,) hours since the start of the year
    pv_kw: np.ndarray  # (T,) available PV power (before curtailment)
    wind_kw: np.ndarray  # (T,) available wind power
    load_kw: np.ndarray  # (T,) demand
    clearsky_kw: np.ndarray  # (T,) PV upper bound, the physical ceiling
    cloud: np.ndarray  # (T,) 0 = clear, 1 = fully overcast
    temp_c: np.ndarray  # (T,)
    seed: int = 0
    longitude: float = 0.0  # used to turn the UTC clock into solar time (0 = clock is solar)

    def __len__(self) -> int:
        return len(self.pv_kw)

    @property
    def renewable_kw(self) -> np.ndarray:
        return self.pv_kw + self.wind_kw

    def weather_forecast(self, t0: int, horizon: int) -> dict[str, np.ndarray]:
        """Numerical weather prediction issued at ``t0`` for the next steps.

        Reproducible for a given ``t0`` so repeated calls inside one timestep
        agree.  The error std grows with lead time, which is what makes the
        far end of the horizon genuinely uncertain.
        """
        idx = np.arange(t0, min(t0 + horizon, len(self)))
        rng = np.random.default_rng(self.seed * 1_000_003 + t0)
        lead = np.arange(len(idx), dtype=float)
        sigma = 0.06 + 0.035 * lead  # cloud-fraction error
        cloud = np.clip(self.cloud[idx] + rng.normal(0.0, sigma), 0.0, 1.0)
        temp = self.temp_c[idx] + rng.normal(0.0, 0.5 + 0.12 * lead)
        out = {
            "cloud": cloud,
            "temp_c": temp,
            "clearsky_kw": self.clearsky_kw[idx],
        }
        return _pad_to(out, horizon)


def _pad_to(arrays: dict[str, np.ndarray], horizon: int) -> dict[str, np.ndarray]:
    """Repeat the last sample if the dataset ends inside the horizon."""
    return {
        k: v if len(v) == horizon else np.concatenate([v, np.repeat(v[-1:], horizon - len(v))])
        for k, v in arrays.items()
    }


# --------------------------------------------------------------------------- #
# synthetic generator
# --------------------------------------------------------------------------- #


AIR_MASS_EXPONENT = 1.15  # mild air-mass shaping; exact radiative transfer is irrelevant here


def sun_elevation_deg(hour_of_year, latitude: float, longitude: float = 0.0) -> np.ndarray:
    """Solar elevation above the horizon, same geometry as the clear-sky model."""
    _, _, cos_zenith = _solar_geometry(np.asarray(hour_of_year, dtype=float), latitude, longitude)
    return np.rad2deg(np.arcsin(np.clip(cos_zenith, -1.0, 1.0)))


def _solar_geometry(hour_of_year: np.ndarray, latitude: float, longitude: float):
    """Declination, hour angle and cos(zenith) for UTC ``hour_of_year``."""
    decl = np.deg2rad(23.45) * np.sin(2 * np.pi * (284 + hour_of_year / 24.0) / 365.0)
    solar_hour = (hour_of_year + longitude / 15.0) % 24.0
    omega = np.deg2rad(15.0 * (solar_hour - 12.0))
    phi = np.deg2rad(latitude)
    cos_zenith = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(omega)
    return decl, omega, cos_zenith


def cos_incidence(
    decl: np.ndarray, omega: np.ndarray, latitude: float, tilt_deg: float, azimuth_deg: float
) -> np.ndarray:
    """Angle of incidence on a tilted plane, Duffie & Beckman eq. 1.6.2.

    ``azimuth_deg`` is a compass bearing (180 = south); D&B measure it from
    south with east negative, hence the shift.  ``tilt_deg = 0`` reduces this
    exactly to cos(zenith).
    """
    phi, beta = np.deg2rad(latitude), np.deg2rad(tilt_deg)
    gamma = np.deg2rad(azimuth_deg - 180.0)
    sd, cd, sp, cp = np.sin(decl), np.cos(decl), np.sin(phi), np.cos(phi)
    sb, cb = np.sin(beta), np.cos(beta)
    return (
        sd * sp * cb
        - sd * cp * sb * np.cos(gamma)
        + cd * cp * cb * np.cos(omega)
        + cd * sp * sb * np.cos(gamma) * np.cos(omega)
        + cd * sb * np.sin(gamma) * np.sin(omega)
    )


def _clearsky_shape(hour_of_year, latitude, longitude, tilt_deg, azimuth_deg) -> np.ndarray:
    """Beam on the array plane x the same air-mass term the horizontal model uses.

    Horizontal: cos(z)**1.15 = cos(z) * cos(z)**0.15.  Tilted: the first factor
    becomes cos(incidence); the attenuation term still depends on the zenith.
    Zero when the sun is below the horizon or behind the array plane.
    """
    decl, omega, cos_z = _solar_geometry(hour_of_year, latitude, longitude)
    if tilt_deg == 0.0:
        return np.power(np.clip(cos_z, 0.0, 1.0), AIR_MASS_EXPONENT)
    cos_i = cos_incidence(decl, omega, latitude, tilt_deg, azimuth_deg)
    up = cos_z > 0.0
    return np.where(up, np.clip(cos_i, 0.0, 1.0) * np.power(np.clip(cos_z, 0.0, 1.0), AIR_MASS_EXPONENT - 1.0), 0.0)


def _annual_max_shape(latitude: float, tilt_deg: float, azimuth_deg: float) -> float:
    if tilt_deg == 0.0:  # solar noon at the summer solstice, analytically
        return float(np.clip(np.cos(np.deg2rad(latitude) - np.deg2rad(23.45)), 1e-6, 1.0) ** AIR_MASS_EXPONENT)
    year = np.arange(0.0, 366 * 24, 1.0 / 6.0)  # 10-minute grid, longitude-free (solar clock)
    return max(float(_clearsky_shape(year, latitude, 0.0, tilt_deg, azimuth_deg).max()), 1e-6)


def clearsky_profile(
    hour_of_year: np.ndarray,
    latitude: float,
    pv_kw: float,
    longitude: float = 0.0,
    tilt_deg: float = 0.0,
    azimuth_deg: float = 180.0,
) -> np.ndarray:
    """Clear-sky PV output from solar geometry (no atmosphere model needed).

    Keeping this separate matters beyond data generation: the forecaster works
    in clear-sky index units, and the plausibility check uses it as a hard
    physical ceiling that no sensor reading may exceed.

    ``hour_of_year`` is UTC clock time; ``longitude`` (degrees east) converts
    it to local solar time.  The default 0 treats the clock as solar time,
    which is what the synthetic generator's abstract clock means.

    ``tilt_deg``/``azimuth_deg`` give the array plane (Duffie & Beckman
    incidence angle).  A horizontal plane badly underestimates a tilted array
    when the sun is low: at 63.4N in December the beam transposition ratio is
    over 10, and measured output exceeded the horizontal ceiling in 15-30% of
    winter daylight hours.

    The shape is normalised by its own annual maximum, so the curve peaks at
    exactly ``pv_kw`` for any latitude and array geometry.
    """
    shape = _clearsky_shape(np.asarray(hour_of_year, dtype=float), latitude, longitude, tilt_deg, azimuth_deg)
    return pv_kw * shape / _annual_max_shape(latitude, tilt_deg, azimuth_deg)


def _cloud_series(n_steps: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Two-state daily regime (fair / overcast) with AR(1) hourly texture.

    The overcast state has a 0.55 self-transition, i.e. spells last 2.2 days on
    average and occasionally much longer - the multi-day events the islanded
    microgrid must survive.
    """
    steps_per_day = max(1, int(round(24.0 / dt)))
    n_days = int(np.ceil(n_steps / steps_per_day))
    stay = {0: 0.82, 1: 0.55}
    regime, state = np.empty(n_days, dtype=int), 0
    for d in range(n_days):
        if rng.random() > stay[state]:
            state = 1 - state
        regime[d] = state
    target = np.repeat(np.where(regime == 1, 0.85, 0.22), steps_per_day)[:n_steps]

    cloud, x = np.empty(n_steps), target[0]
    rho = np.exp(-dt / 5.0)  # 5 h correlation time
    for t in range(n_steps):
        x = target[t] + rho * (x - target[t]) + rng.normal(0.0, 0.12)
        cloud[t] = x
    return np.clip(cloud, 0.0, 1.0)


def _wind_power(speed: np.ndarray, rated_kw: float) -> np.ndarray:
    """Standard turbine power curve: cut-in 3, rated 12, cut-out 25 m/s."""
    p = np.zeros_like(speed)
    ramp = (speed >= 3.0) & (speed < 12.0)
    p[ramp] = rated_kw * ((speed[ramp] - 3.0) / 9.0) ** 3
    p[(speed >= 12.0) & (speed < 25.0)] = rated_kw
    return p


def synthesize(cfg: Config) -> Dataset:
    """Generate one year of hourly data consistent with ``cfg``."""
    dt = cfg.sim.dt_hours
    n = int(round(cfg.sim.days * 24.0 / dt))
    rng = np.random.default_rng(cfg.sim.seed)
    hour = np.arange(n) * dt

    clearsky = clearsky_profile(hour, cfg.site.latitude, cfg.site.pv_kw)
    cloud = _cloud_series(n, dt, rng)

    # temperature: seasonal + diurnal swing, colder under thick cloud in winter
    season = -8.0 * np.cos(2 * np.pi * (hour / 24.0 - 15) / 365.0)
    diurnal = 3.5 * np.sin(2 * np.pi * (hour % 24 - 9) / 24.0)
    temp = 6.0 + season + diurnal - 1.5 * cloud + rng.normal(0.0, 1.0, n)

    # PV: clear-sky index driven by cloud, with a small temperature derate
    k_clear = np.clip(1.0 - 0.80 * cloud + rng.normal(0.0, 0.05, n), 0.03, 1.05)
    pv = clearsky * k_clear * (1.0 - 0.004 * np.clip(temp - 25.0, 0.0, None))

    # wind: AR(1) speed, windier when overcast (storm systems)
    speed, s = np.empty(n), 7.0
    rho_w = np.exp(-dt / 8.0)
    for t in range(n):
        mean = 5.5 + 3.5 * cloud[t]
        s = mean + rho_w * (s - mean) + rng.normal(0.0, 1.3)
        speed[t] = max(s, 0.0)
    wind = _wind_power(speed, cfg.site.wind_kw)

    # load: two daily peaks, weekend lift, heating response to cold
    h24 = hour % 24
    shape = (
        0.55
        + 0.30 * np.exp(-0.5 * ((h24 - 8.0) / 1.8) ** 2)
        + 0.45 * np.exp(-0.5 * ((h24 - 19.0) / 2.4) ** 2)
    )
    weekend = np.where((hour // 24) % 7 >= 5, 1.08, 1.0)
    heating = 1.0 + 0.030 * np.clip(14.0 - temp, 0.0, None)
    per_household = 0.95  # kW at shape == 1
    load = cfg.site.households * per_household * shape * weekend * heating
    load *= 1.0 + rng.normal(0.0, 0.05, n)

    return Dataset(
        dt_hours=dt,
        hour_of_year=hour,
        pv_kw=np.maximum(pv, 0.0),
        wind_kw=wind,
        load_kw=np.maximum(load, 0.0),
        clearsky_kw=clearsky,
        cloud=cloud,
        temp_c=temp,
        seed=cfg.sim.seed,
    )


# --------------------------------------------------------------------------- #
# real measurements
# --------------------------------------------------------------------------- #


def load_csv(path: str, cfg: Config, columns: dict[str, str] | None = None) -> Dataset:
    """Load a measured microgrid dataset (Rye, Mafate, ...).

    ``columns`` maps our names to the file's names; missing optional series are
    reconstructed (wind -> zeros, temp -> mild constant, cloud -> inferred from
    the clear-sky index).  Resampling is the caller's job: the file must already
    be on a uniform ``cfg.sim.dt_hours`` grid.
    """
    import csv

    columns = {"pv_kw": "pv", "wind_kw": "wind", "load_kw": "load", "temp_c": "temp", **(columns or {})}
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path} is empty")

    def column(name: str, default: float | None = None) -> np.ndarray:
        key = columns.get(name, name)
        if key not in rows[0]:
            if default is None:
                raise KeyError(f"{path} has no column {key!r} (needed for {name})")
            return np.full(len(rows), default)
        return np.array([float(r[key] or 0.0) for r in rows])

    n = len(rows)
    hour = np.arange(n) * cfg.sim.dt_hours
    pv = column("pv_kw")
    # measured files carry UTC timestamps, so apply the site's longitude
    clearsky = clearsky_profile(
        hour, cfg.site.latitude, max(pv.max(), 1e-6), cfg.site.longitude,
        cfg.site.pv_tilt_deg, cfg.site.pv_azimuth_deg,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        k_clear = np.where(clearsky > 1e-3, pv / clearsky, np.nan)
    cloud = np.clip((1.0 - np.nan_to_num(k_clear, nan=0.6)) / 0.8, 0.0, 1.0)

    return Dataset(
        dt_hours=cfg.sim.dt_hours,
        hour_of_year=hour,
        pv_kw=pv,
        wind_kw=column("wind_kw", 0.0),
        load_kw=column("load_kw"),
        clearsky_kw=clearsky,
        cloud=cloud,
        temp_c=column("temp_c", 8.0),
        seed=cfg.sim.seed,
        longitude=cfg.site.longitude,
    )
