"""Load the real Rye (Norway) measurements + archived weather forecasts.

Two downloaded files, both expected at the project root:

* ``rye_generation_and_load.csv`` - hourly measured Consumption/Solar/Wind
  (kW), 2020-01-01 13:00 to 2020-12-11 12:00, no gaps in the timestamp grid
  (Wind has a handful of missing cells, forward/back-filled below).
* ``met_data.h5`` - MET Norway MEPS archive for the same site
  (lat 63.41, lon 10.11), one 61-step hourly forecast issued every 6 hours
  for all of 2020.  ``cloud_area_fraction`` is already a 0..1 fraction, which
  is exactly the ``Dataset.cloud`` convention used everywhere else in the
  project, so no unit conversion is needed for the one field the diffusion
  model actually conditions on.

This module turns those two files into a :class:`RyeDataset`, a subclass of
:class:`microgrid_cps.data.Dataset` whose ``weather_forecast`` reads the real
archived NWP instead of synthesising lead-dependent noise.  Everything else
(the diffusion model, ``build_training_set``, ``DiffusionForecaster``) is
unchanged - they only ever go through the ``Dataset`` interface.

Extra dependencies beyond ``requirements.txt``: ``h5py`` (to read the MET
archive).  Install with ``pip install h5py`` in whichever environment runs
these scripts.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.data import Dataset, _pad_to, clearsky_profile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "rye_generation_and_load.csv"
DEFAULT_H5 = ROOT / "met_data.h5"


# --------------------------------------------------------------------------- #
# the archived forecast
# --------------------------------------------------------------------------- #


class RyeForecastArchive:
    """In-memory index of the MET Norway archive: issue time -> 61h forecast.

    Loaded once (a few hundred thousand floats, negligible), then every
    ``forecast()`` call is pure numpy - no further HDF5 access - because
    training queries it once per training sample (thousands of calls).
    """

    def __init__(self, path: Path = DEFAULT_H5):
        import h5py

        with h5py.File(path, "r") as f:
            site = next(iter(f.keys()))
            group = f[site]["cloud_area_fraction"]["forecast"]
            temp_group = f[site]["air_temperature_2m"]["forecast"]
            issue_names = sorted(group.keys())

            # Each issue has its own lead-step count (56-61 in this archive),
            # so these stay ragged python lists rather than one 2-D array.
            issue_epoch_h = np.empty(len(issue_names))
            valid_times, clouds, temps = [], [], []

            for i, name in enumerate(issue_names):
                axis1_ns = group[name]["axis1"][:]  # ns since epoch, hourly
                lead = axis1_ns / 1e9 / 3600.0  # -> hours since epoch
                valid_times.append(lead)
                issue_epoch_h[i] = lead[0]
                clouds.append(group[name]["block0_values"][:].mean(axis=1))  # ensemble mean, 0..1
                temps.append(temp_group[name]["block0_values"][:].mean(axis=1) - 273.15)  # K -> C

        self.issue_epoch_h = issue_epoch_h  # (N,) sorted, one per issued forecast
        self.valid_times_h = valid_times  # N arrays, ragged, hours-since-epoch
        self.cloud = clouds  # N arrays, ragged, fraction 0..1
        self.temp_c = temps  # N arrays, ragged, Celsius

    def forecast(self, query_epoch_h: float, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """The forecast that would have been available at ``query_epoch_h``.

        Picks the most recent issue at or before the query time (never peeks
        at a forecast issued later than the decision time), then reads off
        ``horizon`` hourly steps starting at the query time itself.
        """
        i = int(np.searchsorted(self.issue_epoch_h, query_epoch_h, side="right") - 1)
        if i < 0:
            raise ValueError(f"no forecast issued at or before epoch hour {query_epoch_h}")
        lead = self.valid_times_h[i]
        start = int(np.searchsorted(lead, query_epoch_h))
        cloud = self.cloud[i][start : start + horizon]
        temp = self.temp_c[i][start : start + horizon]
        # If this issue's lead window runs out, _pad_to repeats its last value.
        # Never splice in issue i+1: it was published after the query time.
        if len(cloud) == 0:
            raise ValueError(f"issue {i} has no lead step at or after epoch hour {query_epoch_h}")
        out = _pad_to({"cloud": np.clip(cloud, 0.0, 1.0), "temp_c": temp}, horizon)
        return out["cloud"], out["temp_c"]


# --------------------------------------------------------------------------- #
# the measured dataset
# --------------------------------------------------------------------------- #


@dataclass
class RyeDataset(Dataset):
    """``Dataset`` whose forecast comes from a real archive, not synthesised noise."""

    archive: RyeForecastArchive = None
    start_epoch_h: float = 0.0

    def weather_forecast(self, t0: int, horizon: int) -> dict[str, np.ndarray]:
        query_epoch_h = self.start_epoch_h + t0 * self.dt_hours
        cloud, temp = self.archive.forecast(query_epoch_h, horizon)
        out = {"cloud": cloud, "temp_c": temp, "clearsky_kw": self.clearsky_kw[t0 : t0 + horizon]}
        return _pad_to(out, horizon)


def _ffill_bfill(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    nan = np.isnan(x)
    if not nan.any():
        return x
    idx = np.where(~nan, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    x = x[idx]  # forward-fill
    if np.isnan(x[0]):
        first_valid = np.argmax(~np.isnan(x))
        x[:first_valid] = x[first_valid]
    return x


def load_rye(cfg: Config | None = None, csv_path: Path = DEFAULT_CSV, h5_path: Path = DEFAULT_H5) -> RyeDataset:
    """Build a :class:`RyeDataset` from the two downloaded files."""
    cfg = cfg or Config()
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))

    def column(name: str) -> np.ndarray:
        return np.array([float(r[name]) if r[name].strip() else np.nan for r in rows])

    solar = np.maximum(_ffill_bfill(column("Solar")), 0.0)
    wind = np.maximum(_ffill_bfill(column("Wind")), 0.0)
    load = np.maximum(_ffill_bfill(column("Consumption")), 0.0)

    n = len(rows)
    import datetime

    # The CSV timestamps are naive UTC.  A naive datetime's .timestamp() is read
    # in the *machine's* local zone (e.g. EST/EDT: +5h/+4h), which would shift
    # every archive query into the future - pin it to UTC explicitly.
    timestamp = rows[0]["index"]
    try:
        start_dt = datetime.datetime.fromisoformat(timestamp)
    except ValueError:
        # This export serializes whole seconds as ``...:00.0``; Python 3.9's
        # fromisoformat rejects that fractional-second spelling.
        start_dt = datetime.datetime.strptime(timestamp.split(".", 1)[0], "%Y-%m-%dT%H:%M:%S")
    start_dt = start_dt.replace(tzinfo=datetime.timezone.utc)
    start_epoch_h = start_dt.timestamp() / 3600.0

    hour_of_year = (
        np.arange(n) * cfg.sim.dt_hours
        + (start_dt - datetime.datetime(start_dt.year, 1, 1, tzinfo=datetime.timezone.utc)).total_seconds() / 3600.0
    )

    pv_capacity = float(solar.max())
    # Timestamps are UTC; the site's longitude (10.11E, solar noon ~0.67h before
    # UTC noon) is applied inside clearsky_profile.  This replaces the earlier
    # empirical +1h SOLAR_NOON_SHIFT_H nudge - do not add both.
    # Array tilt/azimuth are not published; cfg.site holds the values inverted
    # from this same record by scripts/fit_pv_geometry.py.
    clearsky = clearsky_profile(
        hour_of_year, cfg.site.latitude, pv_capacity, cfg.site.longitude,
        cfg.site.pv_tilt_deg, cfg.site.pv_azimuth_deg,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        k_clear = np.where(clearsky > 1e-3, solar / clearsky, np.nan)
    cloud = np.clip((1.0 - np.nan_to_num(k_clear, nan=0.6)) / 0.8, 0.0, 1.0)

    archive = RyeForecastArchive(h5_path)

    return RyeDataset(
        dt_hours=cfg.sim.dt_hours,
        hour_of_year=hour_of_year,
        pv_kw=solar,
        wind_kw=wind,
        load_kw=load,
        clearsky_kw=clearsky,
        cloud=cloud,
        temp_c=np.full(n, 8.0),  # not used by the diffusion model path; kept for interface parity
        seed=cfg.sim.seed,
        archive=archive,
        start_epoch_h=start_epoch_h,
        longitude=cfg.site.longitude,
    )


if __name__ == "__main__":
    ds = load_rye()
    print(f"loaded {len(ds)} hourly steps, PV capacity {ds.pv_kw.max():.1f} kW, "
          f"wind max {ds.wind_kw.max():.1f} kW, load mean {ds.load_kw.mean():.1f} kW")
    cloud, temp = ds.archive.forecast(ds.start_epoch_h + 100, 24)
    print("sample 24h-ahead forecast cloud fraction:", np.round(cloud, 2))
