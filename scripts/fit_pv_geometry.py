#!/usr/bin/env python3
"""Invert the Rye PV array's tilt and azimuth from its measured output envelope.

The dataset does not publish the array geometry.  On clear hours, measured
power should touch the clear-sky curve and never sit far above it, so the
geometry is the one whose clear-sky index k = P / P_clear has its 99th
percentile closest to 1.0.

    python scripts/fit_pv_geometry.py

Grid: tilt 0..90 deg step 5, azimuth (compass, 180 = south) 120..240 deg step
10 - 247 combinations, a few seconds.  ``P_clear`` comes from
``microgrid_cps.data.clearsky_profile`` itself (Duffie & Beckman incidence
angle), so the fit and the model can never disagree.  The fitted values are
then copied by hand into ``SiteSpec.pv_tilt_deg / pv_azimuth_deg``.

Acceptance check printed at the end: per month, the share of daylight hours
(P_clear > 0) where measured PV exceeds 1.2 x P_clear.  With the horizontal
model this was 15-30% in winter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.data import clearsky_profile
from rye_data import load_rye

TILTS = range(0, 91, 5)
AZIMUTHS = range(120, 241, 10)
DAY_FRAC = 0.02  # same daylight threshold the forecaster uses for k
CLIP = 1.2  # the forecaster's k ceiling


def monthly_exceedance(pv, clearsky, month) -> np.ndarray:
    out = []
    for m in range(1, 13):
        sel = (month == m) & (clearsky > 0)
        out.append(np.mean(pv[sel] > CLIP * clearsky[sel]) if sel.any() else np.nan)
    return np.array(out)


def main() -> None:
    cfg = Config()
    ds = load_rye(cfg)
    pv, hoy = ds.pv_kw, ds.hour_of_year
    cap = float(pv.max())
    month = (hoy // 24 // 30.5).astype(int) + 1
    site = cfg.site

    fits = []
    for tilt in TILTS:
        for az in AZIMUTHS:
            cs = clearsky_profile(hoy, site.latitude, cap, site.longitude, float(tilt), float(az))
            day = cs > DAY_FRAC * cap
            q99 = float(np.quantile(pv[day] / cs[day], 0.99))
            fits.append((abs(q99 - 1.0), tilt, az, q99))
    fits.sort()
    _, tilt, az, q99 = fits[0]

    print(f"{len(fits)} geometries searched; best |q99(k) - 1|:")
    for err, t, a, q in fits[:8]:
        print(f"   tilt {t:>2} deg  azimuth {a:>3} deg   q99(k) = {q:.3f}")
    print(f"\nfitted: tilt {tilt} deg, azimuth {az} deg (compass; 180 = south)   q99(k) = {q99:.3f}")
    if (tilt, az) != (site.pv_tilt_deg, site.pv_azimuth_deg):
        print(f"NOTE: SiteSpec currently has tilt {site.pv_tilt_deg}, azimuth {site.pv_azimuth_deg} - update it")

    horiz = clearsky_profile(hoy, site.latitude, cap, site.longitude)
    tilted = clearsky_profile(hoy, site.latitude, cap, site.longitude, float(tilt), float(az))
    print(f"\nshare of daylight hours with PV > {CLIP} x P_clear, by month:")
    print("month   horizontal   fitted   fitted, P_clear >= 5% cap")
    ex_h, ex_t = monthly_exceedance(pv, horiz, month), monthly_exceedance(pv, tilted, month)
    for m in range(12):
        sel = (month == m + 1) & (tilted >= 0.05 * cap)
        strong = np.mean(pv[sel] > CLIP * tilted[sel]) if sel.any() else np.nan
        print(f"{m + 1:>5} {ex_h[m]:>12.3f} {ex_t[m]:>8.3f} {strong:>16.3f}")
    behind = (horiz > 0) & (tilted == 0)
    print(f"\nhours with the sun up but behind the array plane (P_clear = 0): {behind.sum()}, "
          f"mean measured PV there {pv[behind].mean():.2f} kW (diffuse light, not modelled)")


if __name__ == "__main__":
    main()
