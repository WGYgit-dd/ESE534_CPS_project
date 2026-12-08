#!/usr/bin/env python3
"""Does the clear-sky geometry line up with the real Rye measurements?

Shifts the clear-sky model's time axis by -6..+6 hours relative to the real
Solar series and reports the Pearson correlation at each shift.  If the
best shift is not 0, ``hour_of_year`` in ``rye_data.load_rye`` is wrong and
needs fixing before any evaluation result on this dataset means anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.data import clearsky_profile
from rye_data import load_rye

cfg = Config()
ds = load_rye(cfg)
solar = ds.pv_kw
cap = float(solar.max())

print(f"latitude used: {cfg.site.latitude}, PV capacity (envelope height): {cap:.1f} kW")
print(f"first timestamp: hour_of_year={ds.hour_of_year[0]:.1f} (should be 13.0 for 2020-01-01 13:00 UTC)")

shifts = range(-6, 7)
corrs = []
for s in shifts:
    clear_shifted = clearsky_profile(ds.hour_of_year + s, cfg.site.latitude, cap, cfg.site.longitude, cfg.site.pv_tilt_deg, cfg.site.pv_azimuth_deg)
    r = float(np.corrcoef(solar, clear_shifted)[0, 1])
    corrs.append(r)
    print(f"shift {s:+d}h : corr = {r:.4f}")

best = shifts[int(np.argmax(corrs))]
print(f"\nbest shift: {best:+d}h (corr {max(corrs):.4f}) vs shift 0 (corr {corrs[len(shifts)//2]:.4f})")

# overlay plot: one clear week, actual vs P_clear (shift 0) and vs best shift
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
window = slice(4000, 4000 + 24 * 10)  # 10 days, arbitrary mid-dataset slice
hrs = np.arange(window.stop - window.start)

axes[0].plot(hrs, solar[window], color="black", lw=1.2, label="actual Solar")
axes[0].plot(
    hrs, clearsky_profile(ds.hour_of_year[window], cfg.site.latitude, cap, cfg.site.longitude, cfg.site.pv_tilt_deg, cfg.site.pv_azimuth_deg),
    color="tab:orange", lw=1.2, ls="--", label="P_clear, shift 0",
)
axes[0].set_ylabel("kW")
axes[0].set_title("shift 0")
axes[0].legend(fontsize=8)

axes[1].plot(hrs, solar[window], color="black", lw=1.2, label="actual Solar")
axes[1].plot(
    hrs, clearsky_profile(ds.hour_of_year[window] + best, cfg.site.latitude, cap, cfg.site.longitude, cfg.site.pv_tilt_deg, cfg.site.pv_azimuth_deg),
    color="tab:green", lw=1.2, ls="--", label=f"P_clear, shift {best:+d}h",
)
axes[1].set_ylabel("kW")
axes[1].set_xlabel("hour in window")
axes[1].set_title(f"best shift ({best:+d}h)")
axes[1].legend(fontsize=8)

fig.suptitle("Clear-sky alignment check: actual Solar vs P_clear")
fig.tight_layout()
out = Path("reports/diffusion_rye")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "clearsky_alignment.png", dpi=150)
print(f"\nfigure written to {out / 'clearsky_alignment.png'}")
