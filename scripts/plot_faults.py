#!/usr/bin/env python3
"""Mid-term figures for Part C, drawn from results/faults/e*.csv.

    python scripts/plot_faults.py                 # writes results/faults/fig*.png
    python scripts/plot_faults.py --trace         # also re-simulates the SOC trace figure

Theory lines use the steady-state Kalman gain for Q = R = 4 kWh^2
(K = 0.618), CUSUM drift k = 2 kWh and threshold h = 25 kWh.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

K, DRIFT, THRESH, CAP = 0.618, 2.0, 25.0, 400.0

# reference categorical palette (light mode), fixed order
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
HIDDEN = C2
SHOW_TITLES = True


def _title(ax, text, **kw):
    if SHOW_TITLES:
        ax.set_title(text, **kw)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "lines.linewidth": 2,
})


def load(out: Path, name: str) -> list[dict]:
    with (out / f"{name}.csv").open() as fh:
        return list(csv.DictReader(fh))


def num(x):
    return float(x) if x not in ("", None, "None") else None


def group(rows, key, val):
    g = defaultdict(list)
    for r in rows:
        g[num(r[key]) if key != "fault" else r[key]].append(num(r[val]))
    return g


def fig_bias(out: Path) -> None:
    rows = load(out, "e2")
    pd_ = group(rows, "bias_pct", "detected_in_fault")
    err = group(rows, "bias_pct", "end_err_kwh")
    xs = sorted(pd_)
    fig, (a, b) = plt.subplots(2, 1, figsize=(5.6, 4.6), sharex=True, gridspec_kw={"hspace": 0.15})
    for ax in (a, b):
        ax.axvspan(0.8, 5.2, color=GRID, alpha=0.6, lw=0)
        ax.set_xscale("log")
    a.plot(xs, [100 * np.mean(pd_[x]) for x in xs], "-o", color=C1, ms=5)
    a.set_ylabel("Detection rate (%)")
    a.set_ylim(-5, 105)
    _title(a, "SOC step bias: an invisible zone below ~5% of capacity")
    a.text(1.0, 50, "absorbed\nzone", color=INK2, fontsize=8, va="center")
    m = [np.mean(err[x]) for x in xs]
    b.plot(xs, m, "-o", color=C2, ms=5, label="simulated |Ê − E| at fault end")
    xb = np.array([1, 5])
    b.plot(xb, xb * CAP / 100, "--", color=MUTED, lw=1.2, label="theory: error = bias (absorbed)")
    b.set_ylabel("Estimate error (kWh)")
    b.set_xlabel("Bias (% of 400 kWh capacity)")
    b.set_xticks(xs, [f"{x:g}" for x in xs])
    b.legend(loc="upper right", fontsize=8)
    fig.savefig(out / "fig1_bias_detectability.png", bbox_inches="tight")
    plt.close(fig)


def fig_drift(out: Path) -> None:
    rows = load(out, "e3")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    r_min = DRIFT * K  # steady innovation r/K must exceed the CUSUM drift k
    r = np.linspace(r_min * 1.08, 5.5, 200)
    ax.plot(r, THRESH / (r / K - DRIFT), "--", color=MUTED, lw=1.2, label="theory: TTD = h / (r/K − k)")
    ax.axvline(r_min, color=MUTED, lw=0.8, ls=":")
    ax.text(r_min + 0.06, 44, f"r = kK ≈ {r_min:.2f}", color=INK2, fontsize=8)
    det_x, det_y, miss_x = [], [], []
    for row in rows:
        rate, ttd, inf = num(row["rate_kwh_per_h"]), num(row["ttd_h"]), num(row["detected_in_fault"])
        jitter = (int(row["seed"]) - 2) * 0.03
        if inf:
            det_x.append(rate + jitter)
            det_y.append(ttd)
        else:
            miss_x.append(rate + jitter)
    ax.scatter(det_x, det_y, s=28, color=C1, edgecolor="white", lw=1, zorder=3, label="detected during fault")
    ax.scatter(miss_x, [50] * len(miss_x), s=34, marker="x", color=C2, lw=1.6, zorder=3,
               label="not detected during 48 h fault")
    ax.set_ylim(0, 54)
    ax.set_xlim(0, 5.5)
    ax.set_xlabel("Drift rate r (kWh/h)")
    ax.set_ylabel("Time to detect (h)")
    _title(ax, "SOC drift: slow drifts are never caught")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out / "fig2_drift_ttd.png", bbox_inches="tight")
    plt.close(fig)


def fig_pv(out: Path) -> None:
    rows = [r for r in load(out, "e4") if r["fault"] == "pv_freeze"]
    g = group(rows, "start_hour", "detected_in_fault" if "detected_in_fault" in rows[0] else "detected")
    hrs = sorted(g)
    rate = [100 * np.mean(g[h]) for h in hrs]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.bar(hrs, rate, width=0.8, color=C1, edgecolor="white", lw=1)
    for h, v in zip(hrs, rate):
        if v == 0:
            ax.text(h, 2, "0", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day the PV sensor freezes (12 h fault)")
    ax.set_ylabel("Detection rate (%)")
    ax.set_ylim(0, 105)
    _title(ax, "PV sensor stuck: freezes starting at night (stuck at 0) are a blind spot")
    fig.savefig(out / "fig3_pv_freeze_by_hour.png", bbox_inches="tight")
    plt.close(fig)


def fig_outage(out: Path) -> None:
    rows = [r for r in load(out, "e5") if r["kind"] == "outage"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for eps, color, label in ((0.0, C1, "ε = 0 (model exact)"), (0.03, C2, "ε = +3%"), (-0.03, C3, "ε = −3%")):
        sub = [r for r in rows if abs(num(r["eps"]) - eps) < 1e-9]
        g = group(sub, "duration_h", "end_err_kwh")
        xs = sorted(g)
        ys = [np.mean(g[x]) for x in xs]
        ax.plot(xs, ys, "-o", color=color, ms=5, label=label)
        ax.annotate(f"{ys[-1]:.0f} kWh", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")
    ax.set_xlabel("Telemetry outage (h)")
    ax.set_ylabel("|Ê − E| at end of outage (kWh)")
    _title(ax, "Dead reckoning: flat only because the model is exact")
    ax.set_xticks([1, 8, 16, 24, 48])
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out / "fig4_outage_drift.png", bbox_inches="tight")
    plt.close(fig)


def fig_trace(out: Path, stack: str, fault: tuple, bg: list, steps: int, fname: str, title: str) -> None:
    """Re-run one closed loop, recording sensor/estimate/true SOC and the backup floor."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_faults as ef

    sim = ef.make_sim(0, stack=stack)
    t0 = sim.t
    for name, off, params in bg + [fault]:
        sim.inject(name, at=t0 + off, **params)
    T, true, est, meas, req, alarm = [], [], [], [], [], []
    for k in range(steps):
        true.append(sim.stacks[0].plant.state.soc_kwh)
        p = sim.step()["stacks"]["s"]
        T.append(k)
        est.append(p["estimate"]["soc_kwh"])
        meas.append(sim.stacks[0].sensors.last.soc_kwh)
        req.append(p["safety"]["required_kwh"])
        alarm.append(p["estimate"]["alarm"])
    true, est, req = map(np.array, (true, est, req))
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    s, d = fault[1], fault[2]["duration"]
    ax.axvspan(s, s + d, color=GRID, alpha=0.6, lw=0)
    ax.plot(T, est, color=C2, label="estimate Ê (controller's belief)")
    ax.plot(T, true, color=C1, label="true E")
    ax.plot(T, meas, ":", color=INK, lw=1.0, label="sensor reading y", zorder=4)
    ax.plot(T, req, "--", color=INK2, lw=1.2, label="E_backup (required)")
    hidden = (est - req >= 0) & (true - req < 0)
    if hidden.any():
        ax.fill_between(T, 0, 1, where=hidden, transform=ax.get_xaxis_transform(), color=HIDDEN, alpha=0.25, lw=0,
                        label="hidden violation (Ê ≥ E_backup > E)")
    ax.text(s + 1, 0.97, "fault active", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
    ax.set_xlabel("Hours since start")
    ax.set_ylabel("Stored energy (kWh)")
    _title(ax, title, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.5, ncol=3)
    print(f"  {fname}: hidden barrier violations = {int(hidden.sum())} h")
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/faults"))
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--deck", action="store_true", help="slide versions: deck palette, no titles, -> <out>/deck")
    ap.add_argument("--trace-stack", default="mpc+copula+safety")
    args = ap.parse_args()
    if args.deck:  # match CPS_Project_Proposal deck: navy / orange / green, Play-like sizes
        global C1, C2, C3, C4, HIDDEN, SHOW_TITLES
        C1, C2, C3, C4, HIDDEN, SHOW_TITLES = "#1F4E79", "#C2610A", "#1D7A44", "#7A4FA3", "#B02418", False
        plt.rcParams.update({"font.size": 11})
        src, args.out = args.out, args.out / "deck"
        args.out.mkdir(parents=True, exist_ok=True)
        for f in src.glob("e*.csv"):
            (args.out / f.name).write_bytes(f.read_bytes())
    fig_bias(args.out)
    fig_drift(args.out)
    fig_pv(args.out)
    fig_outage(args.out)
    if args.trace:
        cloudy = [("cloudy_spell", 12, {"duration": 72, "forecast_known": True})]
        fig_trace(args.out, args.trace_stack, ("soc_drift", 24, {"duration": 72, "rate_kwh": 1.0}), cloudy, 96,
                  "fig5_trace_drift.png", f"Undetected 1 kWh/h SOC drift ({args.trace_stack}, cloudy)")
    print("figures ->", args.out)


if __name__ == "__main__":
    main()
