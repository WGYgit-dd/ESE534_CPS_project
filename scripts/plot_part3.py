#!/usr/bin/env python3
"""Figures for Part 3, drawn from results/part3/p*.csv.

    python scripts/plot_part3.py            # results/part3/fig*.png
    python scripts/plot_part3.py --trace    # also re-simulates the closed-loop trace (about 1 min)
    python scripts/plot_part3.py --deck     # deck palette, no titles -> results/part3/deck/
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plot_faults as pf  # noqa: E402  (rcParams, helpers)
from plot_faults import load, num, plt  # noqa: E402

import numpy as np  # noqa: E402

ATTACKS = ["bias_4pct", "ramp_delta", "stealth_ramp", "optimal"]
LABELS = {"none": "none", "bias_4pct": "bias 4%", "ramp_delta": "ramp δ/h",
          "stealth_ramp": "stealthy ramp", "optimal": "worst case"}
MARGINS = {"none": "h ≥ 0 (original)", "tight": "h ≥ K(δN+τ)+3σ", "naive": "h ≥ δN+τ"}


def mean_by(rows, keys, col):
    g = defaultdict(list)
    for r in rows:
        v = num(r[col])
        if v is not None:
            g[tuple(r[k] for k in keys)].append(v)
    return {k: float(np.mean(v)) for k, v in g.items()}


def fig_bound(out: Path, dest: Path) -> None:
    rows = load(out, "p1")
    ns = sorted({int(r["N"]) for r in rows})
    err = mean_by(rows, ("N", "attack"), "max_overestimate_kwh")
    caught = mean_by(rows, ("N", "attack"), "detected_in_fault")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    grid = np.linspace(0, max(ns), 100)
    from microgrid_cps.config import Config
    from microgrid_cps.control.safety import undetectable_error_kwh as bound

    cfg = Config()
    ax.plot(grid, [bound(cfg, n, "naive") for n in grid], "--", color=pf.MUTED, lw=1.3, label="δN + τ (team plan)")
    ax.plot(grid, [bound(cfg, n, "tight") for n in grid], "-", color=pf.INK2, lw=1.6, label="K(δN + τ) + 3σ (used)")
    for name, c in zip(ATTACKS, (pf.C4, pf.C2, pf.C3, pf.C1)):
        ys = [err.get((str(n), name)) for n in ns]
        ax.plot(ns, ys, "-", color=c, lw=1.2, alpha=0.7)
        for n, y in zip(ns, ys):
            hit = caught.get((str(n), name), 0) >= 0.5
            ax.plot(n, y, "o", ms=6, color=c, mfc="white" if hit else c, mew=1.5)
        ax.plot([], [], "o-", color=c, label=LABELS[name])
    ax.plot([], [], "o", color=pf.MUTED, mfc="white", mew=1.5, label="hollow = detected")
    ax.set_xlabel("Attack length N (h)")
    ax.set_ylabel("Max over-estimate Ê − E (kWh)")
    ax.legend(fontsize=7.5, loc="upper left")
    pf._title(ax, "No stealthy attack beats the bound")
    fig.tight_layout()
    fig.savefig(dest / "fig1_bound.png")
    plt.close(fig)


def fig_closed(out: Path, dest: Path) -> None:
    rows = load(out, "p2")
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.6), sharex=True, sharey="row")
    w = 0.26
    x = np.arange(len(ATTACKS))
    for j, bg in enumerate(("calm", "cloudy")):
        sub = [r for r in rows if r["background"] == bg]
        for i_row, (col, lab) in enumerate((("hidden_violation_steps", "Hidden violations (steps)"),
                                             ("unserved_kwh", "Unserved energy (kWh)"))):
            ax = axes[i_row, j]
            v = mean_by(sub, ("margin", "attack"), col)
            for i, (m, c) in enumerate(zip(MARGINS, (pf.HIDDEN, pf.C1, pf.MUTED))):
                ax.bar(x + (i - 1) * w, [v.get((m, a), np.nan) for a in ATTACKS], w, color=c, label=MARGINS[m])
            if j == 0:
                ax.set_ylabel(lab)
        pf._title(axes[0, j], bg, fontsize=9)
        axes[1, j].set_xticks(x, [LABELS[a] for a in ATTACKS], fontsize=7.5)
    axes[0, 1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(dest / "fig2_closed_loop.png")
    plt.close(fig)


def fig_cost(out: Path, dest: Path) -> None:
    rows = load(out, "p3")
    p2 = [r for r in load(out, "p2") if r["margin"] == "none" and r["attack"] in ("none", "optimal")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for bg, c in (("calm", pf.C1), ("cloudy", pf.C2)):
        sub = [r for r in rows if r["background"] == bg]
        ns = sorted({int(r["N_max"]) for r in sub})
        base = [r for r in p2 if r["background"] == bg]
        fuel = mean_by(sub, ("N_max", "attack"), "fuel_l")
        hid = mean_by(sub, ("N_max", "attack"), "hidden_violation_steps")
        f0 = mean_by(base, ("attack",), "fuel_l")
        h0 = mean_by(base, ("attack",), "hidden_violation_steps")
        xs = [0] + ns
        a.plot(xs, [f0.get(("none",))] + [fuel[(str(n), "none")] for n in ns], "-o", color=c, ms=4, label=bg)
        b.plot(xs, [h0.get(("optimal",))] + [hid[(str(n), "optimal")] for n in ns], "-o", color=c, ms=4, label=bg)
    for ax in (a, b):
        ax.axvline(24, color=pf.MUTED, lw=0.8, ls=":")
        ax.set_xlabel("N_max (h); 0 = no margin")
    b.text(25, b.get_ylim()[1] * 0.85, "attack length", fontsize=7.5, color=pf.INK2)
    a.set_ylabel("Fuel, no attack (L / 72 h)")
    b.set_ylabel("Hidden violations, 24 h attack")
    a.legend(fontsize=8)
    pf._title(a, "Price of the margin", fontsize=9)
    pf._title(b, "What it buys", fontsize=9)
    fig.tight_layout()
    fig.savefig(dest / "fig3_cost.png")
    plt.close(fig)


def fig_trace(dest: Path) -> None:
    import eval_part3 as p3

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.4), sharex=True, gridspec_kw={"hspace": 0.12})
    for ax, margin in zip(axes, ("none", "tight")):
        sim = p3.make_sim(0, stack="mpc+copula+safety", margin=margin)
        rows = p3.run(sim, p3.BACKGROUNDS["cloudy"] + p3.attacks(24)["optimal"], p3.WARM + 48)
        t = [r["t"] for r in rows]
        true_h = np.array([r["true"] - r["required"] for r in rows])
        belief = np.array([r["est"] - r["required"] - r["delta"] for r in rows])
        ax.axvspan(p3.WARM, p3.WARM + 24, color=pf.GRID, alpha=0.7, lw=0)
        ax.plot(t, belief, color=pf.C1, lw=1.6, label="what the filter enforces")
        ax.plot(t, true_h, color=pf.INK2, lw=1.6, label="true margin E − E_backup")
        hidden = (belief >= 0) & (true_h < 0)
        ax.fill_between(t, true_h, 0, where=true_h < 0, color=pf.HIDDEN, alpha=0.35, lw=0,
                        label="true margin < 0")
        ax.plot(np.array(t)[hidden], true_h[hidden], "x", color=pf.HIDDEN, ms=5, label="hidden (filter sees ≥ 0)")
        ax.axhline(0, color=pf.INK, lw=0.8)
        ax.set_ylabel("kWh")
        ax.text(0.01, 0.92, MARGINS[margin], transform=ax.transAxes, fontsize=8.5, color=pf.INK, weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    axes[1].set_xlabel("Hours (shaded: worst-case stealthy attack, cloudy spell from h 12)")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(dest / "fig4_trace.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/part3"))
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--deck", action="store_true")
    args = ap.parse_args()
    dest = args.out
    if args.deck:
        pf.C1, pf.C2, pf.C3, pf.C4, pf.HIDDEN = "#1F4E79", "#C2610A", "#1D7A44", "#7A4FA3", "#B02418"
        pf.SHOW_TITLES = False
        plt.rcParams["font.size"] = 11
        dest = args.out / "deck"
    dest.mkdir(parents=True, exist_ok=True)
    fig_bound(args.out, dest)
    if (args.out / "p2.csv").exists():
        fig_closed(args.out, dest)
    if (args.out / "p3.csv").exists() and (args.out / "p2.csv").exists():
        fig_cost(args.out, dest)
    if args.trace:
        fig_trace(dest)
    print("figures ->", dest)


if __name__ == "__main__":
    main()
