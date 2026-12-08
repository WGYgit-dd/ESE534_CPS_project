#!/usr/bin/env python3
"""Self-contained diagnostic suite for the trained Rye diffusion forecaster.

Loads the model already trained by ``train_diffusion_rye.py``
(``data/diffusion_rye.npz``) and checks *how it is wrong*, rather than
comparing it to any baseline:

  1. Rank histogram (PIT)      - is the ensemble the right shape at all?
  2. Reliability curve         - is 80% coverage a fluke or does it hold
                                  at every nominal level?
  3. Spread-skill scatter      - does the ensemble's own spread predict
                                  when the forecast will actually be wrong?
  4. Convergence curves        - CRPS vs ensemble size and vs denoising
                                  step count, to check whether N_SCENARIOS=100
                                  and n_steps=100 are doing anything or are
                                  just expensive habits.
  5. Condition ablation        - use_condition=True vs False (the whole
                                  68-d condition vector zeroed). The gap is
                                  what the weather forecast is worth; no gap
                                  means the model ignores it.

PV metrics are computed on daylight steps only (clearsky_kw > 0); load and
wind use every step, day or night, since there is no such floor for them.

No baseline model (climatology, persistence, ...) is introduced here - this
script only interrogates the diffusion model against itself and against the
real measurements.

Output:
  docs/figs/rank_histogram.png
  docs/figs/reliability_curve.png
  docs/figs/spread_skill.png
  docs/figs/convergence.png
  docs/figs/ablation.png
  docs/figs/diagnostics_summary.txt   (also printed to stdout)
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
from microgrid_cps.forecast.diffusion import DiffusionForecaster, DiffusionModel
from rye_data import load_rye
from train_diffusion_rye import (
    HOLDOUT_HOURS,
    HORIZON,
    LAGS,
    N_SCENARIOS,
    STRIDE,
    crps_ensemble,
    make_context,
    slice_dataset,
)

MODEL_PATH = Path("data/diffusion_rye.npz")
FIGDIR = Path("docs/figs")
CHANNELS = ("pv", "load", "wind")
RELIABILITY_LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2)  # 0.1 .. 0.9
ENSEMBLE_SIZES = (1, 2, 5, 10, 20, 40, 60)
DENOISE_STEPS = (5, 10, 25, 50, 100)
CONVERGENCE_STRIDE_FACTOR = 8  # subsample eval windows for the two sweeps


def actuals_for(holdout_ds, t: int) -> dict[str, np.ndarray]:
    return {
        "pv": holdout_ds.pv_kw[t : t + HORIZON],
        "load": holdout_ds.load_kw[t : t + HORIZON],
        "wind": holdout_ds.wind_kw[t : t + HORIZON],
    }


def mask_for(holdout_ds, t: int, channel: str) -> np.ndarray:
    if channel == "pv":
        return holdout_ds.clearsky_kw[t : t + HORIZON] > 0.0
    return np.ones(HORIZON, dtype=bool)


def main() -> None:
    cfg = Config()
    full = load_rye(cfg)
    n = len(full)
    hold_from = n - HOLDOUT_HOURS
    holdout_ds = slice_dataset(full, hold_from - LAGS, n)

    model = DiffusionModel.load(MODEL_PATH)
    pv_capacity, wind_capacity = model.pv_capacity, model.wind_capacity
    diffusion_fc = DiffusionForecaster(model, seed=0)

    eval_ts = list(range(LAGS, len(holdout_ds) - HORIZON, STRIDE))
    print(f"loaded model from {MODEL_PATH}, evaluating {len(eval_ts)} windows on the real Rye holdout")

    pit_rng = np.random.default_rng(12345)  # only for tie-breaking in rank statistics

    crps_samples = {c: [] for c in CHANNELS}
    pit_fracs = {c: [] for c in CHANNELS}
    rel_hits = {c: np.zeros(len(RELIABILITY_LEVELS)) for c in CHANNELS}
    rel_counts = {c: np.zeros(len(RELIABILITY_LEVELS)) for c in CHANNELS}
    spread_pts = {c: [] for c in CHANNELS}  # (mean spread, mean |error|) per window
    fan_examples = []

    # ------------------------------------------------------------------ #
    # 1 pass: main ensemble (N_SCENARIOS, full condition, full denoise steps)
    # feeds the rank histogram, reliability curve, and spread-skill scatter
    # ------------------------------------------------------------------ #
    for t in eval_ts:
        ctx, _ = make_context(holdout_ds, t, pv_capacity, wind_capacity)
        actual = actuals_for(holdout_ds, t)
        sc = diffusion_fc.predict(ctx, N_SCENARIOS)
        ensembles = {"pv": sc.pv, "load": sc.load, "wind": sc.wind}

        if len(fan_examples) < 3 and t % (24 * 10) == 0:
            fan_examples.append((t, actual["pv"].copy(), sc.pv.copy()))

        for c in CHANNELS:
            mask = mask_for(holdout_ds, t, c)
            if not mask.any():
                continue
            ens = ensembles[c]  # (N_SCENARIOS, horizon)
            act = actual[c]

            crps_samples[c].append(crps_ensemble(ens, act)[mask])

            for k in np.flatnonzero(mask):
                col = ens[:, k]
                below = np.sum(col < act[k])
                tied = np.sum(col == act[k])
                pit_fracs[c].append((below + pit_rng.random() * tied) / N_SCENARIOS)

            for li, level in enumerate(RELIABILITY_LEVELS):
                lo = np.quantile(ens, (1 - level) / 2, axis=0)
                hi = np.quantile(ens, (1 + level) / 2, axis=0)
                hit = (act >= lo) & (act <= hi) & mask
                rel_hits[c][li] += hit.sum()
                rel_counts[c][li] += mask.sum()

            spread = float(ens.std(axis=0)[mask].mean())
            skill = float(np.abs(np.median(ens, axis=0)[mask] - act[mask]).mean())
            spread_pts[c].append((spread, skill))

    crps_pooled = {c: np.concatenate(v) if v else np.array([]) for c, v in crps_samples.items()}
    pit_arrays = {c: np.array(v) for c, v in pit_fracs.items()}
    reliability = {c: rel_hits[c] / np.maximum(rel_counts[c], 1) for c in CHANNELS}
    spread_arrays = {c: np.array(v) for c, v in spread_pts.items()}
    spread_corr = {
        c: float(np.corrcoef(spread_arrays[c][:, 0], spread_arrays[c][:, 1])[0, 1]) if len(spread_arrays[c]) > 2 else float("nan")
        for c in CHANNELS
    }

    # ------------------------------------------------------------------ #
    # 2nd & 3rd passes: convergence sweeps on a subsample of windows
    # ------------------------------------------------------------------ #
    sweep_ts = eval_ts[::CONVERGENCE_STRIDE_FACTOR] or eval_ts[:1]
    print(f"convergence sweeps use {len(sweep_ts)} of the {len(eval_ts)} windows (subsampled for cost)")

    ens_size_crps = {c: {m: [] for m in ENSEMBLE_SIZES} for c in CHANNELS}
    for t in sweep_ts:
        ctx, _ = make_context(holdout_ds, t, pv_capacity, wind_capacity)
        actual = actuals_for(holdout_ds, t)
        sc = diffusion_fc.predict(ctx, max(ENSEMBLE_SIZES))
        ensembles = {"pv": sc.pv, "load": sc.load, "wind": sc.wind}
        for c in CHANNELS:
            mask = mask_for(holdout_ds, t, c)
            if not mask.any():
                continue
            for m in ENSEMBLE_SIZES:
                sub = ensembles[c][:m]
                ens_size_crps[c][m].append(float(np.mean(crps_ensemble(sub, actual[c])[mask])))

    denoise_crps = {c: {T: [] for T in DENOISE_STEPS} for c in CHANNELS}
    for t in sweep_ts:
        ctx, _ = make_context(holdout_ds, t, pv_capacity, wind_capacity)
        actual = actuals_for(holdout_ds, t)
        for T in DENOISE_STEPS:
            sc = diffusion_fc.predict(ctx, 60, n_denoise_steps=T)
            ensembles = {"pv": sc.pv, "load": sc.load, "wind": sc.wind}
            for c in CHANNELS:
                mask = mask_for(holdout_ds, t, c)
                if not mask.any():
                    continue
                denoise_crps[c][T].append(float(np.mean(crps_ensemble(ensembles[c], actual[c])[mask])))

    ens_size_mean = {c: [np.mean(ens_size_crps[c][m]) for m in ENSEMBLE_SIZES] for c in CHANNELS}
    denoise_mean = {c: [np.mean(denoise_crps[c][T]) for T in DENOISE_STEPS] for c in CHANNELS}

    # ------------------------------------------------------------------ #
    # 4th pass: condition ablation (use_condition=True vs False), full eval set
    # ------------------------------------------------------------------ #
    no_cond_fc = DiffusionForecaster(model, seed=0)  # same seed -> same base noise draws
    crps_no_cond = {c: [] for c in CHANNELS}
    ablation_fan = None
    for t in eval_ts:
        ctx, _ = make_context(holdout_ds, t, pv_capacity, wind_capacity)
        actual = actuals_for(holdout_ds, t)
        sc = no_cond_fc.predict(ctx, N_SCENARIOS, use_condition=False)
        ensembles = {"pv": sc.pv, "load": sc.load, "wind": sc.wind}
        for c in CHANNELS:
            mask = mask_for(holdout_ds, t, c)
            if not mask.any():
                continue
            crps_no_cond[c].append(crps_ensemble(ensembles[c], actual[c])[mask])
        if ablation_fan is None and t == fan_examples[0][0]:
            ablation_fan = (t, actual["pv"].copy(), sc.pv.copy())

    crps_no_cond_pooled = {c: np.concatenate(v) if v else np.array([]) for c, v in crps_no_cond.items()}
    ablation_diff = {
        c: float(np.mean(crps_pooled[c]) - np.mean(crps_no_cond_pooled[c])) for c in CHANNELS
    }

    # ------------------------------------------------------------------ #
    # summary table
    # ------------------------------------------------------------------ #
    lvl80_idx = int(np.argmin(np.abs(RELIABILITY_LEVELS - 0.8)))
    lines = [
        f"Diffusion forecaster self-diagnostics, Rye real-data holdout, {len(eval_ts)} windows x {HORIZON}h",
        "PV restricted to clearsky_kw > 0 (daylight) steps; load/wind use every step.",
        "",
        f"{'channel':<8}{'CRPS':>10}{'cov@80%':>10}{'spread-skill r':>16}{'ablation dCRPS':>16}",
    ]
    for c in CHANNELS:
        crps_mean = float(np.mean(crps_pooled[c])) if len(crps_pooled[c]) else float("nan")
        cov80 = reliability[c][lvl80_idx]
        lines.append(
            f"{c:<8}{crps_mean:>10.3f}{cov80:>10.2f}{spread_corr[c]:>16.3f}{ablation_diff[c]:>16.3f}"
        )
    lines.append("")
    lines.append(
        "ablation dCRPS = CRPS(with condition) - CRPS(no condition); "
        "negative means the condition genuinely helps, near zero means the model "
        "ignores it and has collapsed to an unconditional climatology."
    )
    lines.append("")
    lines.append("rank histogram (20 bins), lowest / highest bin count vs uniform expectation:")
    for c in CHANNELS:
        counts, _ = np.histogram(pit_arrays[c], bins=20, range=(0, 1))
        lines.append(f"   {c:<8}first bin {counts[0]:>5d}   last bin {counts[-1]:>5d}   uniform {len(pit_arrays[c]) / 20:>7.1f}")
    summary = "\n".join(lines)
    print("\n" + summary)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    (FIGDIR / "diagnostics_summary.txt").write_text(summary + "\n")

    # ------------------------------------------------------------------ #
    # figures
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, c in zip(axes, CHANNELS):
        vals = pit_arrays[c]
        ax.hist(vals, bins=20, range=(0, 1), color="tab:blue", alpha=0.8)
        ax.axhline(len(vals) / 20, color="black", ls="--", lw=1, label="uniform")
        ax.set_title(c)
        ax.set_xlabel("PIT (rank fraction)")
    axes[0].set_ylabel("count")
    axes[0].legend(fontsize=8)
    fig.suptitle("Rank histogram (PIT): flat = calibrated, U = too narrow, dome = too wide")
    fig.tight_layout()
    fig.savefig(FIGDIR / "rank_histogram.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, c in zip(axes, CHANNELS):
        ax.plot(RELIABILITY_LEVELS, reliability[c], marker="o", ms=4, color="tab:blue", label="empirical")
        ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="ideal")
        ax.set_title(c)
        ax.set_xlabel("nominal coverage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("empirical coverage")
    axes[0].legend(fontsize=8)
    fig.suptitle("Reliability curve across nominal central-interval levels")
    fig.tight_layout()
    fig.savefig(FIGDIR / "reliability_curve.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, c in zip(axes, CHANNELS):
        pts = spread_arrays[c]
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.6, color="tab:blue")
        ax.set_title(f"{c}  (r = {spread_corr[c]:.2f})")
        ax.set_xlabel("ensemble std (spread)")
    axes[0].set_ylabel("|median - actual| (skill)")
    fig.suptitle("Spread-skill: does the ensemble's own uncertainty predict its error?")
    fig.tight_layout()
    fig.savefig(FIGDIR / "spread_skill.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for j, c in enumerate(CHANNELS):
        axes[0, j].plot(ENSEMBLE_SIZES, ens_size_mean[c], marker="o", color="tab:blue")
        axes[0, j].set_title(c)
        axes[0, j].set_xlabel("ensemble size")
        axes[1, j].plot(DENOISE_STEPS, denoise_mean[c], marker="o", color="tab:orange")
        axes[1, j].set_xlabel("denoising steps")
    axes[0, 0].set_ylabel("CRPS vs ensemble size")
    axes[1, 0].set_ylabel("CRPS vs denoise steps")
    fig.suptitle(f"Convergence ({len(sweep_ts)}-window subsample of the holdout)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "convergence.png", dpi=150)
    plt.close(fig)

    fig, (ax_bar, ax_fan) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(CHANNELS))
    width = 0.35
    with_cond = [float(np.mean(crps_pooled[c])) for c in CHANNELS]
    without_cond = [float(np.mean(crps_no_cond_pooled[c])) for c in CHANNELS]
    ax_bar.bar(x - width / 2, with_cond, width, label="with condition", color="tab:blue")
    ax_bar.bar(x + width / 2, without_cond, width, label="condition zeroed", color="tab:red")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(CHANNELS)
    ax_bar.set_ylabel("CRPS")
    ax_bar.set_title("Condition ablation: CRPS")
    ax_bar.legend(fontsize=8)

    lead_h = np.arange(1, HORIZON + 1)
    t0, actual0, ens_with = fan_examples[0]
    _, _, ens_without = ablation_fan
    p10, p50, p90 = np.quantile(ens_with, [0.1, 0.5, 0.9], axis=0)
    p10n, p50n, p90n = np.quantile(ens_without, [0.1, 0.5, 0.9], axis=0)
    ax_fan.fill_between(lead_h, p10, p90, color="tab:blue", alpha=0.25, label="with cond, p10-p90")
    ax_fan.plot(lead_h, p50, color="tab:blue", lw=1.5)
    ax_fan.fill_between(lead_h, p10n, p90n, color="tab:red", alpha=0.20, label="no cond, p10-p90")
    ax_fan.plot(lead_h, p50n, color="tab:red", lw=1.5)
    ax_fan.plot(lead_h, actual0, color="black", lw=1.8, label="actual")
    ax_fan.set_xlabel("lead time (h)")
    ax_fan.set_ylabel("PV power (kW)")
    ax_fan.set_title(f"PV fan chart, holdout hour {t0}")
    ax_fan.legend(fontsize=8)
    fig.suptitle("Condition ablation: does zeroing the weather/history input change anything?")
    fig.tight_layout()
    fig.savefig(FIGDIR / "ablation.png", dpi=150)
    plt.close(fig)

    print(f"\nfigures written to {FIGDIR}/")


if __name__ == "__main__":
    main()
