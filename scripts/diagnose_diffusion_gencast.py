#!/usr/bin/env python3
"""GenCast-style evaluation of the Rye diffusion forecaster (Price et al. 2025).

One consistent pass over the holdout, one 60-member ensemble per window,
everything below is derived from that same ensemble so the numbers are
mutually consistent:

  1. Lead-time-grouped CRPS and skill score vs smart persistence (PV only -
     smart persistence is a solar-specific baseline; it has no equivalent
     coded for load/wind in this project). Grouped 1-6h / 7-12h / 13-24h,
     because the hour-of-day aggregation used earlier flattens lead time and
     can hide exactly the pattern expected here: smart persistence should be
     strong short-lead and weak long-lead, diffusion the opposite if it is
     actually using the NWP forecast.
  2. Time-pooled CRPS (GenCast's pooled CRPS): each of the 60 trajectories is
     summed over its first N lead steps -> 60 samples of "total generation
     over the next N hours", CRPS against the real total. N in {6,12,24}.
     A deterministic baseline collapses to a point under this sum, so it
     should fall further behind here than in the per-step comparison.
  3. Calibration with standard instruments: rank histogram (PIT), reliability
     curve (nominal 10%..90%), interval (Winkler) score at the 80% interval -
     the same p10-p90 level the project's own safety margins use. PV / load /
     wind plotted separately.
  4. Spread-skill ratio (ensemble std / ensemble-mean RMSE) by lead time,
     bias-corrected for the 60-member ensemble (Fortin et al. 2014). Ideal
     is 1; given the 0.20 daylight coverage found earlier, this is expected
     to sit well below 1.

The baseline is evaluated through the exact same CRPS function as the
diffusion model, by giving it a degenerate one-member ensemble - this makes
the two numbers computed via one formula instead of CRPS for one and MAE for
the other (they are mathematically identical for a point forecast, so this
changes the code path, not the values - noted explicitly in the summary).

Output:
  docs/figs/skill_vs_leadtime.png
  docs/figs/pooled_crps.png
  docs/figs/rank_histogram_gc.png
  docs/figs/reliability_curve_gc.png
  docs/figs/interval_score.png
  docs/figs/spread_skill_ratio.png
  docs/figs/gencast_summary.txt   (also printed to stdout)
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
    STRIDE,
    crps_ensemble,
    make_context,
    slice_dataset,
    smart_persistence_predict,
)

MODEL_PATH = Path("data/diffusion_rye.npz")
FIGDIR = Path("docs/figs")
CHANNELS = ("pv", "load", "wind")
N_ENSEMBLE = 60
LEAD_GROUPS = [("1-6h", slice(0, 6)), ("7-12h", slice(6, 12)), ("13-24h", slice(12, 24))]
POOL_NS = (6, 12, 24)
RELIABILITY_LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2)
INTERVAL_LEVEL = 0.8  # p10-p90, same interval the project's own safety margins use
INTERVAL_ALPHA = 1.0 - INTERVAL_LEVEL
ENSEMBLE_SPREAD_CORRECTION = np.sqrt((N_ENSEMBLE + 1) / N_ENSEMBLE)  # Fortin et al. 2014


def interval_score(lo: np.ndarray, hi: np.ndarray, actual: np.ndarray, alpha: float) -> np.ndarray:
    width = hi - lo
    under = np.maximum(lo - actual, 0.0)
    over = np.maximum(actual - hi, 0.0)
    return width + (2.0 / alpha) * under + (2.0 / alpha) * over


def crps_scalar(ensemble_1d: np.ndarray, actual_val: float) -> float:
    """CRPS of a pooled (summed-over-time) ensemble against one pooled actual."""
    return float(crps_ensemble(ensemble_1d.reshape(-1, 1), np.array([actual_val]))[0])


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
    print(f"loaded model from {MODEL_PATH}, {len(eval_ts)} windows, {N_ENSEMBLE}-member ensembles")

    pit_rng = np.random.default_rng(12345)

    # per-lead-step accumulators
    crps_by_lead = {c: [[] for _ in range(HORIZON)] for c in CHANNELS}
    base_crps_by_lead = [[] for _ in range(HORIZON)]  # PV vs smart persistence only
    pit_fracs = {c: [] for c in CHANNELS}
    rel_hits = {c: np.zeros(len(RELIABILITY_LEVELS)) for c in CHANNELS}
    rel_counts = {c: np.zeros(len(RELIABILITY_LEVELS)) for c in CHANNELS}
    interval_widths = {c: [] for c in CHANNELS}
    interval_penalties = {c: [] for c in CHANNELS}
    sq_err_by_lead = {c: [[] for _ in range(HORIZON)] for c in CHANNELS}
    var_by_lead = {c: [[] for _ in range(HORIZON)] for c in CHANNELS}

    # pooled-sum accumulators
    pooled_crps = {c: {N: [] for N in POOL_NS} for c in CHANNELS}
    pooled_base_crps = {N: [] for N in POOL_NS}  # PV vs smart persistence only

    lvl80_idx = int(np.argmin(np.abs(RELIABILITY_LEVELS - INTERVAL_LEVEL)))

    for t in eval_ts:
        ctx, _ = make_context(holdout_ds, t, pv_capacity, wind_capacity)
        actual = {
            "pv": holdout_ds.pv_kw[t : t + HORIZON],
            "load": holdout_ds.load_kw[t : t + HORIZON],
            "wind": holdout_ds.wind_kw[t : t + HORIZON],
        }
        daylight = holdout_ds.clearsky_kw[t : t + HORIZON] > 0.0
        sc = diffusion_fc.predict(ctx, N_ENSEMBLE)
        ens = {"pv": sc.pv, "load": sc.load, "wind": sc.wind}
        sp_pred = smart_persistence_predict(ctx)

        for c in CHANNELS:
            mask = daylight if c == "pv" else np.ones(HORIZON, dtype=bool)
            e, a = ens[c], actual[c]
            crps_steps = crps_ensemble(e, a)
            lo_all = np.quantile(e, (1 - RELIABILITY_LEVELS) / 2, axis=0)  # (9, H)
            hi_all = np.quantile(e, (1 + RELIABILITY_LEVELS) / 2, axis=0)
            ens_mean = e.mean(axis=0)
            ens_var = e.var(axis=0)

            for k in np.flatnonzero(mask):
                crps_by_lead[c][k].append(crps_steps[k])
                col = e[:, k]
                below = np.sum(col < a[k])
                tied = np.sum(col == a[k])
                pit_fracs[c].append((below + pit_rng.random() * tied) / N_ENSEMBLE)
                for li in range(len(RELIABILITY_LEVELS)):
                    rel_counts[c][li] += 1
                    if lo_all[li, k] <= a[k] <= hi_all[li, k]:
                        rel_hits[c][li] += 1
                iw = interval_score(lo_all[lvl80_idx, k], hi_all[lvl80_idx, k], a[k], INTERVAL_ALPHA)
                interval_widths[c].append(hi_all[lvl80_idx, k] - lo_all[lvl80_idx, k])
                interval_penalties[c].append(iw - (hi_all[lvl80_idx, k] - lo_all[lvl80_idx, k]))
                sq_err_by_lead[c][k].append((ens_mean[k] - a[k]) ** 2)
                var_by_lead[c][k].append(ens_var[k])

            if c == "pv":
                base_steps = crps_ensemble(sp_pred[None, :], a)
                for k in np.flatnonzero(mask):
                    base_crps_by_lead[k].append(base_steps[k])

            for N in POOL_NS:
                if c == "pv" and not daylight[:N].any():
                    continue
                tot_ens = e[:, :N].sum(axis=1)
                tot_actual = float(a[:N].sum())
                pooled_crps[c][N].append(crps_scalar(tot_ens, tot_actual))
                if c == "pv":
                    pooled_base_crps[N].append(abs(float(sp_pred[:N].sum()) - tot_actual))

    # ------------------------------------------------------------------ #
    # 1. lead-time-grouped CRPS / skill score (PV)
    # ------------------------------------------------------------------ #
    group_diff_crps, group_base_crps, group_skill = [], [], []
    for _, sl in LEAD_GROUPS:
        d = np.concatenate([crps_by_lead["pv"][k] for k in range(HORIZON)[sl] if crps_by_lead["pv"][k]])
        b = np.concatenate([base_crps_by_lead[k] for k in range(HORIZON)[sl] if base_crps_by_lead[k]])
        dm, bm = float(d.mean()), float(b.mean())
        group_diff_crps.append(dm)
        group_base_crps.append(bm)
        group_skill.append(1.0 - dm / bm)

    # ------------------------------------------------------------------ #
    # 2. pooled CRPS
    # ------------------------------------------------------------------ #
    pooled_mean = {c: {N: float(np.mean(pooled_crps[c][N])) if pooled_crps[c][N] else float("nan") for N in POOL_NS} for c in CHANNELS}
    pooled_base_mean = {N: float(np.mean(pooled_base_crps[N])) if pooled_base_crps[N] else float("nan") for N in POOL_NS}
    pooled_skill = {N: 1.0 - pooled_mean["pv"][N] / pooled_base_mean[N] for N in POOL_NS}

    # ------------------------------------------------------------------ #
    # 3. calibration
    # ------------------------------------------------------------------ #
    reliability = {c: rel_hits[c] / np.maximum(rel_counts[c], 1) for c in CHANNELS}
    cov80 = {c: reliability[c][lvl80_idx] for c in CHANNELS}
    mean_width = {c: float(np.mean(interval_widths[c])) for c in CHANNELS}
    mean_penalty = {c: float(np.mean(interval_penalties[c])) for c in CHANNELS}
    mean_interval_score = {c: mean_width[c] + mean_penalty[c] for c in CHANNELS}
    pit_mean = {c: float(np.mean(pit_fracs[c])) for c in CHANNELS}
    pit_top5 = {c: float(np.mean(np.array(pit_fracs[c]) >= 0.95)) for c in CHANNELS}
    pit_bot5 = {c: float(np.mean(np.array(pit_fracs[c]) <= 0.05)) for c in CHANNELS}

    # ------------------------------------------------------------------ #
    # 4. spread-skill ratio by lead time
    # ------------------------------------------------------------------ #
    rmse_by_lead = {c: np.array([np.sqrt(np.mean(sq_err_by_lead[c][k])) if sq_err_by_lead[c][k] else np.nan for k in range(HORIZON)]) for c in CHANNELS}
    spread_by_lead = {c: np.array([np.sqrt(np.mean(var_by_lead[c][k])) * ENSEMBLE_SPREAD_CORRECTION if var_by_lead[c][k] else np.nan for k in range(HORIZON)]) for c in CHANNELS}
    ratio_by_lead = {c: spread_by_lead[c] / rmse_by_lead[c] for c in CHANNELS}
    mean_ratio = {c: float(np.nanmean(ratio_by_lead[c])) for c in CHANNELS}

    # ------------------------------------------------------------------ #
    # summary
    # ------------------------------------------------------------------ #
    lines = [
        f"GenCast-style diagnostics, Rye real-data holdout, {len(eval_ts)} windows, {N_ENSEMBLE}-member ensembles",
        "PV restricted to clearsky_kw > 0 steps; load/wind use every step.",
        "Baseline (smart persistence, PV only) scored through the same CRPS function with a "
        "1-member degenerate ensemble - numerically identical to MAE, just the same code path.",
        "",
        "1) Lead-time-grouped CRPS vs smart persistence (PV):",
        f"{'group':<10}{'diffusion CRPS':>16}{'baseline CRPS':>16}{'skill score':>14}",
    ]
    for (name, _), dm, bm, ss in zip(LEAD_GROUPS, group_diff_crps, group_base_crps, group_skill):
        lines.append(f"{name:<10}{dm:>16.3f}{bm:>16.3f}{ss:>+14.3f}")
    lines += [
        "",
        "2) Time-pooled CRPS (sum of first N lead steps), PV vs smart persistence:",
        f"{'N (h)':<8}{'diffusion':>14}{'baseline':>14}{'skill score':>14}",
    ]
    for N in POOL_NS:
        lines.append(f"{N:<8}{pooled_mean['pv'][N]:>14.2f}{pooled_base_mean[N]:>14.2f}{pooled_skill[N]:>+14.3f}")
    lines += ["", "   pooled CRPS, load/wind (diffusion only, no comparable baseline coded):"]
    for c in ("load", "wind"):
        lines.append(f"   {c:<8}" + "  ".join(f"N={N}h: {pooled_mean[c][N]:.2f}" for N in POOL_NS))
    lines += [
        "",
        "3) Calibration, 80% nominal interval (p10-p90):",
        f"{'channel':<8}{'cov@80%':>10}{'interval score':>16}{'  (width':>10}{'+ penalty)':>12}{'PIT mean':>10}{'PIT top5%':>11}{'PIT bot5%':>11}",
    ]
    for c in CHANNELS:
        lines.append(
            f"{c:<8}{cov80[c]:>10.2f}{mean_interval_score[c]:>16.3f}{mean_width[c]:>10.3f}{mean_penalty[c]:>12.3f}"
            f"{pit_mean[c]:>10.2f}{pit_top5[c]:>11.2f}{pit_bot5[c]:>11.2f}"
        )
    lines += [
        "   (PIT mean 0.5 = unbiased; top5%/bot5% should each be ~0.05 if calibrated - a number much",
        "    bigger than 0.05 at one edge means the ensemble is missing the actual on that side a lot.)",
        "",
        "4) Spread-skill ratio (bias-corrected, ideal = 1), averaged over lead time:",
    ]
    for c in CHANNELS:
        lines.append(f"   {c:<8}mean ratio = {mean_ratio[c]:.3f}")

    summary = "\n".join(lines)
    print("\n" + summary)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    (FIGDIR / "gencast_summary.txt").write_text(summary + "\n")

    # ------------------------------------------------------------------ #
    # figures
    # ------------------------------------------------------------------ #
    group_names = [g[0] for g in LEAD_GROUPS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(group_names))
    ax1.bar(x - 0.18, group_diff_crps, 0.36, label="diffusion", color="tab:blue")
    ax1.bar(x + 0.18, group_base_crps, 0.36, label="smart persistence", color="tab:green")
    ax1.set_xticks(x)
    ax1.set_xticklabels(group_names)
    ax1.set_ylabel("CRPS (kW)")
    ax1.set_title("PV: CRPS by lead-time group")
    ax1.legend(fontsize=8)
    ax2.plot(group_names, group_skill, marker="o", color="tab:blue")
    ax2.axhline(0.0, color="black", lw=1)
    ax2.set_ylabel("skill score vs smart persistence")
    ax2.set_title("PV: skill score by lead-time group")
    fig.suptitle("GenCast-style lead-time-grouped evaluation (PV)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "skill_vs_leadtime.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
    width = 0.3
    xp = np.arange(len(POOL_NS))
    for ax, c in zip(axes, CHANNELS):
        vals = [pooled_mean[c][N] for N in POOL_NS]
        if c == "pv":
            base = [pooled_base_mean[N] for N in POOL_NS]
            ax.bar(xp - width / 2, vals, width, label="diffusion", color="tab:blue")
            ax.bar(xp + width / 2, base, width, label="smart persistence", color="tab:green")
            ax.legend(fontsize=8)
        else:
            ax.bar(xp, vals, width * 1.5, color="tab:blue", label="diffusion (no baseline)")
            ax.legend(fontsize=8)
        ax.set_xticks(xp)
        ax.set_xticklabels([f"N={N}h" for N in POOL_NS])
        ax.set_title(c)
    axes[0].set_ylabel("pooled CRPS (kWh-equivalent)")
    fig.suptitle("Time-pooled CRPS: total generation/consumption over the next N hours")
    fig.tight_layout()
    fig.savefig(FIGDIR / "pooled_crps.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, c in zip(axes, CHANNELS):
        vals = np.array(pit_fracs[c])
        ax.hist(vals, bins=20, range=(0, 1), color="tab:blue", alpha=0.8)
        ax.axhline(len(vals) / 20, color="black", ls="--", lw=1, label="uniform")
        ax.set_title(c)
        ax.set_xlabel("PIT (rank fraction)")
    axes[0].set_ylabel("count")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Rank histogram (PIT), {N_ENSEMBLE}-member ensembles")
    fig.tight_layout()
    fig.savefig(FIGDIR / "rank_histogram_gc.png", dpi=150)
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
    fig.suptitle("Reliability curve")
    fig.tight_layout()
    fig.savefig(FIGDIR / "reliability_curve_gc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    xi = np.arange(len(CHANNELS))
    widths = [mean_width[c] for c in CHANNELS]
    penalties = [mean_penalty[c] for c in CHANNELS]
    ax.bar(xi, widths, 0.5, label="interval width", color="tab:blue")
    ax.bar(xi, penalties, 0.5, bottom=widths, label="out-of-interval penalty", color="tab:red")
    ax.set_xticks(xi)
    ax.set_xticklabels(CHANNELS)
    ax.set_ylabel("mean interval (Winkler) score")
    ax.set_title("Interval score @ 80% (p10-p90), lower is better")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "interval_score.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    lead_h = np.arange(1, HORIZON + 1)
    for ax, c in zip(axes, CHANNELS):
        ax.plot(lead_h, ratio_by_lead[c], marker="o", ms=4, color="tab:blue")
        ax.axhline(1.0, color="gray", ls="--", lw=1, label="ideal")
        ax.set_title(c)
        ax.set_xlabel("lead time (h)")
    axes[0].set_ylabel("spread / RMSE")
    axes[0].legend(fontsize=8)
    fig.suptitle("Spread-skill ratio by lead time (bias-corrected)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "spread_skill_ratio.png", dpi=150)
    plt.close(fig)

    print(f"\nfigures written to {FIGDIR}/")


if __name__ == "__main__":
    main()
