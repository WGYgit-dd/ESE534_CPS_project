#!/usr/bin/env python3
"""Train the diffusion forecaster on the real Rye data, then plot how it
actually performs on a held-out slice of real measurements, against two
classical point-forecast baselines (climatology, smart persistence).

    python scripts/train_diffusion_rye.py --epochs 150

Requires, in addition to requirements.txt: ``h5py`` (to read met_data.h5) and
``matplotlib`` (to draw the figures).  Both files are expected at the project
root: ``rye_generation_and_load.csv`` and ``met_data.h5`` (see rye_data.py).

Evaluation choices, and why:

* Only hours where ``clearsky_kw > 0`` (the sun is physically above the
  horizon) count towards coverage and skill score.  At 63.4N a lot of the
  held-out period (late Oct - mid Dec) is night; counting "predicted 0,
  actual 0" as a calibration success inflates coverage for free, for every
  method equally, so it has to come out of the denominator, not just be
  visually noted.
* Skill score, not raw CRPS, is the headline number: SS = 1 - score_model /
  score_reference.  SS > 0 means the diffusion model beats that reference,
  SS <= 0 means it does not, and that is reported as such.
* The x-axis is the real UTC clock hour being forecast (0-23), not "lead
  time".  Evaluation windows start every ``STRIDE`` = 6h, which divides 24
  evenly, so a lead-time axis aliases: "lead time = 5" always lands on the
  same handful of clock hours across all windows, producing a sawtooth that
  looks like a forecast-skill pattern but is really a sampling artefact.
  Binning by the actual clock hour of the *target* step removes that.

Output:
  data/diffusion_rye.npz           - the trained model
  reports/diffusion_rye/*.png      - fan charts, CRPS-by-hour, coverage-by-hour, skill scores
  reports/diffusion_rye/summary.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.forecast.base import ForecastContext
from microgrid_cps.forecast.diffusion import DiffusionForecaster, train
from rye_data import RyeDataset, load_rye

HORIZON = 24
LAGS = 48  # history kept in ForecastContext.*_history
HOLDOUT_HOURS = 24 * 42  # last 6 weeks of the real record, never trained on
STRIDE = 6  # evaluate every 6h so windows overlap less
N_SCENARIOS = 100
CLIMATOLOGY_WINDOW_DAYS = 60  # trailing days of training data used per hour-of-day bucket


# --------------------------------------------------------------------------- #
# dataset slicing / context construction
# --------------------------------------------------------------------------- #


def slice_dataset(ds: RyeDataset, start: int, end: int) -> RyeDataset:
    """A contiguous window of ``ds``, keeping the real archive and real clock."""
    return RyeDataset(
        dt_hours=ds.dt_hours,
        hour_of_year=ds.hour_of_year[start:end],
        pv_kw=ds.pv_kw[start:end],
        wind_kw=ds.wind_kw[start:end],
        load_kw=ds.load_kw[start:end],
        clearsky_kw=ds.clearsky_kw[start:end],
        cloud=ds.cloud[start:end],
        temp_c=ds.temp_c[start:end],
        seed=ds.seed,
        longitude=ds.longitude,
        archive=ds.archive,
        start_epoch_h=ds.start_epoch_h + start * ds.dt_hours,
    )


def make_context(ds: RyeDataset, t: int, pv_capacity: float, wind_capacity: float):
    weather = ds.weather_forecast(t, HORIZON)
    lo = max(0, t - LAGS)
    ctx = ForecastContext(
        t=t,
        hour_of_year=float(ds.hour_of_year[t]),
        horizon=HORIZON,
        dt_hours=ds.dt_hours,
        pv_history=ds.pv_kw[lo:t],
        wind_history=ds.wind_kw[lo:t],
        load_history=ds.load_kw[lo:t],
        clearsky_kw=ds.clearsky_kw[t : t + HORIZON],
        clearsky_history=ds.clearsky_kw[lo:t],
        history_last_step=t - 1,
        weather=weather,
        pv_capacity_kw=pv_capacity,
        wind_capacity_kw=wind_capacity,
    )
    actual_pv = ds.pv_kw[t : t + HORIZON]
    return ctx, actual_pv


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #


def crps_ensemble(ensemble: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Unbiased energy-form CRPS, one value per lead step.

    ``ensemble`` is (n_scenarios, horizon), ``actual`` is (horizon,).
    """
    n = ensemble.shape[0]
    term1 = np.mean(np.abs(ensemble - actual[None, :]), axis=0)
    diffs = np.abs(ensemble[:, None, :] - ensemble[None, :, :])
    term2 = diffs.sum(axis=(0, 1)) / (2.0 * n * n)
    return term1 - term2


# --------------------------------------------------------------------------- #
# classical baselines
# --------------------------------------------------------------------------- #


def build_climatology(train_ds: RyeDataset, window_days: int = CLIMATOLOGY_WINDOW_DAYS) -> np.ndarray:
    """Mean measured PV per hour-of-day, over the last ``window_days`` of training.

    A true day-of-year climatology is not available here: training only
    covers 2020-01-01..2020-10-30, so there is zero historical data for the
    holdout's own calendar days (Nov-Dec).  Using the most recent
    ``window_days`` of training (closer in season than averaging the whole
    year) is the honest fallback, and it is still a real limitation worth
    stating rather than hiding: this climatology is extrapolated across a
    season boundary, not measured for the season it is predicting.
    """
    hour_of_day = (train_ds.hour_of_year % 24).astype(int)
    recent = train_ds.hour_of_year >= (train_ds.hour_of_year[-1] - 24 * window_days)
    table = np.zeros(24)
    for h in range(24):
        mask = recent & (hour_of_day == h)
        table[h] = train_ds.pv_kw[mask].mean() if mask.any() else 0.0
    return table


def climatology_predict(table: np.ndarray, hour_of_year_future: np.ndarray) -> np.ndarray:
    hod = (hour_of_year_future % 24).astype(int)
    return table[hod]


def smart_persistence_predict(ctx: ForecastContext) -> np.ndarray:
    """Persist today's *clear-sky index*, not the raw power, forward.

    forecast(t+k) = clearsky(t+k) * (pv(t) / clearsky(t))

    The standard solar-forecasting baseline: it reproduces tomorrow's
    diurnal shape exactly (unlike naive persistence of raw power) and only
    assumes "whatever fraction of clear-sky we're getting right now keeps
    holding".
    """
    if len(ctx.pv_history) and ctx.clearsky_history[-1] > 1e-3:
        k_recent = float(np.clip(ctx.pv_history[-1] / ctx.clearsky_history[-1], 0.0, 1.2))
    else:
        k_recent = 0.0
    return np.maximum(k_recent * ctx.clearsky_kw, 0.0)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("data/diffusion_rye.npz"))
    parser.add_argument("--figdir", type=Path, default=Path("reports/diffusion_rye"))
    args = parser.parse_args()

    cfg = Config()
    full = load_rye(cfg)
    n = len(full)
    hold_from = n - HOLDOUT_HOURS
    train_ds = slice_dataset(full, 0, hold_from)
    holdout_ds = slice_dataset(full, hold_from - LAGS, n)  # overlap so ctx history exists at t=LAGS

    pv_capacity = float(train_ds.pv_kw.max())
    wind_capacity = float(train_ds.wind_kw.max())

    print(
        f"Rye dataset: {n} hourly steps total "
        f"({n / 24:.0f} days), training on {len(train_ds)}, "
        f"holding out the last {HOLDOUT_HOURS} h ({HOLDOUT_HOURS / 24:.0f} days)"
    )
    print(f"PV capacity (for normalisation) {pv_capacity:.1f} kW, wind capacity {wind_capacity:.1f} kW")

    started = time.time()
    model = train(
        train_ds,
        pv_capacity,
        wind_capacity,
        horizon=HORIZON,
        hidden=args.hidden,
        epochs=args.epochs,
    )
    print(f"trained in {time.time() - started:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"saved model to {args.out}")

    diffusion_fc = DiffusionForecaster(model, seed=0)
    climatology_table = build_climatology(train_ds)

    # ------------------------------------------------------------------ #
    # evaluate on the never-trained-on holdout, binned by real clock hour,
    # daylight (clearsky_kw > 0) samples only
    # ------------------------------------------------------------------ #
    eval_ts = list(range(LAGS, len(holdout_ds) - HORIZON, STRIDE))
    err_by_hour = {"diffusion": [[] for _ in range(24)],
                    "climatology": [[] for _ in range(24)],
                    "smart_persistence": [[] for _ in range(24)]}
    coverage_hit_by_hour = np.zeros(24)
    coverage_n_by_hour = np.zeros(24)
    fan_examples = []
    n_daylight_samples = 0
    n_total_samples = 0

    for t in eval_ts:
        ctx, actual = make_context(holdout_ds, t, pv_capacity, wind_capacity)
        future_hoy = holdout_ds.hour_of_year[t : t + HORIZON]
        daylight = holdout_ds.clearsky_kw[t : t + HORIZON] > 0.0

        sc = diffusion_fc.predict(ctx, N_SCENARIOS)
        diff_crps = crps_ensemble(sc.pv, actual)
        p10, p90 = sc.quantile("pv", 0.10), sc.quantile("pv", 0.90)
        hit = (actual >= p10) & (actual <= p90)

        clim_pred = climatology_predict(climatology_table, future_hoy)
        clim_err = np.abs(clim_pred - actual)

        sp_pred = smart_persistence_predict(ctx)
        sp_err = np.abs(sp_pred - actual)

        n_total_samples += HORIZON
        for k in range(HORIZON):
            if not daylight[k]:
                continue
            n_daylight_samples += 1
            h = int(future_hoy[k]) % 24
            err_by_hour["diffusion"][h].append(diff_crps[k])
            err_by_hour["climatology"][h].append(clim_err[k])
            err_by_hour["smart_persistence"][h].append(sp_err[k])
            coverage_hit_by_hour[h] += hit[k]
            coverage_n_by_hour[h] += 1

        if len(fan_examples) < 3 and t % (24 * 10) == 0:
            fan_examples.append((t, actual.copy(), sc.pv.copy()))

    hours_with_data = [h for h in range(24) if coverage_n_by_hour[h] > 0]
    mean_err = {
        name: np.array([np.mean(buckets[h]) if buckets[h] else np.nan for h in range(24)])
        for name, buckets in err_by_hour.items()
    }
    coverage_by_hour = np.where(coverage_n_by_hour > 0, coverage_hit_by_hour / np.maximum(coverage_n_by_hour, 1), np.nan)

    pooled = {name: np.concatenate([buckets[h] for h in hours_with_data]) for name, buckets in err_by_hour.items()}
    diffusion_score = float(np.mean(pooled["diffusion"]))
    climatology_score = float(np.mean(pooled["climatology"]))
    smart_persistence_score = float(np.mean(pooled["smart_persistence"]))
    skill_vs_climatology = 1.0 - diffusion_score / climatology_score
    skill_vs_smart_persistence = 1.0 - diffusion_score / smart_persistence_score
    pooled_coverage = float(coverage_hit_by_hour.sum() / coverage_n_by_hour.sum())

    summary_lines = [
        f"Rye real-data evaluation, {len(eval_ts)} windows x {HORIZON}h horizon, "
        f"{n_daylight_samples}/{n_total_samples} samples kept (clearsky_kw > 0 only)",
        f"climatology baseline built from the trailing {CLIMATOLOGY_WINDOW_DAYS} days of training "
        f"(no day-of-year match exists: training ends before the holdout's season starts)",
        "",
        f"{'method':<20}{'mean error (kW)':>18}",
        f"{'diffusion (CRPS)':<20}{diffusion_score:>18.2f}",
        f"{'climatology (MAE)':<20}{climatology_score:>18.2f}",
        f"{'smart persistence (MAE)':<20}{smart_persistence_score:>18.2f}",
        "",
        f"skill score vs climatology:        {skill_vs_climatology:+.3f}"
        f"  ({'diffusion wins' if skill_vs_climatology > 0 else 'diffusion loses'})",
        f"skill score vs smart persistence:  {skill_vs_smart_persistence:+.3f}"
        f"  ({'diffusion wins' if skill_vs_smart_persistence > 0 else 'diffusion loses'})",
        f"pooled p10-p90 coverage (daylight only, nominal 0.80): {pooled_coverage:.2f}",
    ]
    print("\n".join(summary_lines))

    args.figdir.mkdir(parents=True, exist_ok=True)
    (args.figdir / "summary.txt").write_text("\n".join(summary_lines) + "\n")
    for stale in ("crps_by_lead.png", "coverage_by_lead.png"):
        (args.figdir / stale).unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    # figures
    # ------------------------------------------------------------------ #
    lead_h = np.arange(1, HORIZON + 1)

    fig, axes = plt.subplots(1, len(fan_examples), figsize=(5 * len(fan_examples), 4), sharey=True)
    if len(fan_examples) == 1:
        axes = [axes]
    for ax, (t, actual, ens) in zip(axes, fan_examples):
        p10, p50, p90 = np.quantile(ens, [0.1, 0.5, 0.9], axis=0)
        ax.fill_between(lead_h, p10, p90, color="tab:blue", alpha=0.25, label="p10-p90")
        ax.plot(lead_h, p50, color="tab:blue", lw=1.5, label="median forecast")
        ax.plot(lead_h, actual, color="black", lw=1.8, label="actual")
        ax.set_title(f"holdout hour {t}")
        ax.set_xlabel("lead time (h)")
    axes[0].set_ylabel("PV power (kW)")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Diffusion forecaster: example PV fan charts on real held-out Rye data")
    fig.tight_layout()
    fig.savefig(args.figdir / "fan_charts.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, marker, color in (
        ("diffusion", "o", "tab:blue"),
        ("climatology", "s", "tab:orange"),
        ("smart_persistence", "^", "tab:green"),
    ):
        ax.plot(hours_with_data, mean_err[name][hours_with_data], marker=marker, ms=4, color=color, label=name)
    ax.set_xlabel("hour of day (UTC)")
    ax.set_ylabel("mean error (kW), lower is better")
    ax.set_title("Forecast error by hour of day, daylight only (real Rye holdout)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.figdir / "error_by_hour.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(hours_with_data, coverage_by_hour[hours_with_data], marker="o", ms=4, color="tab:blue", label="diffusion")
    ax.axhline(0.80, color="gray", ls="--", lw=1, label="nominal (0.80)")
    ax.set_xlabel("hour of day (UTC)")
    ax.set_ylabel("empirical p10-p90 coverage")
    ax.set_ylim(0, 1)
    ax.set_title("Calibration by hour of day, daylight only (real Rye holdout)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.figdir / "coverage_by_hour.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["vs climatology", "vs smart\npersistence"],
                   [skill_vs_climatology, skill_vs_smart_persistence],
                   color=["tab:orange", "tab:green"])
    ax.axhline(0.0, color="black", lw=1)
    ax.set_ylabel("skill score (diffusion), >0 = beats baseline")
    ax.set_title("Diffusion skill score vs classical baselines")
    for b, v in zip(bars, [skill_vs_climatology, skill_vs_smart_persistence]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.2f}", ha="center",
                 va="bottom" if v >= 0 else "top")
    fig.tight_layout()
    fig.savefig(args.figdir / "skill_scores.png", dpi=150)
    plt.close(fig)

    print(f"\nfigures written to {args.figdir}/")


if __name__ == "__main__":
    main()
