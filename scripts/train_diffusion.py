#!/usr/bin/env python3
"""Train the conditional diffusion forecaster and save it to data/diffusion.npz.

    python scripts/train_diffusion.py --epochs 150

Training uses the same dataset the simulation runs on, but only the part before
``sim.start_index`` - the demo window is held out, so the scenarios shown in the
dashboard are genuinely out of sample.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.data import Dataset, synthesize
from microgrid_cps.forecast.diffusion import DiffusionForecaster, train


def slice_dataset(dataset: Dataset, start: int, end: int) -> Dataset:
    cut = slice(start, end)
    return Dataset(
        dt_hours=dataset.dt_hours,
        hour_of_year=dataset.hour_of_year[cut],
        pv_kw=dataset.pv_kw[cut],
        wind_kw=dataset.wind_kw[cut],
        load_kw=dataset.load_kw[cut],
        clearsky_kw=dataset.clearsky_kw[cut],
        cloud=dataset.cloud[cut],
        temp_c=dataset.temp_c[cut],
        seed=dataset.seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--steps", type=int, default=100, help="diffusion steps")
    parser.add_argument("--out", type=Path, default=Path("data/diffusion.npz"))
    args = parser.parse_args()

    cfg = Config()
    full = synthesize(cfg)
    # Everything except a two-week band around the demo window: a real operator
    # has years of history from every season, just not the days ahead.
    hold_from, hold_to = cfg.sim.start_index, cfg.sim.start_index + 24 * 14
    parts = [slice_dataset(full, 0, hold_from), slice_dataset(full, hold_to, len(full))]
    print(f"training on {sum(len(p) for p in parts)} steps, holding out {hold_to - hold_from}")

    started = time.time()
    model = train(
        parts,
        pv_capacity=cfg.site.pv_kw,
        wind_capacity=cfg.site.wind_kw,
        horizon=cfg.control.horizon,
        n_steps=args.steps,
        hidden=args.hidden,
        epochs=args.epochs,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"saved {args.out} in {time.time() - started:.1f}s")

    # sanity check: sample on a held-out day and compare with the truth
    from microgrid_cps.forecast import ForecastContext

    t = cfg.sim.start_index + 200
    history = slice(t - cfg.sim.history, t)
    ctx = ForecastContext(
        t=t,
        hour_of_year=float(full.hour_of_year[t]),
        horizon=cfg.control.horizon,
        dt_hours=cfg.sim.dt_hours,
        pv_history=full.pv_kw[history],
        wind_history=full.wind_kw[history],
        load_history=full.load_kw[history],
        clearsky_kw=full.clearsky_kw[t : t + cfg.control.horizon],
        clearsky_history=full.clearsky_kw[history],
        history_last_step=t - 1,
        weather=full.weather_forecast(t, cfg.control.horizon),
        pv_capacity_kw=cfg.site.pv_kw,
        wind_capacity_kw=cfg.site.wind_kw,
    )
    scenarios = DiffusionForecaster(model).predict(ctx, 200)
    truth_pv = full.pv_kw[t : t + cfg.control.horizon]
    truth_load = full.load_kw[t : t + cfg.control.horizon]
    inside = lambda samples, truth: float(
        np.mean(
            (truth >= np.quantile(samples, 0.1, axis=0)) & (truth <= np.quantile(samples, 0.9, axis=0))
        )
    )
    print(f"  held-out day: PV   p10-p90 coverage {inside(scenarios.pv, truth_pv):.0%} (target ~80%)")
    print(f"  held-out day: load p10-p90 coverage {inside(scenarios.load, truth_load):.0%}")
    print(f"  mean |PV error| {np.abs(scenarios.pv.mean(axis=0) - truth_pv).mean():.1f} kW")


if __name__ == "__main__":
    main()
