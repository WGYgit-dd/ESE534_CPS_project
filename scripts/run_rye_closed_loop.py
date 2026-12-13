#!/usr/bin/env python3
"""Run the real-Rye 72 h shortage experiment through the existing CPS stack.

    /private/tmp/microgrid-rye-venv/bin/python scripts/run_rye_closed_loop.py

The script selects one window from the fixed final 42-day holdout, writes a
four-panel event profile, runs a 4-step timing smoke test, then the five Rye
controller stacks and a separate synthetic SOC-spoof check. No training occurs.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.data import sun_elevation_deg, synthesize
from microgrid_cps.forecast.cache import ForecastCache
from microgrid_cps.simulator import Simulation, StackSpec
from rye_data import load_rye

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rye_closed_loop"
RYE_MODEL = ROOT / "data" / "diffusion_rye.npz"
SYNTH_MODEL = ROOT / "data" / "diffusion.npz"
HOLDOUT_HOURS = 42 * 24
EVENT_HOURS = 72
HORIZON = 24
SMOKE_STEPS = 4
ENSEMBLE = 20
REDUCED_SCENARIOS = 8
DENOISE_STEPS = 20

SYNTHETIC_SENSOR_DEMO = ("soc_spoof", 24, {"duration": 12, "offset_frac": 0.35})

METHODS = [
    ("rule", StackSpec("stack", "Rule-based", "persistence", "rule", False)),
    ("mpc_copula", StackSpec("stack", "MPC + Copula", "copula", "mpc", False)),
    ("mpc_copula_safety", StackSpec("stack", "MPC + Copula + Safety", "copula", "mpc", True)),
    ("mpc_diffusion", StackSpec("stack", "MPC + Diffusion", "diffusion", "mpc", False,
                                str(RYE_MODEL), True)),
    ("mpc_diffusion_safety", StackSpec("stack", "MPC + Diffusion + Safety", "diffusion", "mpc", True,
                                       str(RYE_MODEL), True)),
]


def timestamp(ds, t: int) -> datetime:
    if hasattr(ds, "start_epoch_h"):
        epoch_h = ds.start_epoch_h + t * ds.dt_hours
        return datetime.fromtimestamp(epoch_h * 3600.0, timezone.utc)
    return datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(hours=t * ds.dt_hours)


def json_default(value):
    """Convert NumPy scalar/array values from telemetry to JSON primitives."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def select_event(ds) -> tuple[int, dict]:
    """Pick the largest actual 72 h deficit in the fixed test period.

    Leave 24 observed hours after the event so every decision in the selected
    window still has a complete 24 h forecast target for evaluation.
    """
    n = len(ds)
    hold_start = n - HOLDOUT_HOURS
    latest_start = n - EVENT_HOURS - HORIZON
    if hold_start < 48 or latest_start < hold_start:
        raise ValueError("Rye record is too short for the requested holdout, history, and horizon")
    deficit = np.maximum(ds.load_kw - ds.pv_kw - ds.wind_kw, 0.0)
    rolling = np.convolve(deficit, np.ones(EVENT_HOURS), mode="valid")
    start = hold_start + int(np.argmax(rolling[hold_start : latest_start + 1]))
    end = start + EVENT_HOURS
    sl = slice(start, end)
    record = {
        "dataset": "Rye CSV observations",
        "holdout_start_index": hold_start,
        "holdout_hours": HOLDOUT_HOURS,
        "start_index": start,
        "end_index_exclusive": end,
        "start_utc": timestamp(ds, start).isoformat(),
        "end_utc_exclusive": timestamp(ds, end).isoformat(),
        # The last simulated decision is at end - 1 and its 24-slot forecast
        # includes that hour, so its final target is end + HORIZON - 2.
        "last_observed_target_utc": timestamp(ds, end + HORIZON - 2).isoformat(),
        "duration_hours": EVENT_HOURS,
        "dt_hours": ds.dt_hours,
        "pv_generation_kwh": float(ds.pv_kw[sl].sum() * ds.dt_hours),
        "wind_generation_kwh": float(ds.wind_kw[sl].sum() * ds.dt_hours),
        "load_demand_kwh": float(ds.load_kw[sl].sum() * ds.dt_hours),
        "cumulative_net_deficit_kwh": float(deficit[sl].sum() * ds.dt_hours),
        "net_deficit_hours": int(np.count_nonzero(deficit[sl] > 1e-9)),
        "max_hourly_deficit_kw": float(deficit[sl].max()),
        "pv_max_kw": float(ds.pv_kw.max()),
        "wind_max_kw": float(ds.wind_kw.max()),
        "load_max_kw": float(ds.load_kw.max()),
        "units": {"power": "kW", "energy": "kWh", "time": "UTC, hourly"},
    }
    return start, record


def plot_selected_event(ds, start: int, path: Path) -> None:
    end = start + EVENT_HOURS
    x = [timestamp(ds, t) for t in range(start, end)]
    pv, wind, load = ds.pv_kw[start:end], ds.wind_kw[start:end], ds.load_kw[start:end]
    deficit = np.maximum(load - pv - wind, 0.0)
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(x, pv, color="tab:orange")
    axes[0].set_ylabel("PV (kW)")
    axes[1].plot(x, wind, color="tab:blue")
    axes[1].set_ylabel("Wind (kW)")
    axes[2].plot(x, load, color="tab:red")
    axes[2].set_ylabel("Load (kW)")
    axes[3].fill_between(x, 0, deficit, color="tab:purple", alpha=0.35)
    axes[3].plot(x, deficit, color="tab:purple", lw=1)
    axes[3].set_ylabel("Net deficit\n(kW)")
    axes[3].set_xlabel("UTC")
    fig.suptitle("Selected Rye 72 h shortage from held-out period")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_config(ds, start: int, seed: int = 7) -> Config:
    cfg = Config()
    cfg.sim.start_index = start
    cfg.sim.seed = seed
    cfg.control.horizon = HORIZON
    cfg.control.ensemble_size = ENSEMBLE
    cfg.control.denoise_steps = DENOISE_STEPS
    cfg.control.n_scenarios = REDUCED_SCENARIOS
    # Use measured resource maxima for input normalization/caps. Battery, genset,
    # SOC and fuel specifications remain the existing CPS defaults.
    cfg.site.pv_kw = float(ds.pv_kw.max())
    cfg.site.wind_kw = float(ds.wind_kw.max())
    return cfg


def simulate(ds, start: int, spec: StackSpec, cache: ForecastCache, steps: int,
             seed: int = 7, injected_event: tuple[str, int, dict] | None = None,
             *, tight_margin_window: int | None = None) -> tuple[list[dict], float]:
    cfg = make_config(ds, start, seed)
    if tight_margin_window is not None:
        cfg.control.attack_margin = "tight"
        cfg.control.attack_window_steps = tight_margin_window
    sim = Simulation(cfg, dataset=ds, specs=[spec], forecast_cache=cache)
    if injected_event is not None:
        name, offset, params = injected_event
        sim.inject(name, at=start + offset, **params)
    logs = []
    began = time.perf_counter()
    for _ in range(steps):
        payload = sim.step()
        t = payload["t"]
        stack = payload["stacks"][spec.key]
        exo, flows = payload["exogenous"], stack["flows"]
        solar_elevation = float(sun_elevation_deg(
            ds.hour_of_year[t], cfg.site.latitude, cfg.site.longitude
        ))
        nwp_cloud = float(ds.weather_forecast(t, 1)["cloud"][0])
        clear_sky_kw = float(ds.clearsky_kw[t])
        is_daylight = solar_elevation > 0.0
        solar_reference_min_kw = max(1.0, 0.02 * float(ds.pv_kw.max()))
        solar_level = (
            float(np.clip(ds.pv_kw[t] / clear_sky_kw, 0.0, 1.0))
            if is_daylight and clear_sky_kw >= solar_reference_min_kw else 0.0
        )
        row = {
            "method": spec.label,
            "t_index": t,
            "timestamp_utc": timestamp(ds, t).isoformat(),
            "pv_available_kw": float(ds.pv_kw[t]),
            "wind_available_kw": float(ds.wind_kw[t]),
            "load_demand_kw": float(ds.load_kw[t]),
            "net_deficit_kw": max(float(ds.load_kw[t] - ds.pv_kw[t] - ds.wind_kw[t]), 0.0),
            "clear_sky_pv_kw": clear_sky_kw,
            "solar_elevation_deg": solar_elevation,
            "daylight": int(is_daylight),
            "solar_level": solar_level,
            "met_nwp_cloud_fraction": nwp_cloud,
            "critical_unserved_kw": stack["evaluation"]["critical_unserved_kw"],
            "flows_json": json.dumps(flows, separators=(",", ":"), default=json_default),
            "action_json": json.dumps(stack["action"], separators=(",", ":"), default=json_default),
            "estimate_json": json.dumps(stack["estimate"], separators=(",", ":"), default=json_default),
            "safety_json": json.dumps(stack["safety"], separators=(",", ":"), default=json_default),
            "forecast_method": stack["forecast"]["method"],
            "forecast_samples": stack["forecast"]["n"],
            "forecast_pv_json": json.dumps(stack["forecast"]["pv"], separators=(",", ":"), default=json_default),
            "forecast_wind_json": json.dumps(stack["forecast"]["wind"], separators=(",", ":"), default=json_default),
            "forecast_load_json": json.dumps(stack["forecast"]["load"], separators=(",", ":"), default=json_default),
            "forecast_renewable_json": json.dumps(stack["forecast"]["renewable"], separators=(",", ":"), default=json_default),
            "backup_kwh_json": json.dumps(stack["forecast"]["backup_kwh"], separators=(",", ":"), default=json_default),
            "h_estimate_pre_kwh": stack["evaluation"]["h_estimate_pre_kwh"],
            "h_true_pre_kwh": stack["evaluation"]["h_true_pre_kwh"],
            "h_true_post_kwh": stack["evaluation"]["h_true_post_kwh"],
            "cbf_constraint_violation": int(stack["evaluation"]["cbf_constraint_violation"]),
            "cbf_infeasible": int(stack["evaluation"]["cbf_infeasible"]),
            "stl_json": json.dumps(stack["stl"], separators=(",", ":"), default=json_default),
            "plan_json": json.dumps(stack["plan"], separators=(",", ":"), default=json_default),
            "timing_json": json.dumps(stack["timing_ms"], separators=(",", ":"), default=json_default),
        }
        if tight_margin_window is not None:
            if injected_event is not None:
                row["active_sensor_demo"] = any(e["name"] == injected_event[0] for e in payload["events"])
            row["part3_window_hours"] = tight_margin_window * ds.dt_hours
            row.update({k: v for k, v in stack["evaluation"].items() if k.startswith("part3_")})
        logs.append(row)
    return logs, time.perf_counter() - began


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(label: str, rows: list[dict], runtime_s: float, dt: float) -> dict:
    flows = [json.loads(row["flows_json"]) for row in rows]
    final_stl = json.loads(rows[-1]["stl_json"])
    robustness = [v["robustness"] for v in final_stl.values() if v["robustness"] is not None]
    h_values = [min(r[k] for r in rows) for k in ("h_estimate_pre_kwh", "h_true_pre_kwh", "h_true_post_kwh")]
    fuel_initial = Config().diesel.tank_litres
    return {
        "method": label,
        "simulation_steps": len(rows),
        "critical_unserved_kwh": round(sum(row["critical_unserved_kw"] for row in rows) * dt, 4),
        "total_unserved_kwh": round(sum(f["unserved_kw"] for f in flows) * dt, 4),
        "noncritical_shed_kwh": round(sum(f["shed_kw"] for f in flows) * dt, 4),
        "fuel_consumed_l": round(sum(f["fuel_l"] for f in flows), 4),
        "initial_fuel_l": fuel_initial,
        "remaining_fuel_l": round(flows[-1]["fuel_litres_left"], 4),
        "min_soc_kwh": round(min(f["soc_kwh"] for f in flows), 4),
        "min_soc_percent": round(100 * min(f["soc_frac"] for f in flows), 4),
        "min_estimated_h_kwh": round(h_values[0], 4),
        "min_true_h_pre_kwh": round(h_values[1], 4),
        "min_true_h_post_kwh": round(h_values[2], 4),
        "cbf_interventions": sum(json.loads(r["safety_json"])['intervened'] for r in rows),
        "cbf_constraint_violations": sum(int(r["cbf_constraint_violation"]) for r in rows),
        "cbf_infeasibility_count": sum(int(r["cbf_infeasible"]) for r in rows),
        "stl_robustness_json": json.dumps(final_stl, separators=(",", ":")),
        "min_final_stl_robustness": round(float(min(robustness)), 4) if robustness else None,
        "runtime_s": round(runtime_s, 4),
        "mean_total_ms_per_step": round(float(np.mean([json.loads(r["timing_json"])["total_ms"] for r in rows])), 4),
        "mean_diffusion_ms_cache_misses": round(float(np.mean([
            json.loads(r["timing_json"])["diffusion_inference_ms"] for r in rows
            if r["forecast_method"] == "diffusion" and not json.loads(r["timing_json"])["forecast_cache_hit"]
        ] or [0.0])), 4),
        "mean_scenario_reduction_ms": round(float(np.mean([json.loads(r["timing_json"])["scenario_reduction_ms"] for r in rows])), 4),
        "mean_mpc_ms": round(float(np.mean([json.loads(r["timing_json"])["mpc_solve_ms"] for r in rows])), 4),
    }


def plot_experiments(ds, start: int, logs_by_method: dict[str, list[dict]], out: Path) -> None:
    labels = {key: rows[0]["method"] for key, rows in logs_by_method.items()}
    x = [timestamp(ds, t) for t in range(start, start + EVENT_HOURS)]
    pv, wind, load = ds.pv_kw[start:start + EVENT_HOURS], ds.wind_kw[start:start + EVENT_HOURS], ds.load_kw[start:start + EVENT_HOURS]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(x, pv + wind, label="Rye PV + wind", color="tab:green")
    ax.plot(x, load, label="Rye load", color="tab:red")
    ax.plot(x, pv, label="PV", color="tab:orange", alpha=0.8)
    ax.plot(x, wind, label="Wind", color="tab:blue", alpha=0.8)
    ax.set_ylabel("Power (kW)")
    ax.legend(ncol=4)
    ax.set_title("Rye renewable generation and demand")
    fig.tight_layout(); fig.savefig(out / "01_rye_generation_vs_load.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for key, rows in logs_by_method.items():
        y = [json.loads(r["flows_json"])["soc_frac"] * 100 for r in rows]
        ax.plot(x, y, label=labels[key])
    ax.set_ylabel("Battery SOC (%)"); ax.legend(ncol=2); ax.set_title("Battery SOC")
    fig.tight_layout(); fig.savefig(out / "02_battery_soc.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for key, rows in logs_by_method.items():
        y = [json.loads(r["flows_json"])["fuel_litres_left"] for r in rows]
        ax.plot(x, y, label=labels[key])
    ax.set_ylabel("Fuel remaining (L)"); ax.legend(ncol=2); ax.set_title("Diesel fuel remaining")
    fig.tight_layout(); fig.savefig(out / "03_fuel_remaining.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for key, rows in logs_by_method.items():
        ax.plot(x, [r["h_estimate_pre_kwh"] for r in rows], label=f"{labels[key]}: estimate")
        ax.plot(x, [r["h_true_post_kwh"] for r in rows], ls="--", alpha=0.75,
                label=f"{labels[key]}: true")
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("Safety margin h (kWh)"); ax.legend(ncol=2, fontsize=8); ax.set_title("Estimated and true safety margins")
    fig.tight_layout(); fig.savefig(out / "04_safety_margin.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for key, rows in logs_by_method.items():
        y = np.cumsum([r["critical_unserved_kw"] * ds.dt_hours for r in rows])
        ax.plot(x, y, label=labels[key])
    ax.set_ylabel("Cumulative critical unserved energy (kWh)"); ax.legend(ncol=2)
    ax.set_title("Critical unserved energy")
    fig.tight_layout(); fig.savefig(out / "05_cumulative_critical_unserved.png", dpi=150); plt.close(fig)

    drows = logs_by_method["mpc_diffusion_safety"]
    first = json.loads(drows[0]["forecast_pv_json"])
    q10, q50, q90 = (np.asarray(first[q], dtype=float) for q in ("p10", "p50", "p90"))
    actual = ds.pv_kw[start:start + HORIZON]
    leads = np.arange(1, HORIZON + 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(leads, q10, q90, color="tab:blue", alpha=0.22, label="Diffusion p10–p90")
    ax.plot(leads, q50, color="tab:blue", label="Diffusion p50")
    ax.plot(leads, actual, color="black", marker="o", ms=3, label="Rye observed PV")
    ax.set_xlabel("Lead (h)"); ax.set_ylabel("PV (kW)"); ax.legend()
    ax.set_title("Diffusion forecast at shortage-event start")
    fig.tight_layout(); fig.savefig(out / "06_diffusion_forecast_band.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not RYE_MODEL.is_file():
        raise FileNotFoundError(f"Rye-trained diffusion checkpoint missing: {RYE_MODEL}")
    cfg = Config()
    ds = load_rye(cfg)
    start, event = select_event(ds)
    (OUT / "selected_event.json").write_text(json.dumps(event, indent=2) + "\n")
    plot_selected_event(ds, start, OUT / "selected_event_profile.png")
    print("selected event:", json.dumps(event, separators=(",", ":")), flush=True)
    print(f"device=cpu, ensemble={ENSEMBLE}, horizon={HORIZON}, denoise={DENOISE_STEPS}, scenarios={REDUCED_SCENARIOS}; model=Rye checkpoint", flush=True)

    cache = ForecastCache()
    smoke = []
    for key, spec in METHODS:
        spec.key = "stack"
        rows, wall = simulate(ds, start, spec, cache, SMOKE_STEPS)
        if any(r["forecast_method"] != spec.forecaster for r in rows):
            raise RuntimeError(f"forecaster mismatch in smoke test for {key}: {[r['forecast_method'] for r in rows]}")
        smoke_summary = summarize(spec.label, rows, wall, ds.dt_hours)
        smoke_summary["method_key"] = key
        smoke_summary["estimated_72h_s"] = round(smoke_summary["mean_total_ms_per_step"] * EVENT_HOURS / 1000.0, 3)
        smoke.append(smoke_summary)
        print("smoke:", json.dumps(smoke_summary, separators=(",", ":")), flush=True)
    write_csv(OUT / "smoke_timings.csv", smoke)

    logs_by_method: dict[str, list[dict]] = {}
    summaries = []
    all_rows = []
    experiment_started = time.perf_counter()
    for key, spec in METHODS:
        spec.key = "stack"
        rows, wall = simulate(ds, start, spec, cache, EVENT_HOURS)
        for r in rows:
            r["method_key"] = key
            r["calibration"] = "uncalibrated: no matching Rye calibration file found"
        logs_by_method[key] = rows
        all_rows.extend(rows)
        write_csv(OUT / f"{key}_hourly.csv", rows)
        summary = summarize(spec.label, rows, wall, ds.dt_hours)
        summary.update({"method_key": key, "calibration": "uncalibrated"})
        summaries.append(summary)
        print("completed:", json.dumps(summary, separators=(",", ":")), flush=True)

    write_csv(OUT / "all_hourly.csv", all_rows)
    write_csv(OUT / "summary.csv", summaries)
    plot_experiments(ds, start, logs_by_method, OUT)

    # Existing SOC spoof event is exercised only on a separate synthetic run.
    synth_cfg = Config()
    synth_ds = synthesize(synth_cfg)
    synth_start = synth_cfg.sim.start_index
    synth_spec = StackSpec("stack", "Synthetic full system + SOC spoof", "diffusion", "mpc", True,
                           str(SYNTH_MODEL), True)
    synth_cache = ForecastCache()
    synth_rows, synth_wall = simulate(
        synth_ds, synth_start, synth_spec, synth_cache, EVENT_HOURS,
        injected_event=SYNTHETIC_SENSOR_DEMO,
    )
    synth_summary = summarize(synth_spec.label, synth_rows, synth_wall, synth_ds.dt_hours)
    synth_summary.update({"dataset": "synthetic only", "sensor_event": "soc_spoof at +24h for 12h"})
    write_csv(OUT / "synthetic_sensor_anomaly_hourly.csv", synth_rows)
    (OUT / "synthetic_sensor_anomaly_summary.json").write_text(json.dumps(synth_summary, indent=2) + "\n")
    total = time.perf_counter() - experiment_started
    run_meta = {
        "selected_event": event,
        "holdout_calibration": "uncalibrated; no Rye calibration artifact exists",
        "model_checkpoint": str(RYE_MODEL),
        "model_training": "existing Rye-trained checkpoint; no training performed",
        "runtime_experiment_wall_s": round(total, 3),
        "cache_entries": len(cache._items),
        "config": {"device": "cpu", "simulation_steps": EVENT_HOURS, "forecast_horizon": HORIZON,
                   "ensemble_samples": ENSEMBLE, "denoising_steps": DENOISE_STEPS,
                   "reduced_scenarios": REDUCED_SCENARIOS, "torch_inference_mode": "not applicable; NumPy DDPM"},
    }
    (OUT / "run_metadata.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    print("synthetic anomaly:", json.dumps(synth_summary, separators=(",", ":")), flush=True)
    print("run metadata:", json.dumps(run_meta, separators=(",", ":")), flush=True)
    print(f"saved results to {OUT}", flush=True)


if __name__ == "__main__":
    main()
