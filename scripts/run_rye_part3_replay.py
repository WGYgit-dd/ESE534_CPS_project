"""Run the fixed Rye event with the Part 3 tight margin and render its replay."""
import json
import argparse
from dataclasses import replace

from run_rye_closed_loop import (
    Config, EVENT_HOURS, ForecastCache, METHODS, OUT, json_default, load_rye, simulate, summarize, write_csv,
    SYNTHETIC_SENSOR_DEMO, SYNTH_MODEL, synthesize,
)


def main():
    from render_rye_replay_videos import RYE_LOG, SENSOR_LOG, SHOWCASE, render_full_video

    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-sensor-demo", action="store_true")
    synthetic = parser.parse_args().synthetic_sensor_demo
    window = 24
    key = RYE_LOG
    spec = replace(dict(METHODS)["mpc_diffusion_safety"], label=SHOWCASE[key][0])
    if synthetic:
        cfg = Config()
        event = {"dataset": "synthetic", "start_index": cfg.sim.start_index}
        dataset = synthesize(cfg)
        key = SENSOR_LOG
        spec = replace(spec, model_path=str(SYNTH_MODEL), label=SHOWCASE[key][0])
    else:
        event = json.loads((OUT / "selected_event.json").read_text())
        dataset = load_rye(Config())
    rows, runtime = simulate(dataset, event["start_index"], spec, ForecastCache(), EVENT_HOURS,
                             injected_event=SYNTHETIC_SENSOR_DEMO if synthetic else None,
                             tight_margin_window=window)
    for row in rows:
        row.update(method_key=key, calibration="uncalibrated")
        if row["forecast_method"] != "diffusion" or json.loads(row["safety_json"])["attack_margin_kwh"] <= 0:
            raise RuntimeError("Missing Diffusion forecast or Part 3 reserve in replay")
    write_csv(OUT / f"{key}_hourly.csv", rows)
    summary = summarize(spec.label, rows, runtime, dataset.dt_hours)
    summary.update(part3_window_hours=window, part3_delta_kwh=json.loads(rows[0]["safety_json"])["attack_margin_kwh"],
                   min_part3_true_physical_pre_kwh=min(r["part3_true_physical_pre_kwh"] for r in rows),
                   part3_hidden_violation_hours=sum(r["part3_hidden_violation"] for r in rows),
                   calibration="uncalibrated", dataset=event["dataset"], checkpoint=spec.model_path,
                   injected_event=SYNTHETIC_SENSOR_DEMO[0] if synthetic else None)
    (OUT / f"{key}_summary.json").write_text(json.dumps(summary, indent=2, default=json_default) + "\n")
    print("72 hourly decisions saved", flush=True)
    render_full_video(key, spec.label, event)


if __name__ == "__main__":
    main()
