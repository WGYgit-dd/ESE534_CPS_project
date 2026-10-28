#!/usr/bin/env python3
"""Repeatable batch experiments - the numbers that go in the report.

The dashboard is for showing behaviour; this is for measuring it.  Every
(scenario, stack, seed) combination is run on identical exogenous data, so the
only difference between rows is the computation under test.

    python scripts/run_experiments.py --steps 96 --seeds 3 --out results.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps.config import Config
from microgrid_cps.simulator import Simulation, StackSpec

#: name -> list of (event, offset from the start of the window, parameters)
SCENARIOS: dict[str, list[tuple]] = {
    "calm": [],
    "cloudy_forecast": [("cloudy_spell", 12, {"duration": 72, "forecast_known": True})],
    "cloudy_surprise": [("cloudy_spell", 12, {"duration": 72, "forecast_known": False})],
    "pv_ramp": [("pv_ramp", 30, {"duration": 2, "severity": 0.7})],
    "genset_failure": [
        ("cloudy_spell", 12, {"duration": 72, "forecast_known": True}),
        ("diesel_failure", 24, {"duration": 24}),
    ],
    "soc_attack": [("soc_spoof", 20, {"duration": 12, "offset_frac": 0.35})],
    "forecast_outage": [
        ("cloudy_spell", 12, {"duration": 72, "forecast_known": True}),
        ("forecast_outage", 12, {"duration": 36}),
    ],
    "comms_loss": [("comms_loss", 20, {"duration": 8})],
}

STACKS: dict[str, StackSpec] = {
    "rule": StackSpec("s", "rule", forecaster="persistence", controller="rule", safety_filter=False),
    "mpc+persistence": StackSpec("s", "mpc-persistence", forecaster="persistence", safety_filter=False),
    "mpc+quantile": StackSpec("s", "mpc-quantile", forecaster="quantile", safety_filter=False),
    "mpc+copula": StackSpec("s", "mpc-copula", forecaster="copula", safety_filter=False),
    "mpc+copula+safety": StackSpec("s", "mpc-copula-safe", forecaster="copula", safety_filter=True),
    "mpc+diffusion+safety": StackSpec("s", "mpc-diffusion-safe", forecaster="diffusion", safety_filter=True),
}

FIELDS = [
    "unserved_kwh", "shed_kwh", "fuel_left_l", "diesel_hours",
    "min_soc_frac", "interventions", "alarm_steps",
]


def run_one(scenario: str, stack: str, seed: int, steps: int) -> dict:
    cfg = Config()
    cfg.sim.seed = seed
    simulation = Simulation(cfg, specs=[STACKS[stack]])
    for name, offset, params in SCENARIOS[scenario]:
        simulation.inject(name, at=simulation.t + offset, **params)
    result = simulation.run(steps)
    kpis = result["s"]
    violated = [k for k, v in result["stl"]["s"].items() if not v["satisfied"]]
    return {
        "scenario": scenario,
        "stack": stack,
        "seed": seed,
        **{k: kpis[k] for k in FIELDS},
        "stl_violated": "|".join(violated),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    parser.add_argument("--stacks", nargs="*", default=list(STACKS))
    parser.add_argument("--out", type=Path, default=Path("results.csv"))
    args = parser.parse_args()

    rows, started = [], time.time()
    combos = list(itertools.product(args.scenarios, args.stacks, range(args.seeds)))
    for i, (scenario, stack, seed) in enumerate(combos, 1):
        print(f"[{i:3d}/{len(combos)}] {scenario:18s} {stack:22s} seed={seed}", flush=True)
        rows.append(run_one(scenario, stack, Config().sim.seed + seed, args.steps))

    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {args.out} ({len(rows)} rows, {time.time() - started:.0f}s)\n")
    summarise(rows, args.scenarios, args.stacks)


def summarise(rows: list[dict], scenarios: list[str], stacks: list[str]) -> None:
    """Mean unserved energy per (scenario, stack) - the headline table."""
    print(f"{'unserved kWh':<18}" + "".join(f"{s:>22}" for s in stacks))
    for scenario in scenarios:
        line = f"{scenario:<18}"
        for stack in stacks:
            values = [r["unserved_kwh"] for r in rows if r["scenario"] == scenario and r["stack"] == stack]
            line += f"{(sum(values) / len(values) if values else float('nan')):>22.1f}"
        print(line)


if __name__ == "__main__":
    main()
