#!/usr/bin/env python3
"""Part C experiments: sensor faults and telemetry loss.

Every experiment injects one fault into an otherwise identical run and scores
the detector against the injection window, which is the ground truth.

    python scripts/eval_faults.py all --seeds 5            # E1-E6, rule stack, fast
    python scripts/eval_faults.py e2 --seeds 5             # one experiment
    python scripts/eval_faults.py e7 --e7-seeds 1          # closed loop, solves MILPs, slow

E1-E6 use the rule controller with the persistence forecaster: the estimator
only sees the battery power trajectory, so the controller does not change what
is being measured, and no MILP has to be solved.

Two faults that are not in events.CATALOG (soc_drift, soc_stuck) are registered
here at run time, and the estimator's battery model can be mis-set (--eps) to
emulate model mismatch.  Nothing in microgrid_cps/ is modified.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from microgrid_cps import events as ev  # noqa: E402
from microgrid_cps.config import Config  # noqa: E402
from microgrid_cps.data import synthesize  # noqa: E402
from microgrid_cps.simulator import Simulation, StackSpec  # noqa: E402

WARM = 24  # steps before the fault starts
POST = 48  # steps kept after the fault ends
GRACE = 6  # an alarm this soon after the fault ends still counts as a detection

# --------------------------------------------------------------------------- #
# extra fault models                                                           #
# --------------------------------------------------------------------------- #

ev.CATALOG.setdefault("soc_drift", (ev.CYBER, "SOC sensor drift", {"duration": 48, "rate_kwh": 1.0}))
ev.CATALOG.setdefault("soc_stuck", (ev.CYBER, "SOC sensor stuck", {"duration": 12}))


class FaultBook(ev.EventBook):
    """EventBook plus a slow SOC drift and a stuck SOC channel."""

    def apply_measurement(self, t, meas, capacity_kwh):
        meas = super().apply_measurement(t, meas, capacity_kwh)
        for e in self.active(t):
            if e.name == "soc_drift":
                offset = e.get("rate_kwh") * (t - e.start + 1)
                meas.soc_kwh = min(max(meas.soc_kwh + offset, 0.0), capacity_kwh)
                meas.tampered = True
            elif e.name == "soc_stuck":
                meas.soc_kwh = self._frozen.setdefault(f"soc@{e.start}", meas.soc_kwh)
                meas.tampered = True
        return meas


STACKS = {
    "rule": StackSpec("s", "rule", forecaster="persistence", controller="rule", safety_filter=False),
    "mpc+copula": StackSpec("s", "mpc-copula", forecaster="copula", safety_filter=False),
    "mpc+copula+safety": StackSpec("s", "mpc-copula-safe", forecaster="copula", safety_filter=True),
}

_DATA: dict[int, object] = {}


def make_sim(seed: int, stack: str = "rule", eps: float = 0.0) -> Simulation:
    cfg = Config()
    cfg.sim.seed = Config().sim.seed + seed
    if seed not in _DATA:
        _DATA[seed] = synthesize(cfg)
    sim = Simulation(cfg, dataset=_DATA[seed], specs=[STACKS[stack]])
    sim.events = FaultBook()
    if eps:  # the estimator believes a battery efficiency that is off by eps
        est_cfg = copy.deepcopy(cfg)
        est_cfg.battery.eta_discharge *= 1.0 + eps
        est_cfg.battery.eta_charge *= 1.0 + eps
        for stack_ in sim.stacks:
            stack_.estimator.cfg = est_cfg
    return sim


def hour_offset(sim: Simulation, hour: int) -> int:
    """Offset (>= WARM) at which the clock first reads ``hour``."""
    hour0 = int(sim.dataset.hour_of_year[sim.t + WARM] % 24)
    return WARM + (hour - hour0) % 24


def run(sim: Simulation, faults: list[tuple], steps: int) -> list[dict]:
    t0 = sim.t
    for name, offset, params in faults:
        sim.inject(name, at=t0 + offset, **params)
    rows = []
    for _ in range(steps):
        if sim.finished:
            break
        # estimate.soc_kwh and safety.required_kwh describe the START of the step,
        # but telemetry's true_soc_kwh is read after plant.step (END of the step).
        # Compare like with like: sample the true SOC before stepping.
        true_start = sim.stacks[0].plant.state.soc_kwh
        payload = sim.step()
        s = payload["stacks"]["s"]
        e, f, sf = s["estimate"], s["flows"], s["safety"]
        rows.append(
            {
                "t": payload["t"] - t0,
                "alarm": bool(e["alarm"]),
                "reason": e["reason"],
                "est": e["soc_kwh"],
                "true": round(true_start, 2),
                "true_end": e["true_soc_kwh"],
                "cusum": e["cusum"],
                "required": sf["required_kwh"],
                "battery_kw": f.get("battery_kw", 0.0),
                "unserved": f.get("unserved_kw", 0.0),
                "shed": f.get("shed_kw", 0.0),
                "fuel": f.get("fuel_l", 0.0),
                "mode": s["mode"],
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# scoring                                                                      #
# --------------------------------------------------------------------------- #


def rising(rows: list[dict]) -> int:
    edges, before = 0, False
    for r in rows:
        edges += int(r["alarm"] and not before)
        before = r["alarm"]
    return edges


def score(rows: list[dict], start: int, end: int) -> dict:
    alarm_at = [r["t"] for r in rows if r["alarm"] and start <= r["t"] < end + GRACE]
    detected = bool(alarm_at)
    recovery = None
    if detected:
        clear = [r["t"] for r in rows if r["t"] >= end and not r["alarm"]]
        recovery = clear[0] - end if clear else -1  # -1: still alarmed when the run ended
    window = [r for r in rows if start <= r["t"] < end + 24]
    during = [r for r in rows if start <= r["t"] < end]
    last = [r for r in rows if r["t"] == end - 1]
    in_fault = [t for t in alarm_at if t < end]
    return {
        "detected": int(detected),
        # detected while the fault is still active; an alarm only in the GRACE
        # window is usually the snap-back when a drifted/stuck sensor recovers
        "detected_in_fault": int(bool(in_fault)),
        "ttd_h": (alarm_at[0] - start) if detected else None,
        "recovery_h": recovery,
        "false_before": rising([r for r in rows if r["t"] < start]),
        "max_err_kwh": round(max((abs(r["est"] - r["true"]) for r in window), default=0.0), 2),
        "end_err_kwh": round(abs(last[0]["est"] - last[0]["true"]), 2) if last else None,
        "mean_abs_batt_kw": round(float(np.mean([abs(r["battery_kw"]) for r in during])), 2) if during else None,
        "hidden_violation_steps": sum(
            1 for r in rows if r["est"] - r["required"] >= 0 > r["true"] - r["required"]
        ),
        "min_true_margin_kwh": round(min(r["true"] - r["required"] for r in rows), 2),
        "unserved_kwh": round(sum(r["unserved"] for r in rows), 2),
        "shed_kwh": round(sum(r["shed"] for r in rows), 2),
        "fuel_l": round(sum(r["fuel"] for r in rows), 2),
        "reasons": "|".join(sorted({r["reason"] for r in rows if r["alarm"] and r["t"] >= start})),
    }


# --------------------------------------------------------------------------- #
# experiments                                                                  #
# --------------------------------------------------------------------------- #

CAPACITY = Config().battery.capacity_kwh


def e1(args) -> list[dict]:
    """False alarms with no sensor fault, under physical disturbances."""
    backgrounds = {
        "calm": [],
        "cloudy_72h": [("cloudy_spell", WARM, {"duration": 72, "forecast_known": True})],
        "genset_failure": [("diesel_failure", WARM, {"duration": 24})],
        "load_surge": [("load_surge", WARM, {"duration": 6})],
        "pv_ramp": [("pv_ramp", WARM, {"duration": 2, "severity": 0.7})],
    }
    out = []
    for name, faults in backgrounds.items():
        for seed in range(args.seeds):
            rows = run(make_sim(seed), faults, 24 * args.days)
            edges = rising(rows)
            out.append(
                {
                    "background": name,
                    "seed": seed,
                    "hours": len(rows),
                    "alarm_events": edges,
                    "alarm_hours": sum(r["alarm"] for r in rows),
                    "false_per_1000h": round(1000.0 * edges / max(len(rows), 1), 3),
                    "max_cusum": round(max(r["cusum"] for r in rows), 2),
                    "reasons": "|".join(sorted({r["reason"] for r in rows if r["alarm"]})),
                }
            )
    return out


def e2(args) -> list[dict]:
    """SOC step bias: how large must it be to be noticed?"""
    out, dur = [], 24
    for pct in (1, 2, 3, 4, 5, 6, 8, 10, 20, 35):
        for seed in range(args.seeds):
            fault = [("soc_spoof", WARM, {"duration": dur, "offset_frac": pct / 100})]
            rows = run(make_sim(seed), fault, WARM + dur + POST)
            out.append({"bias_pct": pct, "bias_kwh": pct * CAPACITY / 100, "seed": seed, **score(rows, WARM, WARM + dur)})
    return out


def e3(args) -> list[dict]:
    """Slow SOC drift: is there a rate below which it is never noticed?"""
    out, dur = [], 48
    for rate in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        for seed in range(args.seeds):
            fault = [("soc_drift", WARM, {"duration": dur, "rate_kwh": rate})]
            rows = run(make_sim(seed), fault, WARM + dur + POST)
            out.append({"rate_kwh_per_h": rate, "seed": seed, **score(rows, WARM, WARM + dur)})
    return out


def e4(args) -> list[dict]:
    """Stuck channels: SOC stuck at four times of day, PV stuck at every hour."""
    out, dur = [], 12
    for hour in (0, 6, 12, 18):
        for seed in range(args.seeds):
            sim = make_sim(seed)
            off = hour_offset(sim, hour)
            rows = run(sim, [("soc_stuck", off, {"duration": dur})], off + dur + POST)
            out.append({"fault": "soc_stuck", "start_hour": hour, "seed": seed, **score(rows, off, off + dur)})
    for hour in range(24):
        for seed in range(args.seeds):
            sim = make_sim(seed)
            off = hour_offset(sim, hour)
            rows = run(sim, [("pv_freeze", off, {"duration": dur})], off + dur + POST)
            out.append({"fault": "pv_freeze", "start_hour": hour, "seed": seed, **score(rows, off, off + dur)})
    return out


def e5(args) -> list[dict]:
    """Telemetry loss: how fast does dead reckoning drift, with and without model mismatch?"""
    out = []
    for eps in (0.0, 0.03, -0.03):
        for dur in (1, 2, 4, 8, 16, 24, 48):
            for seed in range(args.seeds):
                rows = run(make_sim(seed, eps=eps), [("comms_loss", WARM, {"duration": dur})], WARM + dur + POST)
                out.append({"kind": "outage", "eps": eps, "duration_h": dur, "loss_p": None, "seed": seed,
                            **score(rows, WARM, WARM + dur)})
        for p in (0.05, 0.10, 0.30):
            for seed in range(args.seeds):
                rng, span = np.random.default_rng(1000 + seed), 96
                faults = [("comms_loss", WARM + k, {"duration": 1}) for k in range(span) if rng.random() < p]
                rows = run(make_sim(seed, eps=eps), faults, WARM + span + POST)
                out.append({"kind": "packet_loss", "eps": eps, "duration_h": span, "loss_p": p, "seed": seed,
                            **score(rows, WARM, WARM + span)})
    return out


def e6(args) -> list[dict]:
    """Recovery: once the sensor is healthy again, is it trusted again?"""
    out, dur, tail = [], 6, 240
    for frac in (0.10, 0.35):
        for seed in range(args.seeds):
            rows = run(make_sim(seed), [("soc_spoof", WARM, {"duration": dur, "offset_frac": frac})], WARM + dur + tail)
            after = [r for r in rows if r["t"] >= WARM + dur]
            out.append({"bias_pct": int(frac * 100), "seed": seed, "cusum_at_end_of_fault": after[0]["cusum"] if after else None,
                        "alarm_hours_after_fault": sum(r["alarm"] for r in after), **score(rows, WARM, WARM + dur)})
    return out


def e7(args) -> list[dict]:
    """Closed loop: which undetected or degraded faults cost lost load?"""
    faults = {
        "none": (lambda sim: [], 0.0),
        "soc_bias_4pct": (lambda sim: [("soc_spoof", WARM, {"duration": 72, "offset_frac": 0.04})], 0.0),
        "soc_drift_1kwh": (lambda sim: [("soc_drift", WARM, {"duration": 72, "rate_kwh": 1.0})], 0.0),
        "soc_stuck_12h": (lambda sim: [("soc_stuck", WARM, {"duration": 12})], 0.0),
        "pv_freeze_10h": (lambda sim: [("pv_freeze", hour_offset(sim, 10), {"duration": 12})], 0.0),
        "comms_24h_eps3": (lambda sim: [("comms_loss", WARM, {"duration": 24})], 0.03),
    }
    backgrounds = {"calm": [], "cloudy": [("cloudy_spell", 12, {"duration": 72, "forecast_known": True})]}
    steps, out = 96, []
    for bg, bg_events in backgrounds.items():
        for stack in STACKS:
            for seed in range(args.e7_seeds):
                for name, (build, eps) in faults.items():
                    print(f"  e7 {bg:6s} {stack:18s} seed={seed} {name}", flush=True)
                    sim = make_sim(seed, stack=stack, eps=eps)
                    fault = build(sim)
                    rows = run(sim, bg_events + fault, steps)
                    start = fault[0][1] if fault else WARM
                    end = start + (fault[0][2]["duration"] if fault else 0)
                    out.append({"background": bg, "stack": stack, "seed": seed, "fault": name, **score(rows, start, end)})
    base = {(r["background"], r["stack"], r["seed"]): r for r in out if r["fault"] == "none"}
    for r in out:
        b = base[(r["background"], r["stack"], r["seed"])]
        for k in ("unserved_kwh", "shed_kwh", "fuel_l"):
            r[f"d_{k}"] = round(r[k] - b[k], 2)
    return out


EXPERIMENTS = {
    "e1": (e1, ["background"], ["false_per_1000h", "alarm_hours", "max_cusum"]),
    "e2": (e2, ["bias_pct"], ["detected", "detected_in_fault", "ttd_h", "max_err_kwh", "end_err_kwh", "false_before"]),
    "e3": (e3, ["rate_kwh_per_h"], ["detected", "detected_in_fault", "ttd_h", "max_err_kwh", "end_err_kwh"]),
    "e4": (e4, ["fault", "start_hour"], ["detected", "ttd_h", "max_err_kwh", "mean_abs_batt_kw"]),
    "e5": (e5, ["kind", "eps", "duration_h", "loss_p"], ["max_err_kwh", "end_err_kwh"]),
    "e6": (e6, ["bias_pct"], ["detected", "recovery_h", "cusum_at_end_of_fault", "alarm_hours_after_fault"]),
    "e7": (e7, ["background", "stack", "fault"],
           ["d_unserved_kwh", "d_shed_kwh", "d_fuel_l", "hidden_violation_steps", "min_true_margin_kwh", "detected"]),
}


def summarise(rows: list[dict], keys: list[str], cols: list[str]) -> None:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    print("  " + " | ".join(keys + [f"mean {c}" for c in cols] + ["n"]))
    for g, rs in groups.items():
        cells = [str(v) for v in g]
        for c in cols:
            xs = [r[c] for r in rs if isinstance(r.get(c), (int, float))]
            cells.append(f"{np.mean(xs):.2f}" if xs else "-")
        print("  " + " | ".join(cells + [str(len(rs))]))


def write_csv(rows: list[dict], path: Path) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=[*EXPERIMENTS, "all"], help="'all' runs e1-e6; run e7 on its own")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--e7-seeds", type=int, default=1)
    parser.add_argument("--days", type=int, default=14, help="length of each E1 run")
    parser.add_argument("--out", type=Path, default=Path("results/faults"))
    args = parser.parse_args()

    names = ["e1", "e2", "e3", "e4", "e5", "e6"] if args.which == "all" else [args.which]
    for name in names:
        fn, keys, cols = EXPERIMENTS[name]
        print(f"\n== {name}: {fn.__doc__}", flush=True)
        rows = fn(args)
        write_csv(rows, args.out / f"{name}.csv")
        summarise(rows, keys, cols)
        print(f"  -> {args.out / f'{name}.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
