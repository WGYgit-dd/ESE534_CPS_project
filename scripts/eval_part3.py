#!/usr/bin/env python3
"""Part 3 experiments: a safety margin that covers what the detector cannot see.

The safety filter enforces h = E_hat - E_backup >= 0 on the *estimate*.  A
sensor attack that stays below the CUSUM threshold leaves an estimation error
e = E_hat - E the controller never learns about, so the true margin can be
negative while the filter is satisfied.  Part 3 tightens the constraint to

    E_hat - E_backup >= delta_attack(N) = K (delta N + tau) + 3 sigma

(``control.attack_margin = "tight"``; see safety.undetectable_error_kwh) and
checks that the TRUE margin E - E_backup stays >= 0.

    python scripts/eval_part3.py p1 --seeds 5   # bound vs attacks, rule stack, fast
    python scripts/eval_part3.py p2             # closed loop, MILP, slow
    python scripts/eval_part3.py p3             # margin size vs cost
    python scripts/eval_part3.py p4             # attack longer than N_max

Attacks (all inflate the reported SOC, the dangerous direction):

* soc_ramp    - open loop: a jump, then a constant rate.  With jump 0 and
                rate delta it is the "inject delta per step" attack of the
                team plan; with rate below K delta it is stealthy.
* soc_optimal - adaptive worst case: reads the estimator and reports exactly
                the value that leaves the upper CUSUM at tau - slack.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_faults as ef  # noqa: E402  (also registers soc_drift / soc_stuck)
from microgrid_cps import events as ev  # noqa: E402
from microgrid_cps.config import Config  # noqa: E402
from microgrid_cps.control.safety import steady_state_gain, undetectable_error_kwh  # noqa: E402
from microgrid_cps.data import synthesize  # noqa: E402
from microgrid_cps.simulator import Simulation  # noqa: E402

WARM = ef.WARM
CFG0 = Config()
GAIN, P_POST = steady_state_gain(CFG0)
DELTA, TAU = CFG0.detector.cusum_drift_kwh, CFG0.detector.cusum_threshold
STEALTH_RATE = GAIN * DELTA  # ~1.24 kWh/h: slowest drift the CUSUM can never see

ev.CATALOG.setdefault("soc_ramp", (ev.CYBER, "SOC jump + ramp", {"duration": 24, "jump_kwh": 0.0, "rate_kwh": DELTA}))
ev.CATALOG.setdefault("soc_optimal", (ev.CYBER, "SOC worst-case stealthy", {"duration": 24, "slack_kwh": 1.0}))


class AttackBook(ef.FaultBook):
    """FaultBook plus the two Part 3 attacks.  ``estimator`` is set by make_sim."""

    estimator = None

    def apply_measurement(self, t, meas, capacity_kwh):
        meas = super().apply_measurement(t, meas, capacity_kwh)
        for e in self.active(t):
            if e.name == "soc_ramp":
                offset = e.get("jump_kwh") + e.get("rate_kwh") * (t - e.start + 1)
                meas.soc_kwh = min(max(meas.soc_kwh + offset, 0.0), capacity_kwh)
                meas.tampered = True
            elif e.name == "soc_optimal":
                meas.soc_kwh = self._optimal(meas, e.get("slack_kwh"), capacity_kwh)
                meas.tampered = True
        return meas

    def _optimal(self, meas, slack: float, capacity_kwh: float) -> float:
        """Report the SOC that puts the upper CUSUM exactly at tau - slack."""
        est = self.estimator
        b, d, dt = est.cfg.battery, est.cfg.detector, est.dt
        power = meas.battery_kw
        step = -power * dt / b.eta_discharge if power >= 0 else -power * dt * b.eta_charge
        predicted = min(max(est.soc_kwh + step, 0.0), b.capacity_kwh)
        nu = max(d.cusum_threshold - slack - est.cusum_hi + d.cusum_drift_kwh, 0.0)
        return min(predicted + nu, capacity_kwh)


_DATA: dict[int, object] = {}


def make_sim(seed: int, stack: str = "rule", margin: str = "none", window: int = 24) -> Simulation:
    cfg = Config()
    cfg.sim.seed = CFG0.sim.seed + seed
    cfg.control.attack_margin = margin
    cfg.control.attack_window_steps = window
    if seed not in _DATA:
        _DATA[seed] = synthesize(cfg)
    sim = Simulation(cfg, dataset=_DATA[seed], specs=[ef.STACKS[stack]])
    sim.events = AttackBook()
    sim.events.estimator = sim.stacks[0].estimator
    return sim


def run(sim: Simulation, events: list[tuple], steps: int) -> list[dict]:
    rows = ef.run(sim, events, steps)
    # ef.run drops the attack margin; it is constant per run, so add it back
    delta = undetectable_error_kwh(sim.cfg)
    for r in rows:
        r["delta"] = delta
    return rows


def score(rows: list[dict], start: int, end: int) -> dict:
    """Detector scoring from eval_faults plus Part 3 safety metrics.

    true_h   = E(true) - E_backup                 must stay >= 0
    belief_h = E_hat - E_backup - delta_attack    what the filter enforces
    """
    s = ef.score(rows, start, end)
    attack = [r for r in rows if start <= r["t"] < end]
    true_h = [r["true"] - r["required"] for r in rows]
    belief_h = [r["est"] - r["required"] - r["delta"] for r in rows]
    s.update(
        {
            "delta_kwh": round(rows[0]["delta"], 2) if rows else 0.0,
            "max_overestimate_kwh": round(max((r["est"] - r["true"] for r in attack), default=0.0), 2),
            "min_true_h_kwh": round(float(min(true_h)), 2),
            "true_violation_steps": int(sum(h < 0 for h in true_h)),
            "hidden_violation_steps": int(sum(b >= 0 > h for b, h in zip(belief_h, true_h))),
            "min_true_soc_frac": round(min(r["true"] for r in rows) / CFG0.battery.capacity_kwh, 3),
            "diesel_hours": int(sum(r["fuel"] > 0 for r in rows)),
        }
    )
    return s


def attacks(duration: int) -> dict[str, list[tuple]]:
    return {
        "none": [],
        "bias_4pct": [("soc_spoof", WARM, {"duration": duration, "offset_frac": 0.04})],
        "ramp_delta": [("soc_ramp", WARM, {"duration": duration, "jump_kwh": 0.0, "rate_kwh": DELTA})],
        "stealth_ramp": [("soc_ramp", WARM, {"duration": duration, "jump_kwh": 10.0, "rate_kwh": 0.95 * STEALTH_RATE})],
        "optimal": [("soc_optimal", WARM, {"duration": duration, "slack_kwh": 1.0})],
    }


BACKGROUNDS = {"calm": [], "cloudy": [("cloudy_spell", 12, {"duration": 72, "forecast_known": True})]}


# --------------------------------------------------------------------------- #
# experiments                                                                  #
# --------------------------------------------------------------------------- #


def p1(args) -> list[dict]:
    """Open loop: does any attack beat K(delta N + tau), and which are caught?"""
    out = []
    for n in (6, 12, 24, 48):
        bound = undetectable_error_kwh(CFG0, n, "tight")
        for name, ev_list in attacks(n).items():
            if name == "none":
                continue
            for seed in range(args.seeds):
                rows = run(make_sim(seed), ev_list, WARM + n + 6)
                s = score(rows, WARM, WARM + n)
                out.append({"N": n, "attack": name, "seed": seed, "bound_tight": round(bound, 1),
                            "bound_naive": undetectable_error_kwh(CFG0, n, "naive"), **s})
    return out


def _closed(bg: str, margin: str, window: int, name: str, ev_list: list, seed: int, steps: int, end: int) -> dict:
    print(f"  {bg:6s} margin={margin:5s} N={window:2d} seed={seed} {name}", flush=True)
    sim = make_sim(seed, stack="mpc+copula+safety", margin=margin, window=window)
    rows = run(sim, BACKGROUNDS[bg] + ev_list, steps)
    return {"background": bg, "margin": margin, "N_max": window, "attack": name, "seed": seed,
            **score(rows, WARM, end)}


def _deltas(out: list[dict], keys: tuple) -> list[dict]:
    base = {tuple(r[k] for k in keys): r for r in out if r["attack"] == "none"}
    for r in out:
        b = base.get(tuple(r[k] for k in keys))
        if b:
            for k in ("unserved_kwh", "shed_kwh", "fuel_l"):
                r[f"d_{k}"] = round(r[k] - b[k], 2)
    return out


def p2(args) -> list[dict]:
    """Closed loop: does the tightened margin keep the TRUE h >= 0?"""
    dur, out = 24, []
    for bg in BACKGROUNDS:
        for margin in ("none", "tight", "naive"):
            for seed in range(args.seeds):
                for name, ev_list in attacks(dur).items():
                    out.append(_closed(bg, margin, 24, name, ev_list, seed, WARM + dur + 24, WARM + dur))
    return _deltas(out, ("background", "margin", "seed"))


def p3(args) -> list[dict]:
    """Price of the margin: fuel and diesel hours vs N_max, with and without attack."""
    dur, out = 24, []
    atk = attacks(dur)
    for bg in BACKGROUNDS:
        for window in (6, 12, 24, 48):
            for seed in range(args.seeds):
                for name in ("none", "optimal"):
                    out.append(_closed(bg, "tight", window, name, atk[name], seed, WARM + dur + 24, WARM + dur))
    return _deltas(out, ("background", "N_max", "seed"))


def p4(args) -> list[dict]:
    """Outside the assumption: an optimal attack that lasts longer than N_max = 24."""
    out = []
    for bg in BACKGROUNDS:
        for dur in (24, 48, 72):
            for seed in range(args.seeds):
                ev_list = [("soc_optimal", WARM, {"duration": dur, "slack_kwh": 1.0})]
                r = _closed(bg, "tight", 24, f"optimal_{dur}h", ev_list, seed, WARM + dur + 12, WARM + dur)
                r["attack_h"] = dur
                out.append(r)
    return out


EXPERIMENTS = {
    "p1": (p1, ["N", "attack"], ["bound_tight", "max_overestimate_kwh", "detected_in_fault", "ttd_h"]),
    "p2": (p2, ["background", "margin", "attack"],
           ["min_true_h_kwh", "true_violation_steps", "hidden_violation_steps", "detected_in_fault",
            "max_overestimate_kwh", "d_unserved_kwh", "d_shed_kwh", "d_fuel_l"]),
    "p3": (p3, ["background", "N_max", "attack"],
           ["delta_kwh", "min_true_h_kwh", "true_violation_steps", "fuel_l", "diesel_hours", "unserved_kwh", "shed_kwh"]),
    "p4": (p4, ["background", "attack_h"],
           ["delta_kwh", "max_overestimate_kwh", "min_true_h_kwh", "true_violation_steps", "hidden_violation_steps"]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/part3"))
    args = parser.parse_args()
    print(f"K = {GAIN:.3f}, sigma = {np.sqrt(P_POST):.2f} kWh, stealthy rate K*delta = {STEALTH_RATE:.2f} kWh/h")
    for name in (list(EXPERIMENTS) if args.which == "all" else [args.which]):
        fn, keys, cols = EXPERIMENTS[name]
        print(f"\n== {name}: {fn.__doc__}", flush=True)
        rows = fn(args)
        ef.write_csv(rows, args.out / f"{name}.csv")
        ef.summarise(rows, keys, cols)
        print(f"  -> {args.out / f'{name}.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
