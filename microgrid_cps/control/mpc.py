"""Scenario-based stochastic MPC (a mixed-integer linear program).

One program is solved per step over all scenarios at once:

* the genset commitment ``u[t]`` is a **shared** binary - the operator cannot
  pick a different schedule per scenario;
* the first-step continuous decisions are tied across scenarios
  (non-anticipativity) - at ``t = 0`` the future is still unknown;
* later steps are scenario-specific recourse, which is what lets the optimiser
  value flexibility instead of planning for the mean.

Everything is solved with ``scipy.optimize.milp`` (HiGHS), so the only
dependency is SciPy.  The problem is tiny (~1k variables, ~50 binaries) and
solves in a few milliseconds.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ..config import Config
from ..forecast import Scenarios
from ..plant import Action, PlantView

INF = np.inf


class _Model:
    """Thin MILP builder: declare variables, add rows, solve."""

    def __init__(self):
        self.cost: list[float] = []
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.integer: list[int] = []
        self._rows: list[int] = []
        self._cols: list[int] = []
        self._vals: list[float] = []
        self._lo: list[float] = []
        self._hi: list[float] = []

    def add(self, shape, cost=0.0, lb=0.0, ub=INF, integer=False) -> np.ndarray:
        shape = (shape,) if isinstance(shape, int) else shape
        start, n = len(self.cost), int(np.prod(shape))
        self.cost.extend(np.broadcast_to(cost, shape).ravel().tolist())
        self.lb.extend(np.broadcast_to(lb, shape).ravel().tolist())
        self.ub.extend(np.broadcast_to(ub, shape).ravel().tolist())
        self.integer.extend([int(integer)] * n)
        return np.arange(start, start + n).reshape(shape)

    def row(self, terms, lo=-INF, hi=INF) -> None:
        index = len(self._lo)
        for col, value in terms:
            self._rows.append(index)
            self._cols.append(int(col))
            self._vals.append(float(value))
        self._lo.append(lo)
        self._hi.append(hi)

    def solve(self, time_limit: float = 1.0, gap: float = 0.01) -> np.ndarray | None:
        """Solve to a 1% gap.

        A tighter gap buys nothing here - the scenario ensemble itself is a far
        bigger approximation - and an incumbent found before the time limit is
        accepted, so the control loop keeps its cadence under load.
        """
        matrix = coo_matrix(
            (self._vals, (self._rows, self._cols)), shape=(len(self._lo), len(self.cost))
        )
        result = milp(
            c=np.array(self.cost),
            constraints=LinearConstraint(matrix, self._lo, self._hi),
            integrality=np.array(self.integer),
            bounds=Bounds(np.array(self.lb), np.array(self.ub)),
            options={"time_limit": time_limit, "mip_rel_gap": gap},
        )
        self.status = int(result.status)
        return result.x if result.x is not None else None


class StochasticMPC:
    name = "mpc"

    def __init__(self, cfg: Config, fallback=None):
        self.cfg = cfg
        self.fallback = fallback  # used if the solver fails; keeps the loop alive
        self.last_plan: dict | None = None

    def decide(self, view: PlantView, scenarios: Scenarios, backup: np.ndarray) -> Action:
        cfg = self.cfg
        dt, bat, dsl, cost = cfg.sim.dt_hours, cfg.battery, cfg.diesel, cfg.cost
        S, H = scenarios.n, scenarios.horizon
        weight = 1.0 / S
        capacity = bat.capacity_kwh

        available = scenarios.renewable
        load = scenarios.load
        sheddable = load * (1.0 - cfg.site.critical_load_frac)
        ready = self._readiness(view, H)
        reserve_target = backup.copy()
        reserve_target[-1] = max(reserve_target[-1], cfg.control.terminal_soc * capacity)

        m = _Model()
        u = m.add(H, cost=cost.fuel_per_litre * dsl.fuel_noload_l_per_h * dt, ub=1.0, integer=True)
        y = m.add(H, cost=cost.startup, ub=1.0)
        discharge = m.add((S, H), cost=weight * dt * cost.cycle_per_kwh, ub=bat.power_kw)
        charge = m.add((S, H), cost=weight * dt * cost.cycle_per_kwh, ub=bat.power_kw)
        genset = m.add((S, H), cost=weight * dt * cost.fuel_per_litre * dsl.fuel_marginal_l_per_kwh)
        shed = m.add((S, H), cost=weight * dt * cost.unserved_per_kwh, ub=sheddable)
        unserved = m.add((S, H), cost=weight * dt * cost.unserved_per_kwh * 2.0)
        energy = m.add((S, H), lb=bat.soc_min * capacity, ub=bat.soc_max * capacity)
        spill = m.add((S, H), cost=weight * dt * cost.curtail_per_kwh, ub=available)
        shortfall = m.add((S, H), cost=weight * cost.reserve_shortfall_per_kwh)

        for t in range(cfg.control.commitment_steps, H):
            m.integer[u[t]] = 0  # only the near-term commitment is implemented
        if not view.diesel_available:
            for t in range(H):
                m.ub[u[t]] = 0.0
        forced_on = max(dsl.min_up_steps - view.diesel_committed_steps, 0) if view.diesel_on else 0
        for t in range(min(forced_on, H)):
            m.lb[u[t]] = 1.0

        for t in range(H):
            # commitment logic
            previous = u[t - 1] if t else None
            m.row([(u[t], 1.0), (y[t], -1.0)] + ([(previous, -1.0)] if t else []),
                  hi=0.0 if t else float(view.diesel_on))
            if t + dsl.min_up_steps <= H:  # stay up once started
                m.row([(u[k], 1.0) for k in range(t, t + dsl.min_up_steps)] + [(y[t], -dsl.min_up_steps)], lo=0.0)

            max_kw = dsl.power_kw if ready[t] else 0.0
            min_kw = dsl.min_load_frac * dsl.power_kw if ready[t] else 0.0
            for s in range(S):
                m.row([(genset[s, t], 1.0), (u[t], -max_kw)], hi=0.0)
                m.row([(genset[s, t], 1.0), (u[t], -min_kw)], lo=0.0)

                # power balance
                m.row(
                    [
                        (spill[s, t], -1.0),
                        (genset[s, t], 1.0),
                        (discharge[s, t], 1.0),
                        (charge[s, t], -1.0),
                        (shed[s, t], 1.0),
                        (unserved[s, t], 1.0),
                    ],
                    lo=load[s, t] - available[s, t],
                    hi=load[s, t] - available[s, t],
                )

                # stored energy
                terms = [
                    (energy[s, t], 1.0),
                    (charge[s, t], -dt * bat.eta_charge),
                    (discharge[s, t], dt / bat.eta_discharge),
                ]
                if t:
                    terms.append((energy[s, t - 1], -1.0))
                    m.row(terms, lo=0.0, hi=0.0)
                else:
                    m.row(terms, lo=view.soc_kwh, hi=view.soc_kwh)

                # soft reserve: shortfall >= required - stored
                m.row([(shortfall[s, t], 1.0), (energy[s, t], 1.0)], lo=reserve_target[t])

        # Fuel rationing: resupply is days away, so the horizon may consume only
        # its share of the tank.  This is the constraint that makes a *forecast*
        # worth having - without it the genset can always bail the island out.
        budget = view.fuel_litres * min(H * dt / cfg.control.fuel_reserve_hours, 1.0)
        for s in range(S):
            m.row(
                [(u[t], dsl.fuel_noload_l_per_h * dt) for t in range(H)]
                + [(genset[s, t], dsl.fuel_marginal_l_per_kwh * dt) for t in range(H)],
                hi=budget,
            )

        # Non-anticipativity: the *decisions* implemented at t = 0 cannot depend
        # on which scenario turns out to be true.  Curtailment and unserved
        # energy are consequences, not decisions, so they stay free per
        # scenario - tying them would make the program infeasible whenever the
        # scenarios disagree about the current net power.
        for s in range(1, S):
            for block in (discharge, charge, genset, shed):
                m.row([(block[s, 0], 1.0), (block[0, 0], -1.0)], lo=0.0, hi=0.0)

        x = m.solve()
        if x is None:
            self.last_plan = {"status": "infeasible"}
            return self.fallback.decide(view, scenarios, backup) if self.fallback else Action()

        self.last_plan = {
            "status": "ok",
            "soc_kwh": (x[energy].mean(axis=0)).tolist(),
            "diesel_on": (x[u] > 0.5).astype(int).tolist(),
            "expected_unserved_kwh": float(x[unserved].mean(axis=0).sum() * dt),
            "reserve_shortfall_kwh": float(x[shortfall].mean(axis=0).max()),
        }
        return Action(
            battery_kw=float(x[discharge[0, 0]] - x[charge[0, 0]]),
            diesel_on=bool(x[u[0]] > 0.5),
            diesel_kw=float(x[genset[0, 0]]),
            shed_kw=float(x[shed[0, 0]]),
        )

    def _readiness(self, view: PlantView, horizon: int) -> np.ndarray:
        """Steps at which the genset could actually deliver power.

        Slightly optimistic at the first startable step (it assumes the
        commitment was made early enough); the plant enforces the true delay and
        the safety filter covers the gap, so the optimism cannot hurt safety.
        """
        delay = self.cfg.diesel.start_delay_steps
        offset = view.start_countdown if view.diesel_on else delay
        return np.arange(horizon) >= offset
