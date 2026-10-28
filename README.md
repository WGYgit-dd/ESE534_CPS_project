# Islanded Microgrid as a Cyber-Physical System

An energy-management system (EMS) for a remote, PV-dominated microgrid that has
no connection to a main grid, together with a digital-twin console for watching
it cope with things going wrong.

**The question the project asks.** When generation is uncertain, equipment
fails, and the telemetry itself can be wrong, can the system be made to keep the
critical load alive *with a stated guarantee* — and what is a better forecast
actually worth, measured in kWh of lost load rather than in forecast error?

```
          disturbances                                   ┌─ physical: clouds, failures, demand surge
                │                                        └─ cyber: spoofed SOC, frozen sensor, dead link
                ▼
   ┌─────────┐   ┌─────────┐   ┌───────────┐   ┌──────────┐   ┌────────┐   ┌───────┐
   │  plant  │──▶│ sensors │──▶│ estimator │──▶│ forecast │──▶│  MPC   │──▶│safety │──┐
   │ battery │   │ noise,  │   │ Kalman +  │   │ scenario │   │ MILP,  │   │filter │  │
   │ genset  │   │ attacks │   │  CUSUM    │   │ ensemble │   │ 24 h   │   │ (CBF) │  │
   └─────────┘   └─────────┘   └───────────┘   └──────────┘   └────────┘   └───────┘  │
        ▲                                                                              │
        └──────────────────────────────────────────────────────────────────────────────┘
                                   STL monitor watches the whole loop
```

---

## 1. Why this is a CPS project and not a power-systems project

The scheduling problem alone (predict generation, dispatch a battery and a
genset) is control plus optimisation. What makes it cyber-physical is that the
*computation and the communication are part of the plant*:

| CPS concern | Where it appears here |
| --- | --- |
| Physical dynamics | stored energy, genset start delay and minimum up-time, fuel stock |
| Uncertainty | scenario forecasts of PV, wind and load over 24 h |
| Imperfect sensing | noise, frozen channels, false data injection on the SOC |
| Timing | a genset commanded now cannot deliver this step; the MPC must solve inside one step |
| Safety | a control-barrier condition on the energy reserve, enforced after the optimiser |
| Security | the detector decides whether to believe the SOC sensor at all |
| Verification | STL specifications evaluated online, with robustness, not just pass/fail |
| Degraded operation | modes for lost telemetry and lost weather feed |

The honest one-liner: *everything the controller knows arrives through channels
that can be wrong, and the physics does not wait.*

---

## 2. Quick start

```bash
pip install -r requirements.txt

python -m microgrid_cps.server          # open http://127.0.0.1:8000
```

The dataset is generated on the fly, so there is nothing to download. Optional,
and worth doing once (≈40 s, no GPU, no PyTorch):

```bash
python scripts/train_diffusion.py --epochs 200      # writes data/diffusion.npz
```

Then pick `diffusion` in the console's *Studied stack* panel.

Batch experiments for the report:

```bash
python scripts/run_experiments.py --steps 96 --seeds 3 --out results.csv
```

---

## 3. What the console shows

Two complete stacks run side by side on *identical* weather and *identical*
injected events, so any difference is caused by the computation alone:

* **baseline** — SOC-threshold rules, persistence forecast, no safety filter.
  This is what most remote microgrids actually run today.
* **CPS stack** — scenario forecaster → stochastic MPC → safety filter, with the
  estimator and the STL monitor in the loop.

Controls worth demonstrating:

| Button | What it exercises |
| --- | --- |
| *Multi-day overcast* | the headline event: PV collapses for days, fuel is finite |
| *Cloud edge / fast PV ramp* | an unforecast step change, so only feedback can help |
| *Genset unavailable* | removes the fallback; graceful degradation or blackout |
| *False data injection on SOC* | the controller is told the battery is fuller than it is |
| *PV sensor stuck* | caught by the clear-sky plausibility check, not by the Kalman filter |
| *Weather forecast lost* | the stack drops to a degraded, more conservative mode |
| *Telemetry link down* | the estimator coasts on the model instead of accusing the sensor |

The overcast event has a `forecast_known` flag (default on). Injecting it with
the flag on means the NWP sees it coming; with it off, the same physical event
arrives unannounced. Running both is the cleanest way to show what forecasting
is worth, because nothing else changes.

---

## 4. Algorithms

### 4.1 Scenario forecasting

Every forecaster returns an **ensemble of trajectories**, never a single curve,
because the thing that decides survival is a multi-step energy deficit, which is
a property of a whole path.

PV is predicted as a *clear-sky index* times the geometric clear-sky profile, so
no sample can be negative, beat geometry, or produce power at night:

$$\hat P^{pv}_{t+k} = k_{t+k}\, P^{clear}_{t+k}, \qquad k = 1 - 0.8\,c + \varepsilon$$

| forecaster | uncertainty model | why it is here |
| --- | --- | --- |
| `persistence` | none | the operational baseline |
| `quantile` | white noise per step | the instructive failure: good marginals, no persistence |
| `copula` | AR(1) errors, 10 h correlation | the default; correlated errors produce realistic multi-day deficits |
| `diffusion` | learned conditional DDPM | correlation structure learned instead of assumed |

The diffusion model is a conditional DDPM over the 3×24 trajectory
(clear-sky index, load, wind), conditioned on the NWP cloud profile, the
clear-sky profile, six lags of history and the hour of day. It is implemented
in NumPy — a small MLP denoiser with hand-written backprop and Adam — so the
project needs no deep-learning stack and trains in under a minute. The
interface matches a PyTorch module, so replacing the MLP with a 1-D U-Net
touches only `forecast/diffusion.py`.

> **Reportable finding.** Out of the box the diffusion model has a *better point
> forecast* than the AR(1) model but is **under-dispersed** (p10–p90 covers ≈67%
> of held-out PV instead of 80%). Because the reserve is sized from the p10 of
> generation, under-dispersion makes the whole stack less safe: in our runs it
> ends up with more unserved energy than the simpler correlated model. This is
> the calibration-matters result, and it is worth a section in the report rather
> than hiding it. Conformal calibration of the ensemble is the obvious next step.

### 4.2 Stochastic MPC

One mixed-integer linear program per step, over all scenarios at once
(`scipy.optimize.milp`, HiGHS):

* the genset commitment $u_t \in \{0,1\}$ is **shared** across scenarios — the
  operator cannot run a different schedule per scenario;
* the first-step continuous decisions are tied across scenarios
  (non-anticipativity); later steps are scenario-specific recourse;
* curtailment and unserved energy are *consequences*, not decisions, so they
  stay free per scenario;
* only the first `commitment_steps` (default 8) carry binaries — the tail is
  relaxed to $[0,1]$, which cuts solve time ~7× and changes nothing that is
  implemented, since only step 0 is ever applied.

$$\min\; \frac1S\sum_{s,t}\Big(c_{\text{ENS}}\,\text{shed} + c_{\text{fuel}}\,P^{dg} + c_{\text{res}}\,r\Big)\Delta t \;+\; \sum_t\big(c_{\text{nl}}u_t + c_{\text{su}}y_t\big)$$

**Fuel rationing** is the constraint that makes forecasting valuable. Resupply
is days away, so the horizon may burn only its share of the tank:

$$\sum_t\Big(f_{\text{nl}}u_t + f_{\text{m}}P^{dg}_{s,t}\Big)\Delta t \;\le\; F_{\text{tank}}\cdot\frac{H\Delta t}{T_{\text{reserve}}}$$

Without it the genset can always bail the island out and no forecast is worth
anything; with it, spending fuel early is a decision you can regret.

### 4.3 Safety filter (discrete-time control barrier function)

Whatever the optimiser proposes passes through one invariant: *the battery must
hold enough energy to carry the critical load through the genset start delay,
under the worst scenario still considered credible.*

$$E_{\text{backup}}(t) = E_{\min} + \frac{\Delta t}{\eta_d}\sum_{k=0}^{\tau}\max\!\big(0,\; L^{q_{0.9}}_{\text{crit}}(t{+}k) - G^{q_{0.1}}(t{+}k)\big)$$

With the margin $h(x) = E - E_{\text{backup}}$, the filter enforces

$$h(x_{t+1}) \ \ge\ (1-\alpha)\,h(x_t), \qquad \alpha = 0.8$$

so the margin may shrink only geometrically and never crosses zero. If the
proposed action would violate it, the filter escalates: commit the genset
first, and shed non-critical load only if the *hard* floor would otherwise be
breached this step.

### 4.4 Estimation and attack detection

A scalar Kalman filter propagates stored energy from the measured battery power
and uses the SOC sensor only as a correction. A two-sided CUSUM on the
innovation decides whether the sensor is still trustworthy; once it alarms, the
filter stops correcting and the stack runs on the model. A separate,
model-free plausibility check catches a PV channel reading above the clear-sky
ceiling or frozen while irradiance moves.

### 4.5 Runtime verification

Five STL properties are monitored online, each reporting a **robustness** in
physical units rather than a boolean, so a margin can be seen shrinking before
it is breached:

| name | formula |
| --- | --- |
| `supply` | `G (unserved = 0)` |
| `soc_floor` | `G (soc ≥ soc_min)` |
| `critical` | `G (served ≥ critical load)` |
| `recovery` | `G (soc < 0.25 → F[0,6h] soc ≥ 0.35)` |
| `response` | `G (alarm → F[0,2h] safe mode)` |

Bounded-response formulas can only be decided once the future window exists, so
those verdicts lag the live view by their window; the monitor reports how many
samples are still pending.

---

## 5. Assumptions behind the "guarantee"

Stated plainly, because a reviewer will ask, and because the cyber events exist
precisely to break them on purpose:

1. **The quantiles bound reality.** The reserve uses the p10 of generation and
   the p90 of load. If the forecast is under-dispersed (see the diffusion note),
   the true worst case is outside the set and the barrier protects less than it
   claims.
2. **The genset starts within its delay.** `diesel_failure` breaks this; the
   result is controlled shedding instead of a guarantee.
3. **The SOC estimate is sound.** `soc_spoof` breaks this. The detector is what
   stands between a spoofed sensor and a violated barrier — and the honest
   result is that the barrier is only as good as the detector.
4. **Load shedding reaches only non-critical load**, and the critical fraction
   is known.
5. **One step is the control period.** Within a step the battery is the
   grid-forming slack unit; sub-second dynamics, voltage and frequency are out of
   scope.

---

## 6. Experiments

`scripts/run_experiments.py` sweeps scenarios × stacks × seeds on identical
data and writes a CSV. The stack list isolates one change at a time:

```
rule  →  mpc+persistence  →  mpc+quantile  →  mpc+copula  →  +safety  →  +diffusion
         ^ control alone     ^ uncertainty   ^ correlated   ^ barrier   ^ learned
```

Actual output of that command (72 h, default config, seed 7), **unserved kWh**
— uncontrolled outage, lower is better:

| scenario | rule | mpc+persistence | mpc+copula | mpc+copula+safety |
| --- | ---: | ---: | ---: | ---: |
| calm | 4.0 | 43.6 | 25.1 | **1.5** |
| 72 h overcast, forecast | 745.0 | 342.2 | 363.7 | **0.0** |
| 72 h overcast, surprise | 745.0 | 246.8 | 373.9 | **9.9** |
| overcast + genset failure | 849.0 | 331.3 | 338.8 | **109.7** |
| SOC spoofing attack | 4.0 | 43.1 | 21.2 | **0.0** |

Three things in that table are worth a paragraph each in the report:

1. **The baseline does not fail gently.** It burns the tank early, and once the
   fuel is gone the shortfall becomes uncontrolled blackout: 745 kWh in a
   three-day overcast spell. The full stack rations fuel, sheds non-critical
   load deliberately, and ends the spell with fuel still in the tank.
2. **Optimisation without a runtime safety layer can be worse than a dumb
   rule.** On calm days `mpc+copula` loses *more* load than the threshold
   controller (25.1 vs 4.0 kWh). The MPC is minimising expected cost, so it
   runs the battery close to the edge and any forecast error turns into lost
   load. Only the barrier makes it reliable. This is the central CPS lesson of
   the project, and it is the reason the filter sits *after* the optimiser
   rather than inside its objective.
3. **Forecast quality is not the dominant term here; the safety layer is.**
   Swapping persistence for correlated scenarios changes little on its own
   (342 vs 364). It matters once the barrier uses the ensemble's p10 to size
   the reserve — which is also why the under-dispersed diffusion model hurts.
   Report the ablation, not just the best configuration.

---

## 7. Using real measurements

The synthetic generator is calibrated to look like a Nordic island site and
produces genuine multi-day overcast spells, but the point of the architecture is
that only the data source changes:

```python
from microgrid_cps import Config, Simulation, load_csv

cfg = Config()
dataset = load_csv("data/rye.csv", cfg, columns={"pv_kw": "pv_production",
                                                 "wind_kw": "wind_production",
                                                 "load_kw": "consumption"})
simulation = Simulation(cfg, dataset=dataset)
```

The file must already be on a uniform `cfg.sim.dt_hours` grid. Missing wind or
temperature columns are filled in; the cloud fraction is inferred from the
clear-sky index. Candidate public datasets:

| dataset | what it gives | note |
| --- | --- | --- |
| Rye (Norway, EU REMOTE) | hourly PV + wind + load + price, real islanded site | closest match to the default sizing; no genset, so keep ours as the simulated backup |
| Mafate / Roche Plate (Réunion) | one year, true off-grid PV + battery, per-household load | tropical, fast cloud dynamics |
| Brazilian island/grid-connected microgrid | measurements **and** archived WRF forecasts | the only one that lets you replace our synthetic NWP with real forecast error |
| Ausgrid 300 homes (Sydney) | 3 years, PV and load metered separately | long record for training and for extreme-event statistics |

Set `cfg.site.latitude` to the real site before loading, since the clear-sky
model is used both for the forecaster and for the plausibility check.

---

## 8. File map

```
microgrid_cps/
  config.py        all tunable parameters, JSON-overridable
  data.py          synthetic generator + CSV loader + the NWP the controller sees
  plant.py         battery, genset, power balance  (the only mutable physics)
  sensors.py       measurement with noise          (attack surface)
  events.py        disturbance catalogue + the four hooks it can bite at
  estimator.py     Kalman filter + CUSUM + plausibility checks
  monitor.py       online STL monitor with robustness
  simulator.py     the closed loop; runs stacks side by side
  server.py        Starlette app: SSE telemetry + command endpoints
  forecast/
    base.py        ForecastContext, Scenarios, the shared point forecast
    simple.py      persistence, independent-quantile
    correlated.py  AR(1) scenario generator (default)
    diffusion.py   conditional DDPM in NumPy + training
  control/
    rule.py        threshold baseline
    mpc.py         scenario MILP (includes the small MILP builder)
    safety.py      backup energy + CBF filter
web/               index.html, styles.css, app.js  (no build step)
scripts/           train_diffusion.py, run_experiments.py
```

## 9. Suggested split for a three-person team

| person | owns | deliverable |
| --- | --- | --- |
| A | `forecast/` | calibration study: CRPS, p10–p90 coverage, energy/variogram scores; conformal calibration of the ensemble |
| B | `control/` | the MILP, the barrier, and a proof sketch of the invariant under the stated assumptions |
| C | `sensors.py`, `estimator.py`, `events.py`, `web/` | attack models, detection ROC, degraded modes, the demo |

Shared: `simulator.py` and the experiment matrix. Agree the dataclass
interfaces (`Scenarios`, `Action`, `PlantView`) in week 1 and the three parts
can then be developed independently.

## 10. Known limitations and next steps

* Ensemble calibration is not enforced — add conformal prediction so the
  barrier's quantiles carry a coverage guarantee.
* The modules talk through function calls, not a network. Putting the plant,
  the controller and the sensors behind MQTT would make the delay and loss
  effects real rather than modelled.
* The MPC's genset-readiness model is slightly optimistic at the first startable
  step; the plant enforces the true delay and the filter covers the gap.
* Only the stored-energy state is estimated; a full state estimator over the
  feeder would be the natural extension if voltage were in scope.
