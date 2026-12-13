# Islanded Microgrid CPS

This project simulates an islanded microgrid and compares energy-management strategies under changing weather, equipment faults, and sensor attacks. It includes a Python simulation backend and a browser-based console.

## System flow

Each simulation step follows this sequence:

1. **Environment and events** update weather, generation, load, and equipment availability.
2. **Sensors and estimator** produce noisy measurements and estimate the battery state. The estimator also detects suspicious sensor behavior.
3. **Forecaster** generates possible PV, wind, and load trajectories.
4. **Controller** chooses battery, generator, and load-shedding actions using a rule-based policy or stochastic MPC.
5. **Safety filter** checks and adjusts the selected action to protect the required energy reserve.
6. **Plant and monitor** apply the action, record system metrics, and evaluate runtime safety properties.

Multiple controller stacks can run against the same data and events, allowing their results to be compared under identical conditions.

## Main components

| Path | Purpose |
| --- | --- |
| `microgrid_cps/plant.py` | Battery, generator, and power-balance model |
| `microgrid_cps/sensors.py`, `microgrid_cps/estimator.py` | Measurements, state estimation, and attack detection |
| `microgrid_cps/data.py`, `microgrid_cps/events.py` | Synthetic data and disturbance events |
| `microgrid_cps/forecast/` | Persistence, quantile, copula, and diffusion forecasts |
| `microgrid_cps/control/` | Rule-based control, stochastic MPC, and safety filter |
| `microgrid_cps/simulator.py` | Connects the components and advances simulations |
| `microgrid_cps/monitor.py` | Runtime temporal-property monitoring |
| `microgrid_cps/server.py`, `web/` | API, live telemetry, and browser interface |
| `scripts/` | Training, evaluation, plotting, and replay tools |
| `tests/` | Simulation and safety checks |

## Run the interactive console

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m microgrid_cps.server
```

Open <http://127.0.0.1:8000>. The default simulation uses generated data. The diffusion checkpoint is stored in `data/diffusion.npz`.

To train a new diffusion checkpoint:

```bash
python scripts/train_diffusion.py --epochs 200
```

## Run experiments

Run the standard synthetic-data experiment sweep with:

```bash
python scripts/run_experiments.py --steps 96 --seeds 3 --out results.csv
```

The Rye evaluation scripts use measured generation and load data plus an archived weather forecast. Place `rye_generation_and_load.csv` and `met_data.h5` in the project root before running them. These data files are not included in the repository. The Rye scripts also require `h5py`; plotting and video scripts may require `matplotlib`, `Pillow`, and `imageio`.

```bash
python scripts/run_rye_closed_loop.py
python scripts/run_rye_part3_replay.py
```

## Dependencies

Core package dependencies are listed in `requirements.txt`. Some analysis and real-data scripts need the optional packages noted above.
