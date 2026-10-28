"""An islanded PV microgrid as a cyber-physical system.

Layers, in the order a step flows through them::

    data / events   -> the physical environment and its disturbances
    plant           -> battery, genset, power balance
    sensors         -> what the controller is told (attackable)
    estimator       -> Kalman filter + CUSUM, what it chooses to believe
    forecast        -> scenario ensembles of the next 24-48 h
    control         -> stochastic MPC, then the safety filter
    monitor         -> STL runtime verification
    simulator       -> closes the loop and runs stacks side by side
"""

from .config import Config
from .data import Dataset, load_csv, synthesize
from .simulator import Simulation, StackSpec

__all__ = ["Config", "Dataset", "Simulation", "StackSpec", "load_csv", "synthesize"]
__version__ = "1.0.0"
