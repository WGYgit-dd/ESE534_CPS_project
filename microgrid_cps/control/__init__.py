"""Controllers and the safety layer."""

from __future__ import annotations

from ..config import Config
from .mpc import StochasticMPC
from .rule import RuleController
from .safety import SafetyFilter, SafetyReport, backup_energy_kwh

NAMES = ("rule", "mpc")


def build_controller(name: str, cfg: Config):
    rule = RuleController(cfg)
    if name == "rule":
        return rule
    if name == "mpc":
        return StochasticMPC(cfg, fallback=rule)
    raise KeyError(f"unknown controller {name!r}; known: {NAMES}")


__all__ = [
    "RuleController",
    "SafetyFilter",
    "SafetyReport",
    "StochasticMPC",
    "backup_energy_kwh",
    "build_controller",
    "NAMES",
]
