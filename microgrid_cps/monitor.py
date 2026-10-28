"""Runtime verification against Signal Temporal Logic specifications.

Two shapes of formula cover everything we need:

* ``G phi``            - an invariant, checkable the moment a sample arrives;
* ``G (p -> F[0,w] q)`` - a bounded response, checkable only once ``w`` further
  samples exist, so those verdicts lag the live view by ``w`` steps.

Each spec reports a *robustness* (how far from the boundary, in physical units)
rather than a bare true/false, so the dashboard can show a margin shrinking
before it is breached.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config


@dataclass
class SpecStatus:
    name: str
    formula: str
    satisfied: bool = True
    robustness: float = 0.0  # >= 0 means satisfied; units in the label
    unit: str = ""
    violations: int = 0
    pending: int = 0  # samples awaiting a bounded-future verdict


@dataclass
class Sample:
    t: int
    unserved_kw: float
    soc_frac: float
    load_kw: float
    served_kw: float
    alarm: bool
    safe_mode: bool


class STLMonitor:
    """Online monitor; feed it one :class:`Sample` per simulation step."""

    def __init__(self, cfg: Config, recovery_window: int = 6, response_window: int = 2):
        self.cfg = cfg
        self.recovery_window = recovery_window
        self.response_window = response_window
        self.history: list[Sample] = []
        self.status: dict[str, SpecStatus] = {
            "supply": SpecStatus("supply", "G (unserved = 0)", unit="kW"),
            "soc_floor": SpecStatus("soc_floor", "G (soc >= soc_min)", unit="SOC"),
            "critical": SpecStatus("critical", "G (served >= critical load)", unit="kW"),
            "recovery": SpecStatus(
                "recovery", f"G (soc < 0.25 -> F[0,{recovery_window}h] soc >= 0.35)", unit="SOC"
            ),
            "response": SpecStatus(
                "response", f"G (alarm -> F[0,{response_window}h] safe mode)", unit="bool"
            ),
        }
        self._worst: dict[str, float] = {k: float("inf") for k in self.status}

    def update(self, sample: Sample) -> dict[str, SpecStatus]:
        self.history.append(sample)
        b = self.cfg.battery

        self._invariant("supply", -sample.unserved_kw)
        self._invariant("soc_floor", sample.soc_frac - b.soc_min)
        self._invariant("critical", sample.served_kw - sample.load_kw * self.cfg.site.critical_load_frac)

        self._response(
            "recovery",
            self.recovery_window,
            trigger=lambda s: s.soc_frac < 0.25,
            margin=lambda window: max(s.soc_frac - 0.35 for s in window),
        )
        self._response(
            "response",
            self.response_window,
            trigger=lambda s: s.alarm,
            margin=lambda window: 1.0 if any(s.safe_mode for s in window) else -1.0,
        )
        return self.status

    # -- the two formula shapes -------------------------------------------- #

    def _invariant(self, name: str, robustness: float) -> None:
        status = self.status[name]
        self._worst[name] = min(self._worst[name], robustness)
        status.robustness = self._worst[name]
        if robustness < 0:
            status.violations += 1
            status.satisfied = False

    def _response(self, name: str, window: int, trigger, margin) -> None:
        status = self.status[name]
        index = len(self.history) - window - 1
        status.pending = sum(1 for s in self.history[max(index + 1, 0) :] if trigger(s))
        if index < 0:
            return
        sample = self.history[index]
        if not trigger(sample):
            return
        value = margin(self.history[index : index + window + 1])
        self._worst[name] = min(self._worst[name], value)
        status.robustness = self._worst[name]
        if value < 0:
            status.violations += 1
            status.satisfied = False

    def summary(self) -> dict:
        return {
            k: {
                "formula": v.formula,
                "satisfied": v.satisfied,
                "robustness": None if v.robustness == float("inf") else round(v.robustness, 3),
                "unit": v.unit,
                "violations": v.violations,
                "pending": v.pending,
            }
            for k, v in self.status.items()
        }
