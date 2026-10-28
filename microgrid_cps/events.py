"""Disturbance injection - the stress tests the EMS must survive.

Events come in two families, and keeping them apart is the point of the whole
project:

* **physical** events change the world (clouds, failures, demand surges);
* **cyber** events change only *what the controller is told* about the world,
  while the physics carries on unchanged.

Each event is plain data.  :class:`EventBook` exposes one hook per place where
an event can bite, so adding an event never means touching the control loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PHYSICAL = "physical"
CYBER = "cyber"

#: name -> (family, human label, default parameters)
CATALOG: dict[str, tuple[str, str, dict]] = {
    "cloudy_spell": (PHYSICAL, "Multi-day overcast", {"duration": 48, "severity": 0.85, "forecast_known": True}),
    "pv_ramp": (PHYSICAL, "Cloud edge / fast PV ramp", {"duration": 2, "severity": 0.6, "forecast_known": False}),
    "load_surge": (PHYSICAL, "Demand surge", {"duration": 6, "severity": 0.35}),
    "diesel_failure": (PHYSICAL, "Genset unavailable", {"duration": 24}),
    "pv_fault": (PHYSICAL, "PV string fault", {"duration": 36, "severity": 0.5}),
    "soc_spoof": (CYBER, "False data injection on SOC", {"duration": 12, "offset_frac": 0.35}),
    "pv_freeze": (CYBER, "PV sensor stuck", {"duration": 12}),
    "forecast_outage": (CYBER, "Weather forecast lost", {"duration": 24}),
    "comms_loss": (CYBER, "Telemetry link down", {"duration": 6}),
}


@dataclass
class Event:
    name: str
    start: int
    duration: int
    params: dict = field(default_factory=dict)

    @property
    def family(self) -> str:
        return CATALOG[self.name][0]

    @property
    def end(self) -> int:
        return self.start + self.duration

    def active(self, t: int) -> bool:
        return self.start <= t < self.end

    def get(self, key: str):
        return self.params.get(key, CATALOG[self.name][2].get(key))


class EventBook:
    """Holds the scheduled events and applies them at the right place."""

    def __init__(self, events: list[Event] | None = None):
        self.events: list[Event] = list(events or [])
        self._frozen: dict[str, float] = {}

    # -- scheduling -------------------------------------------------------- #

    def add(self, name: str, start: int, **params) -> Event:
        if name not in CATALOG:
            raise KeyError(f"unknown event {name!r}; known: {sorted(CATALOG)}")
        defaults = dict(CATALOG[name][2])
        defaults.update({k: v for k, v in params.items() if v is not None})
        event = Event(name, start, int(defaults.pop("duration")), defaults)
        self.events.append(event)
        return event

    def active(self, t: int) -> list[Event]:
        return [e for e in self.events if e.active(t)]

    def clear(self) -> None:
        self.events.clear()
        self._frozen.clear()

    # -- hooks ------------------------------------------------------------- #

    def apply_physical(self, t: int, pv_kw: float, wind_kw: float, load_kw: float):
        """Change the true environment."""
        for e in self.active(t):
            if e.name in ("cloudy_spell", "pv_ramp"):
                pv_kw *= 1.0 - e.get("severity")
            elif e.name == "load_surge":
                load_kw *= 1.0 + e.get("severity")
        return pv_kw, wind_kw, load_kw

    def apply_plant(self, t: int, state) -> None:
        """Device availability, written straight into the plant state."""
        state.diesel_available = True
        state.pv_derate = 0.0
        for e in self.active(t):
            if e.name == "diesel_failure":
                state.diesel_available = False
            elif e.name == "pv_fault":
                state.pv_derate = e.get("severity")

    def apply_forecast(self, t: int, weather: dict | None) -> dict | None:
        """What the forecaster is allowed to see.

        A cloudy spell flagged ``forecast_known`` also darkens the NWP, so the
        controller can prepare.  Without that flag the same physical event hits
        unannounced - the pair makes the value of forecasting visible.
        """
        if weather is None:
            return None
        weather = {k: v.copy() for k, v in weather.items()}
        horizon = len(weather["cloud"])
        for e in self.active(t) + [x for x in self.events if x.start > t]:
            if e.name == "forecast_outage" and e.active(t):
                return None
            if e.name == "cloudy_spell" and e.get("forecast_known"):
                lead = range(max(e.start - t, 0), min(e.end - t, horizon))
                for k in lead:
                    weather["cloud"][k] = max(weather["cloud"][k], e.get("severity"))
        return weather

    def apply_measurement(self, t: int, meas, capacity_kwh: float):
        """Corrupt what the sensors report, leaving the physics untouched."""
        for e in self.active(t):
            if e.name == "soc_spoof":
                meas.soc_kwh = min(meas.soc_kwh + e.get("offset_frac") * capacity_kwh, capacity_kwh)
                meas.tampered = True
            elif e.name == "pv_freeze":
                meas.pv_kw = self._frozen.setdefault(f"pv@{e.start}", meas.pv_kw)
                meas.tampered = True
            elif e.name == "comms_loss":
                meas.valid = False
        return meas
