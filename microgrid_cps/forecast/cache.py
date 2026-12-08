"""Exact-input forecast memoization for repeated controller comparisons."""

from __future__ import annotations

import copy
import hashlib
import pickle

import numpy as np

from .base import ForecastContext, Scenarios


class ForecastCache:
    """Reuse an ensemble only when its full context and RNG state match.

    Storing the post-call RNG state keeps subsequent stochastic forecasts
    identical to an uncached run.
    """

    def __init__(self):
        self._items: dict[bytes, tuple[Scenarios, object]] = {}
        self._model_digests: dict[int, bytes] = {}

    def predict(self, forecaster, ctx: ForecastContext, n_scenarios: int) -> tuple[Scenarios, bool]:
        rng = getattr(forecaster, "rng", None)
        before = copy.deepcopy(rng.bit_generator.state) if rng is not None else None
        key = self._key(forecaster, ctx, n_scenarios, before)
        if key in self._items:
            scenarios, after = self._items[key]
            if rng is not None:
                rng.bit_generator.state = copy.deepcopy(after)
            return scenarios, True

        scenarios = forecaster.predict(ctx, n_scenarios)
        after = copy.deepcopy(rng.bit_generator.state) if rng is not None else None
        self._items[key] = (scenarios, after)
        return scenarios, False

    def _key(self, forecaster, ctx: ForecastContext, n_scenarios: int, rng_state) -> bytes:
        h = hashlib.blake2b(digest_size=24)
        h.update(type(forecaster).__qualname__.encode())
        h.update(forecaster.name.encode())
        h.update(str(n_scenarios).encode())
        h.update(repr(getattr(forecaster, "n_denoise_steps", None)).encode())
        h.update(pickle.dumps(rng_state, protocol=4))
        h.update(self._model_digest(forecaster))
        for name in ("t", "hour_of_year", "horizon", "dt_hours", "history_last_step",
                     "pv_capacity_kw", "wind_capacity_kw"):
            h.update(repr(getattr(ctx, name)).encode())
        for name in ("pv_history", "wind_history", "load_history", "clearsky_kw", "clearsky_history"):
            arr = np.ascontiguousarray(getattr(ctx, name))
            h.update(arr.dtype.str.encode())
            h.update(repr(arr.shape).encode())
            h.update(arr.tobytes())
        if ctx.weather is None:
            h.update(b"weather:none")
        else:
            for name in sorted(ctx.weather):
                arr = np.ascontiguousarray(ctx.weather[name])
                h.update(name.encode())
                h.update(arr.dtype.str.encode())
                h.update(repr(arr.shape).encode())
                h.update(arr.tobytes())
        return h.digest()

    def _model_digest(self, forecaster) -> bytes:
        model = getattr(forecaster, "model", None)
        if model is None:
            attrs = tuple((name, repr(getattr(forecaster, name, None))) for name in
                          ("pv_sigma", "load_sigma", "wind_sigma", "correlation_hours"))
            return repr(attrs).encode()
        identity = id(model)
        if identity not in self._model_digests:
            h = hashlib.blake2b(digest_size=24)
            for name in ("horizon", "n_steps", "beta_range", "pv_capacity", "wind_capacity", "load_scale"):
                h.update(repr(getattr(model, name, None)).encode())
            for block in (model.net.W, model.net.b):
                for value in block:
                    h.update(np.ascontiguousarray(value).tobytes())
            self._model_digests[identity] = h.digest()
        return self._model_digests[identity]
