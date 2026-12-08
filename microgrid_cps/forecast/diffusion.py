"""Conditional denoising diffusion model for joint PV / wind / load scenarios.

Why diffusion here: the quantity that decides whether the island survives is a
*multi-step energy deficit*, i.e. a property of a whole trajectory.  Diffusion
models generate the trajectory in one shot, so the temporal and cross-variable
correlation structure is learned rather than assumed - unlike the AR(1) model
in ``correlated.py``, whose correlation time is a hand-set constant.

Implementation notes
--------------------
* Pure NumPy (a small MLP denoiser with hand-written backprop and Adam), so the
  project has no deep-learning dependency and trains in under a minute on CPU.
  The interface is deliberately the same shape as a PyTorch module, so swapping
  in a 1-D U-Net later touches only this file.
* The model predicts PV as a **clear-sky index**, load and wind as normalised
  ratios.  Reconstruction multiplies by the geometric clear-sky profile, so no
  sample can be negative, beat geometry, or produce power at night.
* Training conditions on the *forecast* weather, never the truth, so the model
  learns to live with NWP error instead of being surprised by it at run time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import Dataset
from .base import ForecastContext, Scenarios, recent_clearsky_index

LAGS = 6  # history steps fed to the conditioner
TIME_EMBED = 32
CHANNELS = ("k_index", "load", "wind")

# Linear beta schedule.  For T=100 steps the range must reach ~0.2 so the most
# noised training step is (almost) pure noise: abar_T = prod(1 - beta) ~ 2e-5.
# The DDPM paper's (1e-4, 0.02) is tuned for T=1000; at T=100 it leaves
# abar_T = 0.36 (60% signal), yet sampling starts from pure N(0, I) - a
# train/sample mismatch at the very first reverse step.
BETA_RANGE = (1e-3, 0.2)
LEGACY_BETA_RANGE = (1e-4, 0.02)  # what model files saved without a schedule used


def beta_schedule(n_steps: int, beta_range: tuple[float, float] = BETA_RANGE) -> np.ndarray:
    return np.linspace(beta_range[0], beta_range[1], n_steps)


# --------------------------------------------------------------------------- #
# a minimal MLP with explicit gradients
# --------------------------------------------------------------------------- #


def _silu(z):
    return z / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _silu_grad(z):
    s = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    return s * (1.0 + z * (1.0 - s))


class MLP:
    """Fully connected net with SiLU activations; ``backward`` returns grads."""

    def __init__(self, sizes: list[int], rng: np.random.Generator):
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        cache, a = [], x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            cache.append((a, z))
            a = _silu(z) if i < len(self.W) - 1 else z
        return a, cache

    def backward(self, cache, grad):
        dW, db = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            a, z = cache[i]
            if i < len(self.W) - 1:
                grad = grad * _silu_grad(z)
            dW[i] = a.T @ grad
            db[i] = grad.sum(axis=0)
            grad = grad @ self.W[i].T
        return dW, db

    @property
    def params(self):
        return self.W + self.b


class Adam:
    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, *betas, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            m_hat = self.m[i] / (1 - self.b1**self.t)
            v_hat = self.v[i] / (1 - self.b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #


def _time_embedding(step: int, dim: int = TIME_EMBED) -> np.ndarray:
    freqs = np.exp(-np.log(10_000.0) * np.arange(dim // 2) / (dim // 2))
    angle = step * freqs
    return np.concatenate([np.sin(angle), np.cos(angle)])


def _clear_sky_index(pv: np.ndarray, clearsky: np.ndarray, capacity: float) -> np.ndarray:
    day = clearsky > 0.02 * capacity
    return np.where(day, np.divide(pv, np.maximum(clearsky, 1e-6)), 0.0).clip(0.0, 1.2)


def build_condition(
    hour_of_year: float,
    clearsky_kw: np.ndarray,
    cloud: np.ndarray,
    pv_lags_kw: np.ndarray,
    clearsky_lags_kw: np.ndarray,
    load_lags_kw: np.ndarray,
    wind_lags_kw: np.ndarray,
    pv_capacity: float,
    load_scale: float,
    wind_capacity: float,
) -> np.ndarray:
    """The one and only place the condition vector is built.

    Training (``build_training_set``) and inference
    (``DiffusionForecaster.condition``) both call this with raw, explicit
    arrays; neither may derive the hour, the clear-sky curve, or any
    normalisation on its own.  ``tests/test_invariants.py`` asserts the two
    paths produce identical vectors for the same instant.

    ``hour_of_year`` is the real (UTC) clock of the first horizon step, never a
    step counter.  ``clearsky_kw``/``cloud`` span the horizon; the four lag
    arrays are the ``LAGS`` steps immediately before it.
    """
    clearsky_kw = np.asarray(clearsky_kw, dtype=float)
    cloud = np.asarray(cloud, dtype=float)
    lags = [np.asarray(a, dtype=float) for a in (pv_lags_kw, clearsky_lags_kw, load_lags_kw, wind_lags_kw)]
    if clearsky_kw.shape != cloud.shape:
        raise ValueError(f"clearsky {clearsky_kw.shape} and cloud {cloud.shape} must span the same horizon")
    for a in lags:
        if a.shape != (LAGS,):
            raise ValueError(f"lag arrays must have shape ({LAGS},), got {a.shape}")
    pv_lags, cs_lags, load_lags, wind_lags = lags

    hour = float(hour_of_year) % 24.0
    return np.concatenate(
        [
            clearsky_kw / max(pv_capacity, 1e-6),
            np.clip(cloud, 0.0, 1.0),
            _clear_sky_index(pv_lags, cs_lags, pv_capacity),
            load_lags / max(load_scale, 1e-6),
            wind_lags / max(wind_capacity, 1e-6),
            [np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)],
        ]
    )


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #


@dataclass
class DiffusionModel:
    net: MLP
    horizon: int
    n_steps: int
    mu: np.ndarray  # (3,) per-channel normalisation
    sigma: np.ndarray  # (3,)
    pv_capacity: float
    wind_capacity: float
    load_scale: float
    beta_range: tuple[float, float] = BETA_RANGE

    @property
    def betas(self) -> np.ndarray:
        return beta_schedule(self.n_steps, self.beta_range)

    def save(self, path: str | Path) -> None:
        arrays = {f"W{i}": W for i, W in enumerate(self.net.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.net.b)})
        np.savez(
            path,
            meta=np.array([self.horizon, self.n_steps, len(self.net.W)]),
            scales=np.array([self.pv_capacity, self.wind_capacity, self.load_scale]),
            mu=self.mu,
            sigma=self.sigma,
            beta_range=np.array(self.beta_range, dtype=float),
            **arrays,
        )

    @staticmethod
    def load(path: str | Path) -> "DiffusionModel":
        z = np.load(path)
        horizon, n_steps, depth = (int(v) for v in z["meta"])
        net = MLP.__new__(MLP)
        net.W = [z[f"W{i}"] for i in range(depth)]
        net.b = [z[f"b{i}"] for i in range(depth)]
        pv_cap, wind_cap, load_scale = z["scales"]
        beta_range = tuple(float(v) for v in z["beta_range"]) if "beta_range" in z else LEGACY_BETA_RANGE
        return DiffusionModel(
            net, horizon, n_steps, z["mu"], z["sigma"], pv_cap, wind_cap, load_scale, beta_range
        )

    # -- sampling ---------------------------------------------------------- #

    def sample(
        self,
        cond: np.ndarray,
        n: int,
        rng: np.random.Generator,
        use_condition: bool = True,
        n_denoise_steps: int | None = None,
    ) -> np.ndarray:
        """Ancestral DDPM sampling; returns ``(n, 3, horizon)`` denormalised.

        ``use_condition=False`` zeroes the whole condition vector (weather
        forecast, history lags, hour-of-day alike) - an ablation to see how
        much of the forecast is actually driven by the condition versus
        collapsing to an unconditional climatology.

        ``n_denoise_steps`` lets sampling use fewer steps than the model was
        trained with, by respacing the trained noise schedule: the selected
        steps keep the exact trained ``betas``/``abar`` values at those
        indices, so the only thing coarsened is the number of reverse-process
        jumps, not the network's learned noise level. ``None`` or any value
        ``>= self.n_steps`` reproduces the original single-step chain exactly.
        """
        betas_full = self.betas
        alphas_full = 1.0 - betas_full
        abar_full = np.cumprod(alphas_full)

        if n_denoise_steps is None or n_denoise_steps >= self.n_steps:
            indices = list(range(self.n_steps - 1, -1, -1))
        else:
            t = max(1, int(n_denoise_steps))
            raw = np.linspace(self.n_steps - 1, 0, t)
            indices = sorted({int(round(v)) for v in raw}, reverse=True)
            if indices[-1] != 0:
                indices.append(0)

        cond_vec = cond if use_condition else np.zeros_like(cond)
        cond_batch = np.tile(cond_vec, (n, 1))
        x = rng.normal(0.0, 1.0, (n, 3 * self.horizon))

        for i, step in enumerate(indices):
            temb = np.tile(_time_embedding(step), (n, 1))
            eps, _ = self.net.forward(np.concatenate([x, cond_batch, temb], axis=1))
            abar_cur = abar_full[step]
            if i < len(indices) - 1:
                abar_next = abar_full[indices[i + 1]]
                jump_beta = 1.0 - abar_cur / abar_next
                mean = (x - jump_beta / np.sqrt(1.0 - abar_cur) * eps) / np.sqrt(1.0 - jump_beta)
                var = jump_beta * (1.0 - abar_next) / (1.0 - abar_cur)
                x = mean + np.sqrt(max(var, 0.0)) * rng.normal(0.0, 1.0, x.shape)
            else:
                mean = (x - betas_full[0] / np.sqrt(1.0 - abar_cur) * eps) / np.sqrt(alphas_full[0])
                x = mean

        x = x.reshape(n, 3, self.horizon) * self.sigma[None, :, None] + self.mu[None, :, None]
        return x


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #


def build_training_set(
    dataset: Dataset, horizon: int, pv_capacity: float, wind_capacity: float, load_scale: float
):
    """Sliding windows of (condition, trajectory) pairs over one dataset."""
    n = len(dataset)
    k_index = _clear_sky_index(dataset.pv_kw, dataset.clearsky_kw, pv_capacity)
    load_n = dataset.load_kw / load_scale
    wind_n = dataset.wind_kw / max(wind_capacity, 1e-6)

    conds, targets = [], []
    for t in range(LAGS, n - horizon):
        weather = dataset.weather_forecast(t, horizon)  # forecast, never truth
        lag = slice(t - LAGS, t)
        conds.append(
            build_condition(
                hour_of_year=dataset.hour_of_year[t],
                clearsky_kw=dataset.clearsky_kw[t : t + horizon],
                cloud=weather["cloud"],
                pv_lags_kw=dataset.pv_kw[lag],
                clearsky_lags_kw=dataset.clearsky_kw[lag],
                load_lags_kw=dataset.load_kw[lag],
                wind_lags_kw=dataset.wind_kw[lag],
                pv_capacity=pv_capacity,
                load_scale=load_scale,
                wind_capacity=wind_capacity,
            )
        )
        targets.append(
            np.stack(
                [k_index[t : t + horizon], load_n[t : t + horizon], wind_n[t : t + horizon]]
            )
        )
    return np.array(conds), np.array(targets)


def train(
    datasets: Dataset | list[Dataset],
    pv_capacity: float,
    wind_capacity: float,
    horizon: int = 24,
    n_steps: int = 100,
    hidden: int = 256,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    verbose: bool = True,
    beta_range: tuple[float, float] = BETA_RANGE,
) -> DiffusionModel:
    rng = np.random.default_rng(seed)
    parts = [datasets] if isinstance(datasets, Dataset) else list(datasets)
    load_scale = float(np.mean(np.concatenate([p.load_kw for p in parts])))
    built = [build_training_set(p, horizon, pv_capacity, wind_capacity, load_scale) for p in parts]
    cond = np.concatenate([c for c, _ in built])
    target = np.concatenate([x for _, x in built])

    mu = target.mean(axis=(0, 2))
    sigma = target.std(axis=(0, 2)) + 1e-6
    x0 = ((target - mu[None, :, None]) / sigma[None, :, None]).reshape(len(target), -1)

    net = MLP([x0.shape[1] + cond.shape[1] + TIME_EMBED, hidden, hidden, x0.shape[1]], rng)
    optimiser = Adam(net.params, lr=lr)

    betas = beta_schedule(n_steps, beta_range)
    abar = np.cumprod(1.0 - betas)
    embeddings = np.stack([_time_embedding(s) for s in range(n_steps)])

    n_batches = max(1, len(x0) // batch_size)
    for epoch in range(epochs):
        order = rng.permutation(len(x0))
        total = 0.0
        for b in range(n_batches):
            idx = order[b * batch_size : (b + 1) * batch_size]
            steps = rng.integers(0, n_steps, len(idx))
            noise = rng.normal(0.0, 1.0, (len(idx), x0.shape[1]))
            a = abar[steps][:, None]
            noisy = np.sqrt(a) * x0[idx] + np.sqrt(1.0 - a) * noise

            inputs = np.concatenate([noisy, cond[idx], embeddings[steps]], axis=1)
            pred, cache = net.forward(inputs)
            residual = pred - noise
            total += float(np.mean(residual**2))
            grad = 2.0 * residual / residual.size
            dW, db = net.backward(cache, grad)
            optimiser.step(net.params, dW + db)
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:3d}  denoising loss {total / n_batches:.4f}", flush=True)

    return DiffusionModel(
        net, horizon, n_steps, mu, sigma, pv_capacity, wind_capacity, load_scale, tuple(beta_range)
    )


# --------------------------------------------------------------------------- #
# forecaster
# --------------------------------------------------------------------------- #


class DiffusionForecaster:
    name = "diffusion"

    def __init__(self, model: DiffusionModel, seed: int = 0, n_denoise_steps: int | None = None):
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.n_denoise_steps = n_denoise_steps  # default for predict(); None = full chain

    @classmethod
    def from_file(cls, path: str | Path, seed: int = 0, n_denoise_steps: int | None = None) -> "DiffusionForecaster":
        return cls(DiffusionModel.load(path), seed, n_denoise_steps)

    def condition(self, ctx: ForecastContext) -> np.ndarray:
        """Inference-side condition vector: only slices ``ctx``, computes nothing.

        Training lags are steps ``t-LAGS .. t-1``.  ``ctx.history_last_step``
        says where the caller's history ends, so the same window is taken
        whether or not step t's measurement is already in it (simulator: yes).
        """
        m = self.model
        newer = ctx.history_last_step - (ctx.t - 1)  # samples after t-1 to skip
        if newer < 0:
            raise ValueError(f"history ends at step {ctx.history_last_step}, need at least t-1 = {ctx.t - 1}")
        lags = lambda h: np.asarray(h, dtype=float)[len(h) - newer - LAGS : len(h) - newer]
        if ctx.weather is not None:
            cloud = np.asarray(ctx.weather["cloud"], dtype=float)
        else:  # NWP feed down - persist the observed clear-sky index as "cloud"
            cloud = np.full(ctx.horizon, (1.0 - recent_clearsky_index(ctx)) / 0.8)
        return build_condition(
            hour_of_year=ctx.hour_of_year,
            clearsky_kw=ctx.clearsky_kw,
            cloud=cloud,
            pv_lags_kw=lags(ctx.pv_history),
            clearsky_lags_kw=lags(ctx.clearsky_history),
            load_lags_kw=lags(ctx.load_history),
            wind_lags_kw=lags(ctx.wind_history),
            pv_capacity=m.pv_capacity,
            load_scale=m.load_scale,
            wind_capacity=m.wind_capacity,
        )

    def predict(
        self,
        ctx: ForecastContext,
        n_scenarios: int,
        use_condition: bool = True,
        n_denoise_steps: int | None = None,
    ) -> Scenarios:
        m = self.model
        if ctx.horizon != m.horizon:
            raise ValueError(f"model was trained for horizon {m.horizon}, got {ctx.horizon}")
        cond = self.condition(ctx)
        if n_denoise_steps is None:
            n_denoise_steps = self.n_denoise_steps

        raw = m.sample(cond, n_scenarios, self.rng, use_condition=use_condition, n_denoise_steps=n_denoise_steps)
        pv = np.clip(raw[:, 0, :], 0.0, 1.2) * ctx.clearsky_kw[None, :]
        load = np.maximum(raw[:, 1, :] * m.load_scale, 0.0)
        wind = np.clip(raw[:, 2, :] * m.wind_capacity, 0.0, ctx.wind_capacity_kw)
        return Scenarios(pv, wind, load, self.name)
