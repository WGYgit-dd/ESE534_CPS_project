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


def _condition(
    clearsky: np.ndarray,
    cloud: np.ndarray,
    k_lags: np.ndarray,
    load_lags: np.ndarray,
    wind_lags: np.ndarray,
    hour: float,
    pv_capacity: float,
) -> np.ndarray:
    """Pack everything the model may condition on into one vector."""
    return np.concatenate(
        [
            clearsky / max(pv_capacity, 1e-6),
            cloud,
            k_lags,
            load_lags,
            wind_lags,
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

    @property
    def betas(self) -> np.ndarray:
        return np.linspace(1e-4, 0.02, self.n_steps)

    def save(self, path: str | Path) -> None:
        arrays = {f"W{i}": W for i, W in enumerate(self.net.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.net.b)})
        np.savez(
            path,
            meta=np.array([self.horizon, self.n_steps, len(self.net.W)]),
            scales=np.array([self.pv_capacity, self.wind_capacity, self.load_scale]),
            mu=self.mu,
            sigma=self.sigma,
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
        return DiffusionModel(net, horizon, n_steps, z["mu"], z["sigma"], pv_cap, wind_cap, load_scale)

    # -- sampling ---------------------------------------------------------- #

    def sample(self, cond: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """Ancestral DDPM sampling; returns ``(n, 3, horizon)`` denormalised."""
        betas = self.betas
        alphas = 1.0 - betas
        abar = np.cumprod(alphas)
        cond_batch = np.tile(cond, (n, 1))
        x = rng.normal(0.0, 1.0, (n, 3 * self.horizon))

        for step in reversed(range(self.n_steps)):
            temb = np.tile(_time_embedding(step), (n, 1))
            eps, _ = self.net.forward(np.concatenate([x, cond_batch, temb], axis=1))
            mean = (x - betas[step] / np.sqrt(1.0 - abar[step]) * eps) / np.sqrt(alphas[step])
            if step > 0:
                var = betas[step] * (1.0 - abar[step - 1]) / (1.0 - abar[step])
                x = mean + np.sqrt(var) * rng.normal(0.0, 1.0, x.shape)
            else:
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
        conds.append(
            _condition(
                dataset.clearsky_kw[t : t + horizon],
                weather["cloud"],
                k_index[t - LAGS : t],
                load_n[t - LAGS : t],
                wind_n[t - LAGS : t],
                float(dataset.hour_of_year[t] % 24),
                pv_capacity,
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

    betas = np.linspace(1e-4, 0.02, n_steps)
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

    return DiffusionModel(net, horizon, n_steps, mu, sigma, pv_capacity, wind_capacity, load_scale)


# --------------------------------------------------------------------------- #
# forecaster
# --------------------------------------------------------------------------- #


class DiffusionForecaster:
    name = "diffusion"

    def __init__(self, model: DiffusionModel, seed: int = 0):
        self.model = model
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_file(cls, path: str | Path, seed: int = 0) -> "DiffusionForecaster":
        return cls(DiffusionModel.load(path), seed)

    def predict(self, ctx: ForecastContext, n_scenarios: int) -> Scenarios:
        m = self.model
        if ctx.horizon != m.horizon:
            raise ValueError(f"model was trained for horizon {m.horizon}, got {ctx.horizon}")

        if ctx.weather is not None:
            cloud = np.asarray(ctx.weather["cloud"], dtype=float)
        else:  # NWP feed down - persist the observed clear-sky index as "cloud"
            cloud = np.full(ctx.horizon, (1.0 - recent_clearsky_index(ctx)) / 0.8)

        k_lags = _clear_sky_index(
            ctx.pv_history[-m.horizon:], ctx.clearsky_history[-m.horizon:], m.pv_capacity
        )[-LAGS:]
        cond = _condition(
            ctx.clearsky_kw,
            np.clip(cloud, 0.0, 1.0),
            k_lags,
            ctx.load_history[-LAGS:] / max(m.load_scale, 1e-6),
            ctx.wind_history[-LAGS:] / max(m.wind_capacity, 1e-6),
            float((ctx.t * ctx.dt_hours) % 24),
            m.pv_capacity,
        )

        raw = m.sample(cond, n_scenarios, self.rng)
        pv = np.clip(raw[:, 0, :], 0.0, 1.2) * ctx.clearsky_kw[None, :]
        load = np.maximum(raw[:, 1, :] * m.load_scale, 0.0)
        wind = np.clip(raw[:, 2, :] * m.wind_capacity, 0.0, ctx.wind_capacity_kw)
        return Scenarios(pv, wind, load, self.name)
