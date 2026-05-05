"""Deterministic synthetic datasets. Reproducible by seed; no external fetch."""

from __future__ import annotations

import numpy as np


def lorenz(n: int = 4000, dt: float = 0.01, sigma=10.0, rho=28.0, beta=8/3, seed: int = 0):
    rng = np.random.default_rng(seed)
    x, y, z = rng.standard_normal(3)
    out = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        x += dt * dx
        y += dt * dy
        z += dt * dz
        out[i] = (x, y, z)
    return out


def mackey_glass(n: int = 4000, tau: int = 17, seed: int = 0):
    rng = np.random.default_rng(seed)
    hist = list(rng.uniform(0.5, 1.2, size=tau + 1))
    out = []
    for _ in range(n):
        x_t = hist[-1]
        x_tau = hist[-tau - 1]
        x_next = x_t + (0.2 * x_tau / (1 + x_tau ** 10) - 0.1 * x_t)
        hist.append(x_next)
        if len(hist) > tau + 2:
            hist.pop(0)
        out.append(x_next)
    return np.asarray(out, dtype=np.float64)


def sinusoid_mixture(n: int = 4000, k: int = 5, noise: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 50, n)
    freqs = rng.uniform(0.5, 5.0, size=k)
    phases = rng.uniform(0, 2 * np.pi, size=k)
    sig = np.zeros_like(t)
    for f, p in zip(freqs, phases):
        sig += np.sin(2 * np.pi * f * t + p)
    sig /= k
    sig += noise * rng.standard_normal(n)
    return sig


def gaussian_mixture(n: int = 1000, k: int = 4, d: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, d)) * 5
    labels = rng.integers(0, k, size=n)
    pts = centers[labels] + rng.standard_normal((n, d))
    return pts, labels


def rule30(steps: int = 256, width: int = 257, seed: int = 0):
    rng = np.random.default_rng(seed)
    state = rng.integers(0, 2, size=width).astype(np.uint8)
    state[width // 2] = 1
    out = np.zeros((steps, width), dtype=np.uint8)
    for s in range(steps):
        out[s] = state
        left = np.roll(state, 1)
        right = np.roll(state, -1)
        state = left ^ (state | right)  # rule 30
    return out


def random_walk(n: int = 4000, d: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal((n, d)), axis=0).squeeze()
