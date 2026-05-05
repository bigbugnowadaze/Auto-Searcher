"""Falsification harness.

The "candidate" we attack is the reservoir-Wasserstein hybrid signature:
project a 1-d signal into reservoir state space, then summarize by
quantiles along random unit projections. We compare it against:

  * raw reservoir-state quantile (drop the projection step)
  * raw projection quantile (drop the reservoir step)
  * FFT magnitude
  * DCT
  * autocorrelation

Discrimination test: build signatures for several known generators (Lorenz,
Mackey-Glass, sinusoid mixture, random walk, white noise). For each
signature, run a 1-NN leave-one-out classifier across many seeds and
measure accuracy. A signature wins if its accuracy strictly exceeds every
baseline by a margin and survives noise injection (stability).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np

from . import baselines, datasets, mechanisms


GENERATORS: List[Tuple[str, Callable[[int], np.ndarray]]] = [
    ("lorenz_x",       lambda s: datasets.lorenz(2000, seed=s)[:, 0]),
    ("mackey_glass",   lambda s: datasets.mackey_glass(2000, seed=s)),
    ("sinusoid",       lambda s: datasets.sinusoid_mixture(2000, seed=s)),
    ("random_walk",    lambda s: datasets.random_walk(2000, seed=s)),
    ("white_noise",    lambda s: np.random.default_rng(s).standard_normal(2000)),
    ("rule30_row",     lambda s: datasets.rule30(64, 257, seed=s)[-1].astype(float) * 2 - 1),
]


def _zscore(x):
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    if s < 1e-12:
        return x - x.mean()
    return (x - x.mean()) / s


def build_signature_set(sig_fn, seeds_per_gen: int = 6, noise: float = 0.0):
    """Return X (n, d), y (n,) using ``sig_fn`` to encode each series."""
    X, y = [], []
    rng_noise = np.random.default_rng(12345)
    for cls, (name, gen) in enumerate(GENERATORS):
        for s in range(seeds_per_gen):
            x = gen(s)
            x = _zscore(x)
            if noise > 0:
                x = x + noise * rng_noise.standard_normal(len(x))
            sig = sig_fn(x)
            X.append(np.asarray(sig, dtype=np.float64).ravel())
            y.append(cls)
    # Pad to common length (shouldn't be needed, but safe).
    L = max(len(v) for v in X)
    Xp = np.zeros((len(X), L))
    for i, v in enumerate(X):
        Xp[i, :len(v)] = v
    return Xp, np.asarray(y)


def loo_1nn_accuracy(X: np.ndarray, y: np.ndarray) -> float:
    # Standardize per-feature before distance to avoid scale tyranny.
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-9
    Z = (X - mu) / sd
    n = len(Z)
    correct = 0
    for i in range(n):
        d = np.sum((Z - Z[i]) ** 2, axis=1)
        d[i] = np.inf
        j = int(np.argmin(d))
        correct += int(y[j] == y[i])
    return correct / n


SIGNATURE_FUNCTIONS = {
    "candidate_resW": lambda x: mechanisms.reservoir_wasserstein_signature(x, n_res=64, n_proj=32),
    "ablate_proj":    lambda x: np.quantile(mechanisms.EchoStateReservoir(n_res=64).states(x),
                                             np.linspace(0, 1, 16), axis=0).T.ravel(),
    "ablate_reservoir": lambda x: _proj_only_quantiles(x, n_proj=32),
    "fft_mag":        lambda x: baselines.fft_signature(x, k=64),
    "dct":            lambda x: baselines.dct_signature(x, k=64),
    "autocorr":       lambda x: baselines.autocorr_signature(x, lags=64),
    "ordinal_hist":   lambda x: _ordinal_hist(x, order=4),
}


def _proj_only_quantiles(x, n_proj=32, seed=0):
    rng = np.random.default_rng(seed)
    # Embed 1-d signal as overlapping windows, then project.
    win = 32
    if len(x) < win + 1:
        return np.zeros(16 * n_proj)
    W = np.lib.stride_tricks.sliding_window_view(x, win)
    thetas = rng.standard_normal((n_proj, win))
    thetas /= np.linalg.norm(thetas, axis=1, keepdims=True)
    P = W @ thetas.T
    qs = np.linspace(0, 1, 16)
    return np.quantile(P, qs, axis=0).T.ravel()


def _ordinal_hist(x, order=4):
    import math
    codes = mechanisms.ordinal_encode(x, order=order)
    n_codes = int(math.factorial(order))
    h = np.bincount(codes, minlength=n_codes).astype(float)
    return h / (h.sum() + 1e-9)


@dataclass
class FalsifyReport:
    accuracies: Dict[str, float] = field(default_factory=dict)
    accuracies_noisy: Dict[str, float] = field(default_factory=dict)
    runtime_s: Dict[str, float] = field(default_factory=dict)
    candidate: str = "candidate_resW"

    def summarize(self) -> Dict[str, float]:
        cand = self.accuracies.get(self.candidate, 0.0)
        cand_noisy = self.accuracies_noisy.get(self.candidate, 0.0)
        best_baseline = max(
            (a for k, a in self.accuracies.items() if k != self.candidate),
            default=0.0,
        )
        margin = cand - best_baseline
        stability = (cand_noisy / cand) if cand > 0 else 0.0
        return {
            "candidate_acc": cand,
            "candidate_acc_noisy": cand_noisy,
            "best_baseline_acc": best_baseline,
            "novelty_margin": margin,
            "stability": stability,
        }


def run_falsification(seeds_per_gen: int = 6, noise: float = 0.05) -> FalsifyReport:
    rep = FalsifyReport()
    for name, fn in SIGNATURE_FUNCTIONS.items():
        t0 = time.time()
        try:
            X, y = build_signature_set(fn, seeds_per_gen=seeds_per_gen, noise=0.0)
            acc = loo_1nn_accuracy(X, y)
            Xn, yn = build_signature_set(fn, seeds_per_gen=seeds_per_gen, noise=noise)
            acc_n = loo_1nn_accuracy(Xn, yn)
        except Exception as exc:
            acc, acc_n = float("nan"), float("nan")
            print(f"  [falsify] {name} FAILED: {type(exc).__name__}: {exc}")
        rep.accuracies[name] = acc
        rep.accuracies_noisy[name] = acc_n
        rep.runtime_s[name] = time.time() - t0
    return rep
