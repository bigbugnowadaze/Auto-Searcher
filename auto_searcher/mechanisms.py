"""Implementable mechanism prototypes.

Each mechanism is a self-contained function/class with a uniform interface:
    fit(X) -> self
    transform(X) -> Y
    reconstruct(Y) -> X_hat (when defined)

These are not metaphors. Every entry runs real numpy/scipy code so
falsification can compare numbers, not vibes.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.linalg import lstsq, pinv
from scipy.fft import fft, ifft
from scipy.linalg import hadamard


# ---------- Echo State Network (reservoir computing) -------------------
class EchoStateReservoir:
    """Tiny ESN. Encodes 1-d sequence to N-d state trajectory."""

    def __init__(self, n_res: int = 200, leak: float = 0.3, spectral_radius: float = 0.9,
                 input_scaling: float = 1.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        W = rng.standard_normal((n_res, n_res)) * 0.1
        # rescale to spectral radius
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        if eig > 0:
            W *= spectral_radius / eig
        self.W = W
        self.W_in = rng.standard_normal((n_res, 1)) * input_scaling
        self.leak = leak
        self.n_res = n_res
        self.W_out = None

    def states(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x).reshape(-1, 1)
        n = len(x)
        h = np.zeros((n, self.n_res))
        s = np.zeros(self.n_res)
        for t in range(n):
            s = (1 - self.leak) * s + self.leak * np.tanh(self.W @ s + self.W_in @ x[t])
            h[t] = s
        return h

    def fit_predict(self, x: np.ndarray, horizon: int = 1, washout: int = 100):
        h = self.states(x)
        H = h[washout:-horizon]
        y = x[washout + horizon:]
        # Tikhonov ridge
        lam = 1e-6
        self.W_out = lstsq(H.T @ H + lam * np.eye(self.n_res), H.T @ y, rcond=None)[0]
        y_hat = H @ self.W_out
        return y_hat, y


# ---------- Random Fourier Features ------------------------------------
class RandomFourierFeatures:
    """Rahimi & Recht 2007. Approximates RBF kernel via random projection."""

    def __init__(self, d_in: int, d_out: int = 256, gamma: float = 0.5, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((d_in, d_out)) * np.sqrt(2 * gamma)
        self.b = rng.uniform(0, 2 * np.pi, size=d_out)
        self.d_out = d_out

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.sqrt(2.0 / self.d_out) * np.cos(X @ self.W + self.b)


# ---------- Walsh-Hadamard transform -----------------------------------
def walsh_hadamard(x: np.ndarray) -> np.ndarray:
    n = 1 << int(np.ceil(np.log2(len(x))))
    pad = np.zeros(n)
    pad[:len(x)] = x
    H = hadamard(n)
    return (H @ pad) / np.sqrt(n)


def inverse_walsh_hadamard(y: np.ndarray, original_len: int) -> np.ndarray:
    n = len(y)
    H = hadamard(n)
    return ((H @ y) / np.sqrt(n))[:original_len]


# ---------- Symbolic dynamics: ordinal patterns ------------------------
def ordinal_encode(x: np.ndarray, order: int = 4) -> np.ndarray:
    """Bandt-Pompe permutation encoding. Returns int codes per window."""
    x = np.asarray(x).ravel()
    n = len(x) - order + 1
    codes = np.empty(n, dtype=np.int64)
    factor = np.array([math.factorial(i) for i in range(order, 0, -1)])
    for i in range(n):
        window = x[i:i + order]
        ranks = np.argsort(np.argsort(window))
        # Convert permutation to Lehmer code
        code = 0
        used = []
        for j, r in enumerate(ranks):
            smaller = sum(1 for u in used if u < r)
            code = code * (order - j) + (r - smaller)
            used.append(r)
        codes[i] = code
    return codes


# ---------- Sliced Wasserstein-1 distance ------------------------------
def sliced_wasserstein(X: np.ndarray, Y: np.ndarray, n_proj: int = 64,
                       seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    thetas = rng.standard_normal((n_proj, d))
    thetas /= np.linalg.norm(thetas, axis=1, keepdims=True)
    Xp = X @ thetas.T
    Yp = Y @ thetas.T
    Xp.sort(axis=0)
    Yp.sort(axis=0)
    n = min(len(X), len(Y))
    return float(np.mean(np.abs(Xp[:n] - Yp[:n])))


# ---------- Diffusion map (toy version) --------------------------------
def diffusion_map(X: np.ndarray, n_components: int = 2, eps: float = 1.0):
    n = X.shape[0]
    sq = np.sum(X * X, axis=1, keepdims=True)
    K = np.exp(-(sq + sq.T - 2 * X @ X.T) / (2 * eps))
    d = K.sum(axis=1)
    P = K / d[:, None]
    eigvals, eigvecs = np.linalg.eigh((P + P.T) / 2)
    idx = np.argsort(-eigvals)
    return eigvecs[:, idx[1:1 + n_components]] * eigvals[idx[1:1 + n_components]]


# ---------- Random binary embedding ------------------------------------
class RandomBinaryEmbedding:
    """Sign of random projection. Hamming distance approximates angular sim."""

    def __init__(self, d_in: int, d_out: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.P = rng.standard_normal((d_in, d_out))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X @ self.P > 0).astype(np.uint8)


# ---------- Reservoir-Wasserstein hybrid -------------------------------
def reservoir_wasserstein_signature(x: np.ndarray, n_res: int = 64,
                                    n_proj: int = 32, seed: int = 0) -> np.ndarray:
    """Project a 1-d signal into reservoir state space and summarize as a
    sliced empirical distribution. Specifically: sorted projections of the
    visited state cloud onto random unit vectors. The output is a fixed-size
    fingerprint of length ``n_proj * n_quantiles``.

    This is the *candidate hybrid mechanism* the loop will try to falsify
    against FFT magnitudes and ESN states alone.
    """
    esn = EchoStateReservoir(n_res=n_res, seed=seed)
    H = esn.states(x)  # (T, n_res)
    rng = np.random.default_rng(seed + 1)
    thetas = rng.standard_normal((n_proj, n_res))
    thetas /= np.linalg.norm(thetas, axis=1, keepdims=True)
    proj = H @ thetas.T  # (T, n_proj)
    # Quantile summary: 16 evenly spaced quantiles per projection.
    qs = np.linspace(0.0, 1.0, 16)
    sig = np.quantile(proj, qs, axis=0).T.ravel()
    return sig
