"""Reference / baseline transforms. Honest comparators."""

from __future__ import annotations

import numpy as np
from scipy.fft import fft, dct


def fft_signature(x: np.ndarray, k: int = 32) -> np.ndarray:
    spec = np.abs(fft(x))[:len(x) // 2]
    if len(spec) >= k:
        return spec[:k]
    out = np.zeros(k)
    out[:len(spec)] = spec
    return out


def dct_signature(x: np.ndarray, k: int = 32) -> np.ndarray:
    return dct(x, norm="ortho")[:k]


def pca_signature(X: np.ndarray, k: int = 32) -> np.ndarray:
    """Project a 2-d array (T, n) to its top-k principal components, then
    summarise by mean and std per component, concatenated."""
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:k].T
    return np.concatenate([Z.mean(axis=0), Z.std(axis=0)])


def histogram_signature(x: np.ndarray, bins: int = 32) -> np.ndarray:
    h, _ = np.histogram(x, bins=bins, density=True)
    return h


def autocorr_signature(x: np.ndarray, lags: int = 32) -> np.ndarray:
    x = x - x.mean()
    var = (x * x).mean() + 1e-12
    return np.array([(x[:-l] * x[l:]).mean() / var for l in range(1, lags + 1)])
