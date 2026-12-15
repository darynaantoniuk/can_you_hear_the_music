from __future__ import annotations

import antropy
import mne
import numpy as np
from scipy import signal


def spectral_entropy(freqs: np.ndarray, psd: np.ndarray, rng: list[float]) -> float:
    """Normalised spectral entropy (0 to 1) in a frequency range."""
    m = (freqs >= rng[0]) & (freqs <= rng[1])
    p = psd[m]
    if not np.all(np.isfinite(p)) or p.sum() <= 0:
        return np.nan
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / np.log2(m.sum()))


def sample_entropy(x: np.ndarray, order: int, r_factor: float) -> float:
    v = antropy.sample_entropy(x, order=order, tolerance=r_factor * np.std(x))
    return float(v) if np.isfinite(v) else np.nan


def perm_entropy(x: np.ndarray, order: int, delay: int) -> float:
    return float(antropy.perm_entropy(x, order=order, delay=delay, normalize=True))


def dfa_exponent(x: np.ndarray, fs: float, min_win_sec: float, max_win_sec: float, n_windows: int,
                 overlap: float) -> tuple[float, np.ndarray, np.ndarray]:
    """DFA exponent: slope of log F(n) vs log n."""
    y = np.cumsum(x - x.mean())
    sizes = np.unique(np.round(np.logspace(np.log10(min_win_sec * fs), np.log10(max_win_sec * fs),
                                           n_windows)).astype(int))
    F = []
    for n in sizes:
        step = max(1, int(n * (1 - overlap)))
        starts = np.arange(0, y.size - n + 1, step)
        segs = np.stack([y[s:s + n] for s in starts])
        t = np.arange(n)
        A = np.vstack([t, np.ones(n)]).T
        coef, *_ = np.linalg.lstsq(A, segs.T, rcond=None)
        resid = segs - (A @ coef).T
        F.append(np.sqrt(np.mean(resid ** 2)))
    F = np.array(F)
    slope = np.polyfit(np.log10(sizes), np.log10(F), 1)[0]
    return float(slope), sizes / fs, F


def alpha_envelope(x: np.ndarray, fs: float, band: list[float]) -> np.ndarray:
    """Amplitude envelope of the alpha band."""
    xf = mne.filter.filter_data(x.astype(np.float64), fs, band[0], band[1], method="fir", phase="zero",
                                fir_design="firwin", verbose="ERROR")
    return np.abs(signal.hilbert(xf))


def iaaft_surrogate(x: np.ndarray, n_iter: int, rng: np.random.Generator) -> np.ndarray:
    """IAAFT surrogate: same spectrum and amplitudes, no nonlinear structure."""
    amp = np.abs(np.fft.rfft(x))
    sorted_x = np.sort(x)
    y = rng.permutation(x)
    for _ in range(n_iter):
        Y = np.fft.rfft(y)
        y = np.fft.irfft(amp * np.exp(1j * np.angle(Y)), n=x.size)
        y = sorted_x[np.argsort(np.argsort(y))]
    return y
