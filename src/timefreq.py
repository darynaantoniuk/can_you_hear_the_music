from __future__ import annotations

import mne
import numpy as np
from scipy import signal

from .spectral import band_power, iaf_peak


def stft_power(x: np.ndarray, fs: float, window_sec: float, overlap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STFT power spectrogram."""
    n = int(round(window_sec * fs))
    f, t, S = signal.spectrogram(x, fs=fs, window="hann", nperseg=n, noverlap=int(round(overlap * n)),
                                 detrend="constant", scaling="density")
    return f, t, S


def cwt_morlet_power(x: np.ndarray, fs: float, freqs: np.ndarray, n_cycles: np.ndarray) -> np.ndarray:
    """Morlet wavelet power."""
    p = mne.time_frequency.tfr_array_morlet(x[None, None, :], sfreq=fs, freqs=freqs, n_cycles=n_cycles,
                                            output="power", verbose="ERROR")
    return p[0, 0]


def alpha_stability(epochs: np.ndarray, keep: np.ndarray, fs: float, post_idx: list[int], cfg: dict) -> dict:
    """Variability of IAF and alpha power across epochs."""
    ep = epochs[keep][:, post_idx, :].astype(np.float64) * 1e6
    if ep.shape[0] < 2:
        return {"iaf_sd_epochs": np.nan, "alpha_power_cv_epochs": np.nan, "iaf_mean_epochs": np.nan,
                "n_epochs_timefreq": int(ep.shape[0])}
    f, p = signal.periodogram(ep, fs=fs, window="hann", detrend="constant", axis=-1)
    p = p.mean(axis=1)
    iafs = np.array([iaf_peak(f, pe, cfg["alpha_search"])[0] for pe in p])
    ap = band_power(f, p, *cfg["bands"]["alpha"])
    return {"iaf_sd_epochs": float(np.std(iafs, ddof=1)), "alpha_power_cv_epochs": float(ap.std(ddof=1) / ap.mean()),
            "iaf_mean_epochs": float(iafs.mean()), "n_epochs_timefreq": int(ep.shape[0])}
