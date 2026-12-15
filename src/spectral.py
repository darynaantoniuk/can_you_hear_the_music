from __future__ import annotations

import numpy as np
from scipy import signal

from .preprocessing import valid_runs

V2_TO_UV2 = 1e12


def welch_runs(epochs: np.ndarray, keep: np.ndarray, fs: float, window_sec: float,
               overlap: float, window: str = "hann") -> tuple[np.ndarray, np.ndarray, int]:
    """Welch PSD over runs of consecutive clean epochs."""
    nperseg = int(round(window_sec * fs))
    noverlap = int(round(overlap * nperseg))
    step = nperseg - noverlap
    acc, n_win, freqs = None, 0, None
    for a, b in valid_runs(keep):
        seg = epochs[a:b].transpose(1, 0, 2).reshape(epochs.shape[1], -1).astype(np.float64)
        if seg.shape[1] < nperseg:
            continue
        w = 1 + (seg.shape[1] - nperseg) // step
        freqs, p = signal.welch(seg, fs=fs, window=window, nperseg=nperseg, noverlap=noverlap,
                                detrend="constant", scaling="density", average="mean", axis=-1)
        acc = p * w if acc is None else acc + p * w
        n_win += w
    if acc is None:
        freqs = np.fft.rfftfreq(nperseg, 1 / fs)
        return freqs, np.full((epochs.shape[1], freqs.size), np.nan), 0
    return freqs, acc / n_win * V2_TO_UV2, n_win


def band_mask(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (freqs >= lo) & (freqs < hi)


def band_power(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Absolute power in a frequency band."""
    df = freqs[1] - freqs[0]
    return psd[..., band_mask(freqs, lo, hi)].sum(axis=-1) * df


def iaf_peak(freqs: np.ndarray, psd: np.ndarray, rng: list[float]) -> tuple[float, bool]:
    """Peak frequency in a range and whether it lies on the edge."""
    m = (freqs >= rng[0]) & (freqs <= rng[1])
    if not np.any(np.isfinite(psd[m])):
        return np.nan, False
    f = freqs[m][np.nanargmax(psd[m])]
    return float(f), bool(np.isclose(f, rng[0]) or np.isclose(f, rng[1]))


def iaf_cog(freqs: np.ndarray, psd: np.ndarray, rng: list[float]) -> float:
    """Centre-of-gravity frequency in a range."""
    m = (freqs >= rng[0]) & (freqs <= rng[1])
    p = psd[m]
    if not np.all(np.isfinite(p)) or p.sum() <= 0:
        return np.nan
    return float((freqs[m] * p).sum() / p.sum())


def sef(freqs: np.ndarray, psd: np.ndarray, rng: list[float], pct: float) -> float:
    """Spectral edge frequency."""
    m = (freqs >= rng[0]) & (freqs <= rng[1])
    c = np.cumsum(psd[m])
    if not np.isfinite(c[-1]) or c[-1] <= 0:
        return np.nan
    return float(freqs[m][np.searchsorted(c, pct / 100 * c[-1])])


def spectrum_features(freqs: np.ndarray, psd: np.ndarray, cfg: dict) -> dict:
    """Band powers and ratios of one spectrum."""
    out = {}
    total = band_power(freqs, psd, *cfg["total_power_range"])
    for b, (lo, hi) in cfg["bands"].items():
        p = band_power(freqs, psd, lo, hi)
        out[f"abs_{b}"] = float(p)
        out[f"rel_{b}"] = float(p / total)
    out["theta_alpha"] = out["abs_theta"] / out["abs_alpha"]
    out["slow_fast"] = (out["abs_delta"] + out["abs_theta"]) / (out["abs_alpha"] + out["abs_beta"])
    out["sef95"] = sef(freqs, psd, cfg["total_power_range"], cfg["sef_percent"])
    return out


def individual_band_ratio(freqs: np.ndarray, psd: np.ndarray, iaf: float, cfg: dict) -> float:
    """Theta/alpha ratio with bands set around the IAF."""
    if not np.isfinite(iaf):
        return np.nan
    rb = cfg["robustness"]
    hw = rb["individual_alpha_halfwidth"]
    t0, t1 = rb["individual_theta"]
    alpha = band_power(freqs, psd, iaf - hw, iaf + hw)
    theta = band_power(freqs, psd, max(iaf + t0, freqs[1]), iaf + t1)
    return float(theta / alpha)


def pick_representatives(df, col: str, groups: list[str]) -> dict:
    """Participant closest to the group median, for each group."""
    out = {}
    for g in groups:
        d = df[(df["group"] == g) & df[col].notna()].sort_values("participant_id")
        dist = (d[col] - d[col].median()).abs()
        out[g] = d.loc[dist.idxmin(), "participant_id"]
    return out
