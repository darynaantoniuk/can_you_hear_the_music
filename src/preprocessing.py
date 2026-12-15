from __future__ import annotations

import mne
import numpy as np
from scipy import signal


def design_fir_bandpass(fs: float, l_freq: float, h_freq: float, fir_design: str = "firwin") -> np.ndarray:
    """FIR band-pass kernel."""
    return mne.filter.create_filter(None, fs, l_freq, h_freq, method="fir", fir_design=fir_design,
                                    phase="zero", verbose="ERROR")


def design_iir_bandpass(fs: float, l_freq: float, h_freq: float, order: int) -> np.ndarray:
    """Butterworth band-pass filter (second-order sections)."""
    return signal.butter(order, [l_freq, h_freq], btype="bandpass", fs=fs, output="sos")


def filter_fir(data: np.ndarray, fs: float, cfg: dict) -> np.ndarray:
    """Notch and band-pass with FIR filters (zero phase)."""
    data = data.astype(np.float64, copy=True)
    data = mne.filter.notch_filter(data, fs, freqs=[cfg["notch_hz"]], method="fir",
                                   fir_design=cfg["filters"]["fir_design"], phase="zero", verbose="ERROR")
    lo, hi = cfg["bandpass"]
    return mne.filter.filter_data(data, fs, lo, hi, method="fir", fir_design=cfg["filters"]["fir_design"],
                                  phase="zero", verbose="ERROR")


def filter_iir(data: np.ndarray, fs: float, cfg: dict) -> np.ndarray:
    """Notch and band-pass with IIR filters (zero phase)."""
    b, a = signal.iirnotch(cfg["notch_hz"], Q=30, fs=fs)
    data = signal.filtfilt(b, a, data, axis=-1)
    sos = design_iir_bandpass(fs, *cfg["bandpass"], cfg["filters"]["iir_order"])
    return signal.sosfiltfilt(sos, data, axis=-1)


def average_reference(data: np.ndarray) -> np.ndarray:
    """Re-reference to the average of all channels."""
    return data - data.mean(axis=0, keepdims=True)


def crop(data: np.ndarray, fs: float, start_sec: float, minutes: float) -> np.ndarray:
    """Keep the given number of minutes from start_sec."""
    i0 = int(round(start_sec * fs))
    i1 = i0 + int(round(minutes * 60 * fs))
    return data[:, i0:min(i1, data.shape[1])]


def make_epochs(data: np.ndarray, fs: float, epoch_sec: float) -> np.ndarray:
    """Cut the signal into non-overlapping epochs."""
    n = int(round(epoch_sec * fs))
    n_ep = data.shape[1] // n
    return data[:, :n_ep * n].reshape(data.shape[0], n_ep, n).transpose(1, 0, 2)


def ptp_keep_mask(epochs: np.ndarray, threshold_v: float) -> np.ndarray:
    """True for epochs with peak-to-peak amplitude below the threshold."""
    ptp = epochs.max(axis=-1) - epochs.min(axis=-1)
    return np.all(ptp < threshold_v, axis=1)


def preprocess(data: np.ndarray, fs: float, cfg: dict, own_filter: bool) -> dict:
    """Preprocess one recording: filter (optional), average reference, crop, epochs, rejection."""
    duration_sec = data.shape[1] / fs
    if own_filter:
        data = filter_fir(data, fs, cfg)
    data = average_reference(data)
    data = crop(data, fs, cfg["crop_start_sec"], cfg["crop_minutes"])
    epochs = make_epochs(data, fs, cfg["epoch_sec"])
    thr = cfg["reject_ptp_uv"]
    keep = ptp_keep_mask(epochs, thr * 1e-6)
    frac_main = keep.mean()
    excluded = False
    if frac_main < cfg["min_valid_epoch_frac"]:
        thr = cfg["reject_ptp_uv"] * cfg["relaxed_reject_factor"]
        keep = ptp_keep_mask(epochs, thr * 1e-6)
        if keep.mean() < cfg["min_valid_epoch_frac"]:
            excluded = True
            keep = np.zeros_like(keep)
    ptp_uv = (epochs.max(axis=-1) - epochs.min(axis=-1)).max(axis=1) * 1e6
    return {"epochs": epochs.astype(np.float32), "keep": keep, "ptp_uv": ptp_uv.astype(np.float32),
            "duration_sec": duration_sec, "threshold_uv": thr, "frac_valid_main": frac_main,
            "excluded": excluded}


def valid_runs(keep: np.ndarray) -> list[tuple[int, int]]:
    """Start and stop indices of runs of consecutive kept epochs."""
    runs, start = [], None
    for i, k in enumerate(keep):
        if k and start is None:
            start = i
        elif not k and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(keep)))
    return runs


def continuous(epochs: np.ndarray) -> np.ndarray:
    """Join epochs back into one continuous signal."""
    return epochs.transpose(1, 0, 2).reshape(epochs.shape[1], -1)
