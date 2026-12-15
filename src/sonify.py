from __future__ import annotations

import numpy as np
from scipy import signal


def highpass(x: np.ndarray, fs: float, f_hz: float, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, f_hz, btype="highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def bandpass(x: np.ndarray, fs: float, band: list[float], order: int = 4) -> np.ndarray:
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def rms_normalize(x: np.ndarray, target_rms: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x ** 2)) * target_rms


def fade(x: np.ndarray, fs_out: float, fade_ms: float) -> np.ndarray:
    """Fade in and out."""
    n = int(round(fade_ms / 1000 * fs_out))
    if n < 2 or 2 * n > x.size:
        return x
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    y = x.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def to_standard_rate(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """Resample to a standard audio rate."""
    g = np.gcd(int(fs_in), int(fs_out))
    return signal.resample_poly(x, fs_out // g, fs_in // g)


def ssb_shift(x: np.ndarray, fs: float, fs_audio: int, f0: float) -> np.ndarray:
    """Shift all frequencies by f0 (single-sideband modulation)."""
    g = np.gcd(int(fs), int(fs_audio))
    y = signal.resample_poly(x, fs_audio // g, int(fs) // g)
    t = np.arange(y.size) / fs_audio
    return np.real(signal.hilbert(y) * np.exp(1j * 2 * np.pi * f0 * t))


def phase_only(x: np.ndarray) -> np.ndarray:
    """Keep the phase of a narrow-band signal and drop its amplitude changes."""
    return np.cos(np.angle(signal.hilbert(x)))
