from __future__ import annotations

import warnings

import numpy as np
from specparam import SpectralModel

FEATURE_KEYS = ["offset", "knee", "exponent", "r2", "error", "n_peaks", "fit_ok",
                "alpha_peak_present", "alpha_cf", "alpha_pw", "alpha_bw",
                "theta_peak_present", "theta_cf", "theta_pw", "theta_bw"]


def make_model(cfg: dict, aperiodic_mode: str | None = None) -> SpectralModel:
    sp = cfg["specparam"]
    return SpectralModel(peak_width_limits=sp["peak_width_limits"], max_n_peaks=sp["max_n_peaks"],
                         min_peak_height=sp["min_peak_height"],
                         aperiodic_mode=aperiodic_mode or sp["aperiodic_mode"], verbose=False)


def _pick_peak(peaks: np.ndarray, rng: list[float], exclude_cf: float = np.nan) -> np.ndarray | None:
    """Highest peak with centre frequency in a range."""
    if peaks.size == 0:
        return None
    peaks = np.atleast_2d(peaks)
    m = (peaks[:, 0] >= rng[0]) & (peaks[:, 0] <= rng[1]) & np.isfinite(peaks[:, 0])
    if np.isfinite(exclude_cf):
        m &= ~np.isclose(peaks[:, 0], exclude_cf)
    if not np.any(m):
        return None
    cand = peaks[m]
    return cand[np.argmax(cand[:, 1])]


def fit_one(freqs: np.ndarray, psd: np.ndarray, cfg: dict, aperiodic_mode: str | None = None,
            freq_range: list[float] | None = None, return_model: bool = False):
    """Fit specparam to one spectrum and return its features."""
    sp = cfg["specparam"]
    mode = aperiodic_mode or sp["aperiodic_mode"]
    freq_range = freq_range or sp["freq_range"]
    out = {k: np.nan for k in FEATURE_KEYS}
    fm = make_model(cfg, mode)
    if not np.all(np.isfinite(psd)) or np.any(psd[(freqs >= freq_range[0]) & (freqs <= freq_range[1])] <= 0):
        out["fit_ok"] = False
        return (out, None) if return_model else out
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fm.fit(freqs, psd, freq_range)
        met = fm.results.metrics.results
        out["r2"] = float(met["gof_rsquared"])
        out["error"] = float(met["error_mae"])
    except Exception:  # noqa: BLE001 - a failed fit becomes NaN, logged by the caller
        out["fit_ok"] = False
        return (out, None) if return_model else out

    ok = np.isfinite(out["r2"]) and out["r2"] >= sp["min_r2"]
    out["fit_ok"] = bool(ok)
    if not ok:
        return (out, fm) if return_model else out

    ap = fm.get_params("aperiodic")
    out["offset"] = float(ap[0])
    out["exponent"] = float(ap[-1])
    out["knee"] = float(ap[1]) if mode == "knee" else np.nan
    peaks = np.atleast_2d(fm.get_params("periodic"))
    peaks = peaks[np.all(np.isfinite(peaks), axis=1)] if peaks.size else peaks
    out["n_peaks"] = int(peaks.shape[0]) if peaks.size else 0
    a = _pick_peak(peaks, cfg["alpha_search"])
    out["alpha_peak_present"] = a is not None
    if a is not None:
        out["alpha_cf"], out["alpha_pw"], out["alpha_bw"] = map(float, a)
    t = _pick_peak(peaks, cfg["theta_search"], exclude_cf=out["alpha_cf"])
    out["theta_peak_present"] = t is not None
    if t is not None:
        out["theta_cf"], out["theta_pw"], out["theta_bw"] = map(float, t)
    return (out, fm) if return_model else out


def flattened(fm: SpectralModel) -> tuple[np.ndarray, np.ndarray]:
    """Log spectrum minus the aperiodic fit."""
    f = fm.data.freqs
    flat = fm.data.power_spectrum - fm.results.model.get_component("aperiodic", space="log")
    return f, flat


def flat_band_features(f: np.ndarray, flat: np.ndarray, cfg: dict) -> dict:
    """Band power relative to the aperiodic background."""
    lin = 10.0 ** flat
    out = {}
    lo_fit, hi_fit = f[0], f[-1]
    for b, (lo, hi) in cfg["bands"].items():
        m = (f >= max(lo, lo_fit)) & (f < min(hi, hi_fit + 1e-9))
        out[f"flat_{b}"] = float(lin[m].mean()) if m.any() else np.nan
    out["flat_theta_alpha"] = out["flat_theta"] / out["flat_alpha"]
    return out


def synth_spectrum(freqs: np.ndarray, offset: float, exponent: float, peaks: list[tuple[float, float, float]],
                   noise_sd: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic spectrum: 1/f background, Gaussian peaks and noise."""
    logp = offset - exponent * np.log10(freqs)
    for cf, pw, bw in peaks:
        sd = bw / 2
        logp = logp + pw * np.exp(-(freqs - cf) ** 2 / (2 * sd ** 2))
    logp = logp + rng.normal(0, noise_sd, freqs.size)
    return 10.0 ** logp


def validate_synthetic(cfg: dict, n_per_cell: int = 20) -> "list[dict]":
    """Check that specparam recovers known parameters of synthetic spectra."""
    rng = np.random.default_rng(cfg["seed"])
    df = 1.0 / cfg["welch"]["window_sec"]
    freqs = np.arange(df, 60 + df / 2, df)
    rows = []
    for exponent in (0.8, 1.2, 1.6, 2.0):
        for cf in (7.0, 8.5, 10.0, 11.5):
            for pw in (0.3, 0.8):
                for noise in (0.02, 0.05):
                    for _ in range(n_per_cell):
                        true = dict(offset=1.0, exponent=exponent, alpha_cf=cf, alpha_pw=pw, alpha_bw=2.5)
                        p = synth_spectrum(freqs, 1.0, exponent, [(cf, pw, 2.5), (20.0, 0.15, 4.0)], noise, rng)
                        est = fit_one(freqs, p, cfg)
                        rows.append({"noise_sd": noise, **{f"true_{k}": v for k, v in true.items()},
                                     **{f"est_{k}": est[k] for k in ("offset", "exponent", "alpha_cf",
                                                                     "alpha_pw", "alpha_bw", "r2")},
                                     "fit_ok": est["fit_ok"], "alpha_found": est["alpha_peak_present"]})
    for exponent in (0.8, 1.2, 1.6, 2.0):
        for _ in range(n_per_cell):
            p = synth_spectrum(freqs, 1.0, exponent, [], 0.02, rng)
            est = fit_one(freqs, p, cfg)
            rows.append({"noise_sd": 0.02, "true_offset": 1.0, "true_exponent": exponent, "true_alpha_cf": np.nan,
                         "true_alpha_pw": 0.0, "true_alpha_bw": np.nan,
                         **{f"est_{k}": est[k] for k in ("offset", "exponent", "alpha_cf", "alpha_pw",
                                                         "alpha_bw", "r2")},
                         "fit_ok": est["fit_ok"], "alpha_found": est["alpha_peak_present"]})
    return rows


def fit_participant(freqs: np.ndarray, psd: np.ndarray, cfg: dict, channels: list[str],
                    region_idx: dict, aperiodic_mode: str | None = None,
                    freq_range: list[float] | None = None, fit_channels: bool = True) -> tuple[list[dict], dict]:
    """Fit specparam to all channels and regions of one participant."""
    rows, flats = [], {}
    if fit_channels:
        for i, ch in enumerate(channels):
            rows.append({"target": ch, **fit_one(freqs, psd[i], cfg, aperiodic_mode, freq_range)})
    for r, idx in region_idx.items():
        res, fm = fit_one(freqs, psd[idx].mean(axis=0), cfg, aperiodic_mode, freq_range, return_model=True)
        rows.append({"target": f"region:{r}", **res})
        if res["fit_ok"] and fm is not None:
            flats[r] = flattened(fm)
    return rows, flats


def synth_spectrum_ap(freqs: np.ndarray, aperiodic: dict, peaks: list[tuple[float, float, float]],
                      noise_sd: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic spectrum with a fixed or knee background."""
    if aperiodic["mode"] == "knee":
        logp = aperiodic["offset"] - np.log10(aperiodic["knee"] + freqs ** aperiodic["exponent"])
    else:
        logp = aperiodic["offset"] - aperiodic["exponent"] * np.log10(freqs)
    for cf, pw, bw in peaks:
        logp = logp + pw * np.exp(-(freqs - cf) ** 2 / (2 * (bw / 2) ** 2))
    return 10.0 ** (logp + rng.normal(0, noise_sd, freqs.size))
