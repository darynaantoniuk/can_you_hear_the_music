"""Preprocessing of raw data and derivatives, filter comparison and validation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

from src.io import META_COLS, read_eeg, read_participants  # noqa: E402
from src.plotting import GROUP_COLORS, GROUP_ORDER, mean_ci_line, save_fig, set_style  # noqa: E402
from src.preprocessing import (design_fir_bandpass, design_iir_bandpass, filter_fir,  # noqa: E402
                               filter_iir, preprocess)
from src.spectral import welch_runs  # noqa: E402
from src.utils import get_path, load_config, setup_logging  # noqa: E402


def epochs_dir(cfg: dict, source: str) -> Path:
    d = get_path(cfg, "interim") / f"epochs_{source}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_source(cfg: dict, parts: pd.DataFrame, source: str, force: bool, log) -> pd.DataFrame:
    raw_dir = get_path(cfg, "raw")
    out_dir = epochs_dir(cfg, source)
    rows = []
    for pid in parts["participant_id"]:
        f = out_dir / f"{pid}.npz"
        if f.exists() and not force:
            z = np.load(f)
            keep, ptp, n_ep, dur = z["keep"], z["ptp_uv"], z["epochs"].shape[0], float(z["duration_sec"])
            thr, frac_main, excl = float(z["threshold_uv"]), float(z["frac_valid_main"]), bool(z["excluded"])
        else:
            raw = read_eeg(raw_dir, pid, "raw" if source == "own" else "deriv", cfg)
            res = preprocess(raw.get_data(), cfg["fs"], cfg, own_filter=(source == "own"))
            np.savez(f, epochs=res["epochs"], keep=res["keep"], ptp_uv=res["ptp_uv"],
                     duration_sec=res["duration_sec"], threshold_uv=res["threshold_uv"],
                     frac_valid_main=res["frac_valid_main"], excluded=res["excluded"])
            keep, ptp, n_ep, dur = res["keep"], res["ptp_uv"], res["epochs"].shape[0], res["duration_sec"]
            thr, frac_main, excl = res["threshold_uv"], res["frac_valid_main"], res["excluded"]
            del raw, res
            log.info("[%s] %s: %d epochs, %d kept (%.0f%%), threshold %g uV%s", source, pid, n_ep, keep.sum(),
                     100 * keep.mean(), thr, " EXCLUDED" if excl else "")
        rows.append({"participant_id": pid, "source": source, "duration_min": dur / 60, "n_epochs": n_ep,
                     "n_kept": int(keep.sum()), "frac_rejected": 1 - keep.mean(),
                     "median_epoch_ptp_uv": float(np.median(ptp)),
                     "frac_valid_at_main_threshold": frac_main, "threshold_uv": thr,
                     "flag_low_valid": frac_main < cfg["min_valid_epoch_frac"], "excluded": excl})
    t2 = parts[META_COLS].merge(pd.DataFrame(rows), on="participant_id")
    t2.to_csv(get_path(cfg, "tables") / f"T2_rejection_{source}.csv", index=False)
    return t2


def summarize_t2(cfg: dict, log) -> None:
    tabs = []
    for s in ("deriv", "own"):
        p = get_path(cfg, "tables") / f"T2_rejection_{s}.csv"
        if p.exists():
            tabs.append(pd.read_csv(p))
    t2 = pd.concat(tabs)
    rows = []
    for (s, g), d in t2.groupby(["source", "group"], sort=False):
        rows.append({"source": s, "group": g, "N": len(d),
                     "epochs_per_participant_median": d["n_epochs"].median(),
                     "kept_median": d["n_kept"].median(), "kept_min": d["n_kept"].min(),
                     "frac_rejected_mean": d["frac_rejected"].mean(),
                     "frac_rejected_median": d["frac_rejected"].median(),
                     "frac_rejected_max": d["frac_rejected"].max(),
                     "n_flag_below_50pct_valid": int(d["flag_low_valid"].sum()),
                     "n_relaxed_threshold": int((d["threshold_uv"] > cfg["reject_ptp_uv"]).sum()),
                     "n_excluded": int(d["excluded"].sum())})
    summ = pd.DataFrame(rows)
    summ["group"] = pd.Categorical(summ["group"], GROUP_ORDER, ordered=True)
    summ = summ.sort_values(["source", "group"])
    summ.to_csv(get_path(cfg, "tables") / "T2_rejection_summary.csv", index=False)
    log.info("T2 summary:\n%s", summ.to_string(index=False))
    flagged = t2[t2["flag_low_valid"]]
    if len(flagged):
        log.warning("Participants with <%.0f%% valid epochs at the main threshold:\n%s", 100 * cfg["min_valid_epoch_frac"],
                    flagged[["participant_id", "group", "source", "frac_valid_at_main_threshold", "threshold_uv", "n_kept",
                             "excluded"]].to_string(index=False))


def figure_filters(cfg: dict, parts: pd.DataFrame, log) -> None:
    """Plot FIR vs IIR filter responses (F3)."""
    fs = cfg["fs"]
    lo, hi = cfg["bandpass"]
    h_fir = design_fir_bandpass(fs, lo, hi, cfg["filters"]["fir_design"])
    sos = design_iir_bandpass(fs, lo, hi, cfg["filters"]["iir_order"])
    n_fft = 2 ** 16
    w, H_fir = signal.freqz(h_fir, worN=n_fft, fs=fs)
    _, H_iir = signal.sosfreqz(sos, worN=n_fft, fs=fs)
    mag_fir = np.abs(H_fir)
    mag_iir2 = np.abs(H_iir) ** 2
    delay = (len(h_fir) - 1) / 2
    ph_fir_comp = np.angle(H_fir * np.exp(1j * 2 * np.pi * w / fs * delay))
    ph_fir_comp[mag_fir < 1e-2] = np.nan
    ph_iir_onepass = np.unwrap(np.angle(H_iir))
    imp = np.zeros(int(8 * fs))
    imp[imp.size // 2] = 1
    ir_iir_ff = signal.sosfiltfilt(sos, imp)
    ir_iir_one = signal.sosfilt(sos, imp)
    t_ir = (np.arange(imp.size) - imp.size // 2) / fs
    t_fir = (np.arange(len(h_fir)) - (len(h_fir) - 1) / 2) / fs

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(w, 20 * np.log10(np.maximum(mag_fir, 1e-12)), label=f"FIR firwin, {len(h_fir)} taps (zero-phase)")
    ax.plot(w, 20 * np.log10(np.maximum(mag_iir2, 1e-12)),
            label=f"IIR Butterworth order {cfg['filters']['iir_order']}, sosfiltfilt")
    ax.set_xscale("log")
    ax.set_xlim(0.05, fs / 2)
    ax.set_ylim(-100, 5)
    ax.axvspan(lo, hi, color="grey", alpha=0.1)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Band-pass magnitude response as applied (notch not included)")
    ax.legend(fontsize=8, loc="lower center")
    ax = axes[0, 1]
    m60 = (w > 0) & (w <= 60)
    ax.plot(w[m60], np.degrees(ph_iir_onepass[m60]), color="C1", label="IIR one pass (non-linear phase)")
    ax.plot(w[m60], np.degrees(ph_fir_comp[m60]), color="C0", lw=2,
            label="FIR after delay compensation (zero phase; stop-band masked)")
    ax.plot(w[m60], np.zeros(m60.sum()), color="k", ls="--", lw=1, label="IIR forward-backward (zero phase)")
    ax.text(0.98, 0.05, f"FIR one pass: linear phase = pure delay of {delay / fs:.2f} s\n"
            f"(slope {-360 * delay / fs:.0f}°/Hz), removed by MNE's zero-phase application",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase (degrees, unwrapped)")
    ax.set_title("Phase response")
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1, 0]
    ax.plot(t_fir, h_fir, label="FIR (zero-phase kernel)")
    ax.plot(t_ir, ir_iir_ff, label="IIR forward-backward", alpha=0.8)
    ax.plot(t_ir, ir_iir_one, label="IIR one pass (causal)", alpha=0.6, ls="--")
    ax.set_xlim(-3, 3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (a.u.)")
    ax.set_title("Impulse response")
    ax.legend(fontsize=8)
    pid = parts["participant_id"].iloc[0]
    raw = read_eeg(get_path(cfg, "raw"), pid, "raw", cfg)
    x = raw.get_data()[[cfg["channels"].index("O1")]]
    y_fir = filter_fir(x, fs, cfg)[0] * 1e6
    y_iir = filter_iir(x, fs, cfg)[0] * 1e6
    i0 = int(60 * fs)
    seg = slice(i0, i0 + int(3 * fs))
    t = np.arange(seg.stop - seg.start) / fs
    ax = axes[1, 1]
    ax.plot(t, y_fir[seg], label="FIR")
    ax.plot(t, y_iir[seg], label="IIR", alpha=0.8)
    ax.plot(t, y_fir[seg] - y_iir[seg] - 40, color="grey", lw=0.8, label="difference (offset -40 µV)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (µV)")
    ax.set_title(f"{pid}, O1 (unprocessed), 3 s filtered both ways")
    ax.legend(fontsize=8, loc="lower left")
    inner = slice(int(10 * fs), -int(10 * fs))
    rms_diff = np.sqrt(np.mean((y_fir - y_iir)[inner] ** 2))
    rms_sig = np.sqrt(np.mean(y_fir[inner] ** 2))
    sos_hp = signal.butter(4, 1.0, btype="highpass", fs=fs, output="sos")
    d_hp = signal.sosfiltfilt(sos_hp, y_fir - y_iir)[inner]
    s_hp = signal.sosfiltfilt(sos_hp, y_fir)[inner]
    rms_diff_hp = np.sqrt(np.mean(d_hp ** 2))
    rms_sig_hp = np.sqrt(np.mean(s_hp ** 2))
    fw, pa = signal.welch(y_fir[inner], fs, nperseg=int(4 * fs))
    _, pb = signal.welch(y_iir[inner], fs, nperseg=int(4 * fs))
    mb = (fw >= 1) & (fw <= 40)
    psd_db = np.abs(10 * np.log10(pa[mb] / pb[mb]))
    ax.text(0.98, 0.98, f"RMS(FIR−IIR) / RMS(FIR): {100 * rms_diff / rms_sig:.0f}% (all), "
            f"{100 * rms_diff_hp / rms_sig_hp:.1f}% (>1 Hz)\nPSD 1-40 Hz: mean |Δ| = {psd_db.mean():.2f} dB",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    fig.suptitle("F3. Band-pass 0.5-45 Hz + 50 Hz notch: FIR (main) vs IIR Butterworth")
    fig.tight_layout()
    save_fig(fig, "F3_filters", get_path(cfg, "figures"))
    log.info("FIR: %d taps (%.2f s); IIR: Butterworth order %d (applied forward-backward)", len(h_fir),
             len(h_fir) / fs, cfg["filters"]["iir_order"])
    for f0 in (0.25, 0.5, 1.0, 45, 50, 55):
        k = np.argmin(np.abs(w - f0))
        log.info("  |H| at %.2f Hz: FIR %.1f dB, IIR(ff) %.1f dB", f0, 20 * np.log10(mag_fir[k] + 1e-12),
                 20 * np.log10(mag_iir2[k] + 1e-12))
    log.info("FIR vs IIR on %s O1: RMS difference %.2f uV vs signal RMS %.2f uV (%.1f%%); above 1 Hz: %.2f%%; "
             "PSD 1-40 Hz mean |diff| %.3f dB (max %.3f)", pid, rms_diff, rms_sig, 100 * rms_diff / rms_sig,
             100 * rms_diff_hp / rms_sig_hp, psd_db.mean(), psd_db.max())
    pd.DataFrame([{"fir_taps": len(h_fir), "fir_duration_s": len(h_fir) / fs,
                   "iir_order": cfg["filters"]["iir_order"], "example_participant": pid,
                   "rms_diff_uv": rms_diff, "rms_signal_uv": rms_sig, "rms_diff_above1hz_pct":
                   100 * rms_diff_hp / rms_sig_hp, "psd_1_40_mean_abs_diff_db": psd_db.mean(),
                   "psd_1_40_max_abs_diff_db": psd_db.max()}]).to_csv(
        get_path(cfg, "tables") / "filter_comparison.csv", index=False)


def figure_validation(cfg: dict, parts: pd.DataFrame, log) -> None:
    """Compare own preprocessing with the derivatives (F4)."""
    w = cfg["welch"]
    lo, hi = cfg["specparam"]["freq_range"]
    spectra = {}
    for s in ("own", "deriv"):
        d = epochs_dir(cfg, s)
        rows = []
        for pid in parts["participant_id"]:
            z = np.load(d / f"{pid}.npz")
            f, p, _ = welch_runs(z["epochs"], z["keep"], cfg["fs"], w["window_sec"], w["overlap"], w["window"])
            rows.append(p.mean(axis=0))
        spectra[s] = np.array(rows)
    m = (f >= lo) & (f <= hi)
    L_own, L_der = np.log10(spectra["own"][:, m]), np.log10(spectra["deriv"][:, m])
    rows = []
    for i, pid in enumerate(parts["participant_id"]):
        ok = np.isfinite(L_own[i]) & np.isfinite(L_der[i])
        r = np.corrcoef(L_own[i, ok], L_der[i, ok])[0, 1] if ok.sum() > 2 else np.nan
        rows.append({"participant_id": pid, "group": parts["group"].iloc[i], "r_log_spectra": r,
                     "mean_diff_db": 10 * np.nanmean(L_own[i] - L_der[i]),
                     "mean_abs_diff_db": 10 * np.nanmean(np.abs(L_own[i] - L_der[i]))})
    val = pd.DataFrame(rows)
    val.to_csv(get_path(cfg, "tables") / "own_vs_deriv_validation.csv", index=False)
    summ = val.groupby("group", observed=True)[["r_log_spectra", "mean_diff_db", "mean_abs_diff_db"]].median()
    log.info("own vs deriv (channel-mean spectra %g-%g Hz), medians by group:\n%s", lo, hi, summ.to_string())
    log.info("Overall: median r = %.3f (min %.3f), median mean diff = %.2f dB, median |diff| = %.2f dB",
             val["r_log_spectra"].median(), val["r_log_spectra"].min(), val["mean_diff_db"].median(),
             val["mean_abs_diff_db"].median())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    show = (f >= 0.5) & (f <= 45)
    for g in GROUP_ORDER:
        gi = (parts["group"] == g).to_numpy()
        mean_ci_line(ax, f[show], 10 * np.log10(spectra["deriv"][gi][:, show]), GROUP_COLORS[g], f"{g} deriv",
                     cfg["bootstrap_ci_n"], cfg["seed"])
        ax.plot(f[show], np.nanmean(10 * np.log10(spectra["own"][gi][:, show]), axis=0), color=GROUP_COLORS[g],
                ls="--", lw=1.2, label=f"{g} own")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB re 1 µV²/Hz)")
    ax.set_title("Group mean spectra (channel mean): derivatives (solid, 95% CI) vs own (dashed)")
    ax.legend(ncol=2, fontsize=8)
    ax = axes[1]
    for i, g in enumerate(GROUP_ORDER):
        v = val.loc[val["group"] == g, "r_log_spectra"].to_numpy()
        ax.scatter(np.full(v.size, i) + np.random.default_rng(cfg["seed"]).uniform(-0.15, 0.15, v.size), v,
                   color=GROUP_COLORS[g], s=12)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="k", lw=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(GROUP_ORDER)
    ax.set_ylabel(f"Pearson r of log-spectra ({lo}-{hi} Hz)")
    ax.set_title("Per-participant agreement")
    fig.suptitle("F4. Own preprocessing vs dataset derivatives")
    fig.tight_layout()
    save_fig(fig, "F4_own_vs_deriv", get_path(cfg, "figures"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["deriv", "own", "both"], default="both")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging(f"02_preprocess_{args.source}", cfg)
    set_style()
    parts = read_participants(get_path(cfg, "raw"), cfg)
    sources = ["deriv", "own"] if args.source == "both" else [args.source]
    log.info("Rejection threshold: %g uV peak-to-peak; crop %g s + %g min; epochs %g s",
             cfg["reject_ptp_uv"], cfg["crop_start_sec"], cfg["crop_minutes"], cfg["epoch_sec"])
    for s in sources:
        t2 = run_source(cfg, parts, s, args.force, log)
        log.info("[%s] %d participants; epochs per participant %d-%d; kept total %.1f%%", s, len(t2),
                 t2["n_epochs"].min(), t2["n_epochs"].max(), 100 * t2["n_kept"].sum() / t2["n_epochs"].sum())
    summarize_t2(cfg, log)
    if "own" in sources:
        figure_filters(cfg, parts, log)
    if all((epochs_dir(cfg, s) / f"{parts['participant_id'].iloc[-1]}.npz").exists() for s in ("own", "deriv")):
        figure_validation(cfg, parts, log)
    log.info("Done.")


if __name__ == "__main__":
    main()
