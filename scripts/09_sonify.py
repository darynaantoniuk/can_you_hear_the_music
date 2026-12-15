"""Sonification of the EEG."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy import signal  # noqa: E402

from src.plotting import GROUP_COLORS, GROUP_ORDER, save_fig, set_style  # noqa: E402
from src.preprocessing import valid_runs  # noqa: E402
from src.sonify import (bandpass, fade, highpass, phase_only, rms_normalize, ssb_shift,  # noqa: E402
                       to_standard_rate)
from src.utils import get_path, load_config, setup_logging  # noqa: E402


def clean_segment(cfg: dict, pid: str, seconds: float, log) -> tuple[np.ndarray, dict]:
    """Clean segment of the given length; cross-fade where rejected epochs are skipped."""
    so = cfg["sonify"]
    fs = cfg["fs"]
    z = np.load(get_path(cfg, "interim") / f"epochs_{cfg['default_source']}" / f"{pid}.npz")
    ep, keep = z["epochs"], z["keep"]
    ch = cfg["channels"].index(so["channel"])
    n_need = int(round(seconds * fs))
    nx = int(round(so["junction_xfade_sec"] * fs))
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, nx)))
    out, runs_used = None, []
    for a, b in valid_runs(keep):
        seg = ep[a:b, ch, :].reshape(-1).astype(np.float64)
        runs_used.append((a, b))
        if out is None:
            out = seg
        else:
            out = np.concatenate([out[:-nx], out[-nx:] * ramp[::-1] + seg[:nx] * ramp, seg[nx:]])
        if out.size >= n_need:
            break
    if out is None or out.size < n_need:
        log.warning("%s: only %.1f s of clean signal available", pid, 0 if out is None else out.size / fs)
    x = out[:n_need]
    info = {"participant_id": pid, "first_epoch": runs_used[0][0], "last_epoch": runs_used[-1][1] - 1,
            "n_runs_joined": len(runs_used), "n_junctions": len(runs_used) - 1,
            "t_start_s": cfg["crop_start_sec"] + runs_used[0][0] * cfg["epoch_sec"], "duration_s": x.size / fs}
    if info["n_junctions"]:
        log.info("%s: %d clean runs joined with %.2f s cross-fades", pid, len(runs_used), so["junction_xfade_sec"])
    return x, info


def peak_freq(x: np.ndarray, fs: float, lo: float, hi: float, nperseg: int) -> float:
    f, p = signal.welch(x, fs=fs, nperseg=nperseg)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(p[m])])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    cfg = load_config()
    log = setup_logging("09_sonify", cfg)
    set_style()
    so = cfg["sonify"]
    fs = cfg["fs"]
    fs_a = fs * so["speedup"]
    audio_dir, tab_dir, fig_dir = get_path(cfg, "audio"), get_path(cfg, "tables"), get_path(cfg, "figures")
    reps = pd.read_csv(tab_dir / "representatives.csv").set_index("group")["participant_id"].to_dict()
    log.info("Representatives: %s", reps)
    log.info("Method A: fs_out = %d x %d = %d Hz; %g Hz EEG -> %g Hz audio; %g s -> %g s", fs, so["speedup"], fs_a,
             10, 10 * so["speedup"], so["segment_sec"], so["segment_sec"] / so["speedup"])

    sig_a, sig_a2, sig_b, rows = {}, {}, {}, []
    for g in GROUP_ORDER:
        x, info = clean_segment(cfg, reps[g], so["segment_sec"], log)
        x_hp = highpass(x, fs, so["highpass_hz"])
        sig_a[g] = fade(rms_normalize(x_hp, so["target_rms"]), fs_a, so["fade_ms"])
        x_bp = bandpass(x, fs, so["a2_band"])
        sig_a2[g] = fade(rms_normalize(x_bp, so["target_rms"]), fs_a, so["fade_ms"])
        xb = x_hp[:int(so["b_segment_sec"] * fs)]
        yb = ssb_shift(xb, fs, so["b_fs"], so["b_shift_hz"])
        sig_b[g] = fade(rms_normalize(yb, so["target_rms"]), so["b_fs"], so["fade_ms"])
        eeg_peak = peak_freq(x_hp, fs, *cfg["alpha_search"], nperseg=int(4 * fs))
        a_peak = peak_freq(sig_a[g], fs_a, cfg["alpha_search"][0] * so["speedup"],
                           cfg["alpha_search"][1] * so["speedup"], nperseg=int(4 * fs))
        b_peak = peak_freq(sig_b[g], so["b_fs"], so["b_shift_hz"] + cfg["alpha_search"][0],
                           so["b_shift_hz"] + cfg["alpha_search"][1], nperseg=int(4 * so["b_fs"]))
        rows.append({"group": g, **info, "eeg_alpha_peak_hz": eeg_peak, "A_audio_peak_hz": a_peak,
                     "A_expected_hz": eeg_peak * so["speedup"], "A_duration_s": sig_a[g].size / fs_a,
                     "B_audio_peak_hz": b_peak, "B_expected_hz": eeg_peak + so["b_shift_hz"],
                     "B_duration_s": sig_b[g].size / so["b_fs"]})
    seg = pd.DataFrame(rows)
    seg.to_csv(tab_dir / "sonify_segments.csv", index=False)
    log.info("Segments and audio peak frequencies:\n%s", seg.round(2).to_string(index=False))

    peak = max(np.abs(np.concatenate(list(d.values()))).max() for d in (sig_a, sig_a2, sig_b))
    gain = min(1.0, 0.99 / peak)
    log.info("Max |sample| before gain %.3f -> common gain %.3f", peak, gain)

    def sequence(d: dict, rate: int) -> np.ndarray:
        sil = np.zeros(int(so["silence_sec"] * rate))
        parts = []
        for i, g in enumerate(GROUP_ORDER):
            parts.append(d[g] * gain)
            if i < len(GROUP_ORDER) - 1:
                parts.append(sil)
        return np.concatenate(parts)

    for g in GROUP_ORDER:
        sf.write(audio_dir / f"A_{g}_{reps[g]}_20kHz.wav", sig_a[g] * gain, fs_a, subtype="PCM_16")
    seq_a = sequence(sig_a, fs_a)
    sf.write(audio_dir / "A_sequence_CN-FTD-AD_20kHz.wav", seq_a, fs_a, subtype="PCM_16")
    seq_a44 = to_standard_rate(seq_a, fs_a, so["fs_standard"])
    sf.write(audio_dir / "A_sequence_CN-FTD-AD_44k1.wav", np.clip(seq_a44, -1, 1), so["fs_standard"],
             subtype="PCM_16")
    seq_a2 = to_standard_rate(sequence(sig_a2, fs_a), fs_a, so["fs_standard"])
    sf.write(audio_dir / "A2_sequence_CN-FTD-AD_44k1.wav", np.clip(seq_a2, -1, 1), so["fs_standard"],
             subtype="PCM_16")
    seq_b = sequence(sig_b, so["b_fs"])
    sf.write(audio_dir / "B_sequence_CN-FTD-AD_8kHz.wav", seq_b, so["b_fs"], subtype="PCM_16")

    en = so["enhanced"]
    fs_e = fs * en["speedup"]
    fs_std = so["fs_standard"]
    sig_e, peaks_e = {}, {}
    for g in GROUP_ORDER:
        x, _ = clean_segment(cfg, reps[g], so["segment_sec"], log)
        y = bandpass(x, fs, en["band"])
        if en["flatten_envelope"]:
            y = phase_only(y)
        y = fade(rms_normalize(y, so["target_rms"]), fs_e, so["fade_ms"])
        sig_e[g] = to_standard_rate(y, fs_e, fs_std)
        peaks_e[g] = peak_freq(sig_e[g], fs_std, en["band"][0] * en["speedup"], en["band"][1] * en["speedup"],
                               nperseg=int(fs_std))
    gain_e = en["peak_level"] / max(np.abs(v).max() for v in sig_e.values())
    sil = np.zeros(int(so["silence_sec"] * fs_std))
    seq = np.concatenate([sig_e["CN"], sil, sig_e["FTD"], sil, sig_e["AD"]]) * gain_e
    sf.write(audio_dir / "A3_enhanced_sequence_CN-FTD-AD_44k1.wav", seq, fs_std, subtype="PCM_16")
    n_alt = int(en["alternation_sec"] * fs_std)
    gap = np.zeros(int(en["gap_sec"] * fs_std))
    parts = []
    for _ in range(en["n_alternations"]):
        for g in ("CN", "AD"):
            parts += [fade(sig_e[g][:n_alt], fs_std, so["fade_ms"]) * gain_e, gap]
    sf.write(audio_dir / "A3_enhanced_alternating_CN-AD_44k1.wav", np.concatenate(parts), fs_std, subtype="PCM_16")
    log.info("Enhanced demo (band %s Hz, x%d, envelope flattened=%s): audio peaks %s Hz; CN-AD interval %.2f "
             "semitones", en["band"], en["speedup"], en["flatten_envelope"],
             {g: round(v, 1) for g, v in peaks_e.items()}, 12 * np.log2(peaks_e["CN"] / peaks_e["AD"]))

    for p in sorted(audio_dir.glob("*.wav")):
        info = sf.info(p)
        log.info("WAV %s: %d Hz, %.2f s", p.name, info.samplerate, info.duration)

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    nper = int(so["spectrogram_win_audio_sec"] * fs_a)
    for k, g in enumerate(GROUP_ORDER):
        ax = fig.add_subplot(gs[0, k])
        f, t, S = signal.spectrogram(sig_a[g], fs=fs_a, window="hann", nperseg=nper, noverlap=nper // 2)
        m = f <= 1200
        im = ax.pcolormesh(t, f[m], 10 * np.log10(S[m] + 1e-20), shading="auto", cmap="magma",
                           vmin=np.percentile(10 * np.log10(S[m] + 1e-20), 30))
        ax.axhline(seg.loc[k, "A_audio_peak_hz"], color="white", ls=":", lw=1)
        ax.set_title(f"{g}: {reps[g]} (EEG α peak {seg.loc[k, 'eeg_alpha_peak_hz']:.2f} Hz "
                     f"→ {seg.loc[k, 'A_audio_peak_hz']:.0f} Hz)", fontsize=9, color=GROUP_COLORS[g])
        ax.set_xlabel("Audio time (s)")
        if k == 0:
            ax.set_ylabel("Audio frequency (Hz)")
        sec = ax.secondary_yaxis("right", functions=(lambda y: y / so["speedup"], lambda y: y * so["speedup"]))
        if k == 2:
            sec.set_ylabel("EEG frequency (Hz)")
        fig.colorbar(im, ax=ax, pad=0.2, shrink=0.8).set_label("Power (dB)")
    ax = fig.add_subplot(gs[1, :2])
    for g in GROUP_ORDER:
        f, p = signal.welch(sig_a[g], fs=fs_a, nperseg=int(4 * fs))
        m = (f >= 40) & (f <= 1200)
        ax.semilogy(f[m], p[m], color=GROUP_COLORS[g], label=f"{g}: peak {seg.set_index('group').loc[g, 'A_audio_peak_hz']:.0f} Hz")
    ax.set_xlabel("Audio frequency (Hz)  [= EEG frequency × 40]")
    ax.set_ylabel("PSD (a.u.)")
    ax.set_title("Method A (time compression ×40): ratios kept — slowing = lower pitch")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    for g in GROUP_ORDER:
        f, p = signal.welch(sig_b[g], fs=so["b_fs"], nperseg=int(4 * so["b_fs"]))
        m = (f >= so["b_shift_hz"]) & (f <= so["b_shift_hz"] + 30)
        ax.semilogy(f[m], p[m], color=GROUP_COLORS[g], label=f"{g}: peak {seg.set_index('group').loc[g, 'B_audio_peak_hz']:.2f} Hz")
    ax.set_xlabel(f"Audio frequency (Hz)  [= EEG frequency + {so['b_shift_hz']} Hz]")
    ax.set_title(f"Method B (SSB shift +{so['b_shift_hz']} Hz): differences stay a few Hz")
    ax.legend(fontsize=8)
    fig.suptitle(f"F16. Sonified O1 EEG ({so['segment_sec']} s of clean signal per participant, derivatives): "
                 "spectrograms (method A) and A vs B")
    fig.tight_layout()
    save_fig(fig, "F16_sonification", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
