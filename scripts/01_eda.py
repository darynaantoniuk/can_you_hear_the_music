"""Exploratory data analysis: participant table, raw traces and raw spectra."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal, stats  # noqa: E402

from src.io import META_COLS, read_eeg, read_participants  # noqa: E402
from src.plotting import GROUP_COLORS, GROUP_ORDER, group_strip, save_fig, set_style  # noqa: E402
from src.utils import get_path, load_config, setup_logging  # noqa: E402


def med_iqr(x: pd.Series, fmt: str = "{:.1f}") -> str:
    x = x.dropna()
    q1, m, q3 = np.percentile(x, [25, 50, 75])
    return f"{fmt.format(m)} [{fmt.format(q1)}-{fmt.format(q3)}]"


def recording_qc(cfg: dict, raw_dir: Path, pid: str, src: str, eda: dict) -> dict:
    """Basic quality checks of one recording and its raw spectrum."""
    raw = read_eeg(raw_dir, pid, src, cfg)
    x = raw.get_data()
    fs = raw.info["sfreq"]
    xd = x - x.mean(axis=1, keepdims=True)
    sd_uv = xd.std(axis=1) * 1e6
    flat = [c for c, s in zip(cfg["channels"], sd_uv) if s < eda["flat_sd_uv"]]
    out = {
        "participant_id": pid, "source": src, "duration_min": x.shape[1] / fs / 60, "fs": fs,
        "n_channels": x.shape[0], "n_nan": int(np.isnan(x).sum()),
        "median_channel_sd_uv": float(np.median(sd_uv)), "max_channel_sd_uv": float(sd_uv.max()),
        "max_abs_uv": float(np.abs(xd).max() * 1e6), "flat_channels": ";".join(flat),
    }
    return out, raw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="recompute the per-recording QC cache")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging("01_eda", cfg)
    set_style()
    raw_dir, tab_dir, fig_dir = get_path(cfg, "raw"), get_path(cfg, "tables"), get_path(cfg, "figures")
    interim = get_path(cfg, "interim")
    eda = cfg["eda"]
    seed = cfg["seed"]

    parts = read_participants(raw_dir, cfg)
    log.info("Participants: %d; groups %s", len(parts), parts["group"].value_counts().to_dict())
    log.info("MMSE missing: %d; age missing: %d", parts["mmse"].isna().sum(), parts["age"].isna().sum())

    qc_cache = interim / "eda_qc.parquet"
    spec_cache = interim / "eda_raw_spectra.npz"
    if qc_cache.exists() and spec_cache.exists() and not args.force:
        qc = pd.read_parquet(qc_cache)
        sp = np.load(spec_cache, allow_pickle=False)
        spec_freqs, spec_ids, spec = sp["freqs"], list(sp["ids"]), sp["psd"]
        log.info("Loaded QC cache (%d rows)", len(qc))
    else:
        rows, spec_ids, spec = [], [], []
        nper = int(eda["spectrum_window_sec"] * cfg["fs"])
        for pid in parts["participant_id"]:
            for src in ("raw", "deriv"):
                r, raw = recording_qc(cfg, raw_dir, pid, src, eda)
                rows.append(r)
                if src == "raw":
                    x = raw.get_data()
                    i0 = int(cfg["crop_start_sec"] * cfg["fs"])
                    x = x[:, i0:i0 + int(eda["spectrum_minutes"] * 60 * cfg["fs"])]
                    f, p = signal.welch(x, fs=cfg["fs"], nperseg=nper, axis=-1)
                    spec_ids.append(pid)
                    spec.append((p * 1e12).mean(axis=0))
                    spec_freqs = f
                del raw
            log.info("%s done", pid)
        qc = pd.DataFrame(rows)
        spec = np.array(spec)
        qc.to_parquet(qc_cache)
        np.savez(spec_cache, freqs=spec_freqs, ids=np.array(spec_ids), psd=spec)

    qc = qc.merge(parts[META_COLS], on="participant_id")
    qc.to_csv(tab_dir / "eda_recordings.csv", index=False)
    for src in ("raw", "deriv"):
        q = qc[qc["source"] == src]
        log.info("[%s] NaNs total: %d | fs values: %s | channels: %s", src, q["n_nan"].sum(),
                 sorted(q["fs"].unique()), sorted(q["n_channels"].unique()))
        log.info("[%s] median channel SD (uV): median %.1f, range %.1f-%.1f", src,
                 q["median_channel_sd_uv"].median(), q["median_channel_sd_uv"].min(),
                 q["median_channel_sd_uv"].max())
        flat = q[q["flat_channels"] != ""]
        log.info("[%s] recordings with flat channels (SD<%.2f uV): %d %s", src, eda["flat_sd_uv"], len(flat),
                 flat[["participant_id", "flat_channels"]].values.tolist()[:10])
        log.info("[%s] duration (min): %.2f-%.2f", src, q["duration_min"].min(), q["duration_min"].max())

    dur_raw = qc[qc["source"] == "raw"].set_index("participant_id")["duration_min"]
    dur_der = qc[qc["source"] == "deriv"].set_index("participant_id")["duration_min"]
    parts = parts.assign(duration_raw_min=parts["participant_id"].map(dur_raw),
                         duration_deriv_min=parts["participant_id"].map(dur_der))
    rows = []
    for g in GROUP_ORDER + ["All"]:
        d = parts if g == "All" else parts[parts["group"] == g]
        rows.append({
            "group": g, "N": len(d),
            "sex_F_M": f"{(d['sex'] == 'F').sum()}/{(d['sex'] == 'M').sum()}",
            "age_median_IQR": med_iqr(d["age"], "{:.0f}"),
            "age_mean_sd": f"{d['age'].mean():.1f} ({d['age'].std():.1f})",
            "mmse_median_IQR": med_iqr(d["mmse"], "{:.0f}"),
            "mmse_mean_sd": f"{d['mmse'].mean():.1f} ({d['mmse'].std():.1f})",
            "duration_raw_min_median_IQR": med_iqr(d["duration_raw_min"]),
            "duration_raw_min_range": f"{d['duration_raw_min'].min():.1f}-{d['duration_raw_min'].max():.1f}",
            "duration_deriv_min_median_IQR": med_iqr(d["duration_deriv_min"]),
            "fs_hz": cfg["fs"], "n_channels": len(cfg["channels"]),
        })
    t1 = pd.DataFrame(rows)
    t1.to_csv(tab_dir / "T1_participants.csv", index=False)
    log.info("T1:\n%s", t1.to_string(index=False))

    tests = []
    samples = [parts.loc[parts["group"] == g, "age"].dropna() for g in GROUP_ORDER]
    h, p = stats.kruskal(*samples)
    tests.append({"variable": "age", "test": "Kruskal-Wallis", "statistic": h, "df": 2, "p": p})
    ct = pd.crosstab(parts["group"], parts["sex"]).reindex(GROUP_ORDER)
    chi2, p, dof, expct = stats.chi2_contingency(ct)
    tests.append({"variable": "sex", "test": "chi-square", "statistic": chi2, "df": dof, "p": p,
                  "note": f"min expected count {expct.min():.1f}"})
    samples = [parts.loc[parts["group"] == g, "duration_raw_min"] for g in GROUP_ORDER]
    h, p = stats.kruskal(*samples)
    tests.append({"variable": "duration_raw_min", "test": "Kruskal-Wallis", "statistic": h, "df": 2, "p": p})
    for a, b in (("AD", "CN"), ("FTD", "CN"), ("AD", "FTD")):
        u, p = stats.mannwhitneyu(parts.loc[parts["group"] == a, "age"], parts.loc[parts["group"] == b, "age"])
        tests.append({"variable": "age", "test": f"Mann-Whitney {a} vs {b}", "statistic": u, "df": np.nan, "p": p})
    tt = pd.DataFrame(tests)
    tt.to_csv(tab_dir / "T1_group_tests.csv", index=False)
    log.info("Group comparability:\n%s", tt.to_string(index=False))
    parts.to_csv(tab_dir / "participants_clean.csv", index=False)

    examples = {g: parts.loc[parts["group"] == g, "participant_id"].iloc[0] for g in GROUP_ORDER}
    fig, axes = plt.subplots(2, 3, figsize=(15, 13), sharex=True)
    n_ch = len(cfg["channels"])
    i0 = int(eda["trace_start_sec"] * cfg["fs"])
    i1 = i0 + int(eda["trace_sec"] * cfg["fs"])
    for row, (src, spacing, label) in enumerate([
            ("raw", eda["trace_spacing_uv"], "unprocessed, as stored; linear trend removed"),
            ("deriv", eda["trace_spacing_deriv_uv"], "derivatives (filtered, ASR, ICA) + average reference")]):
        for col, g in enumerate(GROUP_ORDER):
            ax = axes[row, col]
            x = read_eeg(raw_dir, examples[g], src, cfg).get_data()[:, i0:i1] * 1e6
            x = signal.detrend(x, axis=1, type="linear")
            if src == "deriv":
                x = x - x.mean(axis=0, keepdims=True)
            lim = eda["trace_clip_factor"] * spacing
            n_clip = int((np.abs(x) > lim).any(axis=1).sum())
            x = np.clip(x, -lim, lim)
            t = np.arange(x.shape[1]) / cfg["fs"]
            for k in range(n_ch):
                ax.plot(t, x[k] - k * spacing, color=GROUP_COLORS[g], lw=0.5)
            ax.set_ylim(-(n_ch - 1) * spacing - 1.6 * spacing, 1.6 * spacing)
            ax.set_title(f"{g}: {examples[g]}\n{label}"
                         + (f"\n{n_clip} channel(s) clipped at ±{lim:.0f} µV (display only)" if n_clip else ""),
                         fontsize=9)
            ax.set_xlim(0, eda["trace_sec"])
            bar = 100 if src == "raw" else 50
            ax.plot([eda["trace_sec"] * 0.99] * 2, [1.4 * spacing, 1.4 * spacing - bar], color="k", lw=2,
                    clip_on=False)
            ax.text(eda["trace_sec"] * 0.97, 1.4 * spacing - bar / 2, f"{bar} µV", ha="right", va="center",
                    fontsize=8)
            ax.set_yticks([-k * spacing for k in range(n_ch)])
            ax.set_yticklabels(cfg["channels"] if col == 0 else [])
            if row == 1:
                ax.set_xlabel("Time (s)")
        axes[row, 0].set_ylabel("Channel")
    fig.suptitle(f"F1. {eda['trace_sec']} s of resting-state EEG (eyes closed) starting at "
                 f"{eda['trace_start_sec']} s: unprocessed (top) vs preprocessed derivatives (bottom)")
    fig.tight_layout()
    save_fig(fig, "F1_raw_traces", fig_dir)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    group_strip(axes[0], parts, "age", "Age (years)", seed=seed)
    group_strip(axes[1], parts, "mmse", "MMSE score (0-30)", seed=seed)
    group_strip(axes[2], parts, "duration_raw_min", "Recording duration (min)", seed=seed)
    axes[2].axhline((cfg["crop_start_sec"] + cfg["crop_minutes"] * 60) / 60, color="grey", ls="--", lw=1)
    axes[2].text(-0.55, (cfg["crop_start_sec"] + cfg["crop_minutes"] * 60) / 60, "analysed window (5 min + 10 s)",
                 fontsize=7, va="bottom", ha="left", color="grey")
    for ax, t in zip(axes, ["Age", "MMSE", "Duration (raw)"]):
        ax.set_title(t)
    fig.suptitle("F2. Participant characteristics by group (bar = median)")
    fig.tight_layout()
    save_fig(fig, "F2_demographics", fig_dir)

    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for g in GROUP_ORDER:
        ids = parts.loc[parts["group"] == g, "participant_id"].to_numpy()
        pick = rng.choice(ids, size=eda["n_spectra_per_group"], replace=False)
        for j, pid in enumerate(pick):
            p = spec[spec_ids.index(pid)]
            m = spec_freqs > 0
            ax.semilogy(spec_freqs[m], p[m], color=GROUP_COLORS[g], lw=0.7, alpha=0.8,
                        label=g if j == 0 else None)
    ax.axvline(cfg["notch_hz"], color="grey", ls=":", lw=1)
    ax.text(cfg["notch_hz"], ax.get_ylim()[1], " 50 Hz mains", va="top", fontsize=8, color="grey")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz, log scale)")
    ax.set_xlim(0, cfg["fs"] / 2)
    ax.legend(title=f"{eda['n_spectra_per_group']} random participants/group")
    ax.set_title(f"F2b. Unprocessed spectra (channel mean, Welch {eda['spectrum_window_sec']} s, "
                 f"first {eda['spectrum_minutes']} min)")
    save_fig(fig, "F2b_raw_spectra", fig_dir)
    log.info("F2b participants drawn with seed %d", seed)
    log.info("Done.")


if __name__ == "__main__":
    main()
