"""Time-frequency analysis and alpha stability."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.io import META_COLS, read_participants  # noqa: E402
from src.plotting import GROUP_COLORS, GROUP_ORDER, save_fig, set_style  # noqa: E402
from src.preprocessing import continuous, valid_runs  # noqa: E402
from src.timefreq import alpha_stability, cwt_morlet_power, stft_power  # noqa: E402
from src.utils import get_path, load_config, region_indices, setup_logging  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["deriv", "own"], default="deriv")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging(f"05_timefreq_{args.source}", cfg)
    set_style()
    tf = cfg["timefreq"]
    fs = cfg["fs"]
    parts = read_participants(get_path(cfg, "raw"), cfg)
    tab_dir, fig_dir = get_path(cfg, "tables"), get_path(cfg, "figures")
    ep_dir = get_path(cfg, "interim") / f"epochs_{args.source}"
    suffix = "" if args.source == cfg["default_source"] else f"_{args.source}"
    post = region_indices(cfg, "posterior")

    rows = []
    for pid in parts["participant_id"]:
        z = np.load(ep_dir / f"{pid}.npz")
        rows.append({"participant_id": pid, **alpha_stability(z["epochs"], z["keep"], fs, post, cfg)})
    feats = parts[META_COLS].merge(pd.DataFrame(rows), on="participant_id")
    feats.insert(5, "source", args.source)
    feats.to_csv(tab_dir / f"features_timefreq{suffix}.csv", index=False)
    log.info("Alpha stability, group medians:\n%s",
             feats.groupby("group", observed=True)[["iaf_sd_epochs", "alpha_power_cv_epochs", "iaf_mean_epochs",
                                                     "n_epochs_timefreq"]].median().round(3).to_string())
    log.info("NaN rows: %s", feats.loc[feats["iaf_sd_epochs"].isna(), "participant_id"].tolist())

    if args.source != cfg["default_source"]:
        log.info("Done (no figures for non-default source).")
        return
    reps = pd.read_csv(tab_dir / "representatives.csv").set_index("group")["participant_id"].to_dict()
    ch = cfg["channels"].index(tf["channel"])
    freqs = np.arange(tf["cwt_freqs"][0], tf["cwt_freqs"][1] + tf["cwt_freq_step"] / 2, tf["cwt_freq_step"])
    n_cycles = freqs / tf["cwt_cycles_divisor"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.5), gridspec_kw={"width_ratios": [1.5, 1]})
    for r, g in enumerate(GROUP_ORDER):
        pid = reps[g]
        z = np.load(ep_dir / f"{pid}.npz")
        x = continuous(z["epochs"])[ch].astype(np.float64) * 1e6
        f, t, S = stft_power(x, fs, tf["stft_window_sec"], tf["stft_overlap"])
        t = t + cfg["crop_start_sec"]
        m = (f >= 1) & (f <= 30)
        ax = axes[r, 0]
        im = ax.pcolormesh(t, f[m], 10 * np.log10(S[m]), shading="auto", cmap="viridis",
                           vmin=np.percentile(10 * np.log10(S[m]), 5), vmax=np.percentile(10 * np.log10(S[m]), 99.5))
        for k in np.where(~z["keep"])[0]:
            t0 = cfg["crop_start_sec"] + k * cfg["epoch_sec"]
            ax.axvspan(t0, t0 + cfg["epoch_sec"], color="white", alpha=0.35, lw=0)
        ax.set_xlim(cfg["crop_start_sec"], cfg["crop_start_sec"] + x.size / fs)
        fig.colorbar(im, ax=ax, pad=0.01).set_label("PSD (dB re 1 µV²/Hz)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"{g}: {pid} — STFT ({tf['stft_window_sec']} s Hann, {int(tf['stft_overlap'] * 100)}% "
                     f"overlap), {tf['channel']}; rejected epochs shaded", color=GROUP_COLORS[g], fontsize=9)
        runs = valid_runs(z["keep"])
        n_ep = int(tf["cwt_segment_sec"] / cfg["epoch_sec"])
        cand = [a for a, b in runs if b - a >= n_ep]
        a = cand[0] if cand else max(runs, key=lambda rr: rr[1] - rr[0])[0]
        seg = x[a * cfg["epoch_sec"] * fs: (a + n_ep) * cfg["epoch_sec"] * fs]
        P = cwt_morlet_power(seg, fs, freqs, n_cycles)
        tt = np.arange(seg.size) / fs + cfg["crop_start_sec"] + a * cfg["epoch_sec"]
        blk = int(tf["cwt_display_block_sec"] * fs)
        nb = P.shape[1] // blk
        Pb = P[:, :nb * blk].reshape(P.shape[0], nb, blk).mean(axis=2)
        tb = tt[:nb * blk].reshape(nb, blk).mean(axis=1)
        ax = axes[r, 1]
        im = ax.pcolormesh(tb, freqs, 10 * np.log10(Pb), shading="auto", cmap="viridis",
                           vmin=np.percentile(10 * np.log10(Pb), 5), vmax=np.percentile(10 * np.log10(Pb), 99.5))
        fig.colorbar(im, ax=ax, pad=0.01).set_label("Power (dB re 1 µV²)")
        ax.set_title(f"Morlet CWT, {freqs[0]:g}-{freqs[-1]:g} Hz, n_cycles = f/{tf['cwt_cycles_divisor']}, "
                     f"{len(seg) / fs:.0f} s clean segment", fontsize=9)
        log.info("%s %s: CWT segment starts at epoch %d", g, pid, a)
        axes[r, 0].set_xlabel("Time in recording (s)" if r == 2 else "")
        axes[r, 1].set_xlabel("Time in recording (s)" if r == 2 else "")
    fig.suptitle("F11. Time-frequency representations of O1 for the median-IAF participant of each group")
    fig.tight_layout()
    save_fig(fig, "F11_timefreq", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
