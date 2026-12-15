"""Welch spectra and spectral features."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

from src.io import META_COLS, montage_info, read_participants  # noqa: E402
from src.plotting import GROUP_COLORS, GROUP_ORDER, mean_ci_line, save_fig, set_style  # noqa: E402
from src.preprocessing import continuous  # noqa: E402
from src.spectral import iaf_cog, iaf_peak, spectrum_features, welch_runs  # noqa: E402
from src.utils import get_path, load_config, region_indices, setup_logging  # noqa: E402


def psd_file(cfg: dict, source: str, window_sec: float) -> Path:
    interim = get_path(cfg, "interim")
    if window_sec == cfg["welch"]["window_sec"]:
        return interim / f"psd_{source}.npz"
    return interim / f"psd_{source}_w{window_sec:g}.npz"


def compute_psd(cfg: dict, parts: pd.DataFrame, source: str, window_sec: float, force: bool, log) -> dict:
    """Compute and cache the Welch PSD of every participant."""
    f_out = psd_file(cfg, source, window_sec)
    if f_out.exists() and not force:
        z = np.load(f_out)
        if list(z["ids"]) == list(parts["participant_id"]):
            log.info("Loaded %s", f_out.name)
            return dict(z)
    w = cfg["welch"]
    ep_dir = get_path(cfg, "interim") / f"epochs_{source}"
    psds, nwin, nkept = [], [], []
    for pid in parts["participant_id"]:
        z = np.load(ep_dir / f"{pid}.npz")
        freqs, p, n = welch_runs(z["epochs"], z["keep"], cfg["fs"], window_sec, w["overlap"], w["window"])
        psds.append(p.astype(np.float64))
        nwin.append(n)
        nkept.append(int(z["keep"].sum()))
    out = {"freqs": freqs, "psd": np.array(psds), "ids": parts["participant_id"].to_numpy().astype(str),
           "n_windows": np.array(nwin), "n_epochs_kept": np.array(nkept), "window_sec": window_sec}
    np.savez(f_out, **out)
    log.info("Saved %s: psd %s, windows per participant %d-%d", f_out.name, out["psd"].shape,
             min(nwin), max(nwin))
    return out


def features_from_psd(cfg: dict, freqs: np.ndarray, psd: np.ndarray) -> tuple[dict, dict]:
    """Spectral features of one participant, per region and per channel."""
    reg = {}
    for r in list(cfg["regions"]) + ["all"]:
        p = psd[region_indices(cfg, r)].mean(axis=0)
        for k, v in spectrum_features(freqs, p, cfg).items():
            reg[f"{k}_{r}"] = v
    post = psd[region_indices(cfg, "posterior")].mean(axis=0)
    reg["iaf_posterior"], reg["iaf_peak_at_edge"] = iaf_peak(freqs, post, cfg["alpha_search"])
    reg["iaf_cog_posterior"] = iaf_cog(freqs, post, cfg["alpha_search"])
    ch = {}
    for i, c in enumerate(cfg["channels"]):
        fe = spectrum_features(freqs, psd[i], cfg)
        for k in ("rel_delta", "rel_theta", "rel_alpha", "rel_beta", "theta_alpha"):
            ch[f"{k}__{c}"] = fe[k]
    return reg, ch


def fig_welch_demo(cfg: dict, parts: pd.DataFrame, source: str, fig_dir: Path, log, suffix: str = "") -> None:
    """Periodogram vs Welch with different windows (F5)."""
    pid = parts.loc[parts["group"] == "CN", "participant_id"].iloc[0]
    z = np.load(get_path(cfg, "interim") / f"epochs_{source}" / f"{pid}.npz")
    x = continuous(z["epochs"])[cfg["channels"].index("O1")].astype(np.float64) * 1e6
    fs = cfg["fs"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    f, p = signal.periodogram(x, fs=fs, window="boxcar", detrend="constant")
    ax.semilogy(f[1:], p[1:], color="lightgrey", lw=0.5, label=f"periodogram ({x.size / fs:.0f} s, rect.)")
    cols = plt.cm.viridis(np.linspace(0, 0.85, 4))
    for c, win in zip(cols, (1, 2, 4, 8)):
        n = int(win * fs)
        f, p = signal.welch(x, fs=fs, window="hann", nperseg=n, noverlap=n // 2)
        ax.semilogy(f[1:], p[1:], color=c, lw=1.3, label=f"Welch Hann {win} s (Δf = {1 / win:g} Hz)")
    ax.set_xlim(0, 30)
    ax.set_ylim(1e-3, None)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title("Resolution vs variance: window length")
    ax.legend(fontsize=8)
    ax = axes[1]
    n = int(4 * fs)
    for win, ls in (("boxcar", "-"), ("hann", "-")):
        f, p = signal.welch(x, fs=fs, window=win, nperseg=n, noverlap=n // 2)
        ax.semilogy(f[1:], p[1:], lw=1.3, ls=ls,
                    label={"boxcar": "rectangular", "hann": "Hann"}[win] + " window, 4 s")
    ax.axvline(cfg["bandpass"][1], color="grey", ls=":", lw=1)
    ax.text(cfg["bandpass"][1], ax.get_ylim()[1], " 45 Hz low-pass edge", fontsize=8, va="top", color="grey")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title("Leakage: rectangular vs Hann window (visible in the stop-band)")
    ax.legend(fontsize=8)
    fig.suptitle(f"F5. Spectral estimation on one signal ({pid}, CN, O1, {source}, 5 min)")
    fig.tight_layout()
    save_fig(fig, f"F5_welch_demo{suffix}", fig_dir)
    log.info("F5 example: %s O1", pid)


def fig_group_spectra(cfg: dict, parts: pd.DataFrame, freqs: np.ndarray, psd: np.ndarray, source: str,
                      fig_dir: Path, suffix: str = "") -> None:
    """Group mean posterior spectra with bootstrap CIs (F6)."""
    post = psd[:, region_indices(cfg, "posterior")].mean(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, (lo, hi) in zip(axes, [(1, 40), (4, 15)]):
        mm = (freqs >= lo) & (freqs <= hi)
        for g in GROUP_ORDER:
            gi = (parts["group"] == g).to_numpy()
            mean_ci_line(ax, freqs[mm], 10 * np.log10(post[gi][:, mm]), GROUP_COLORS[g], g,
                         cfg["bootstrap_ci_n"], cfg["seed"])
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(lo, hi)
    for b in ("theta", "alpha"):
        lo, hi = cfg["bands"][b]
        axes[1].axvspan(lo, hi, color="grey", alpha=0.07 if b == "theta" else 0.14, lw=0)
        axes[1].text((lo + hi) / 2, axes[1].get_ylim()[1], {"theta": "θ", "alpha": "α"}[b], ha="center",
                     va="top")
    axes[0].set_ylabel("Posterior PSD (dB re 1 µV²/Hz)")
    axes[0].legend(title="Group (mean, 95% bootstrap CI)")
    axes[0].set_title("1-40 Hz")
    axes[1].set_title("Zoom 4-15 Hz")
    fig.suptitle(f"F6. Resting-state spectra, posterior channels (P3, Pz, P4, O1, O2), source = {source}")
    fig.tight_layout()
    save_fig(fig, f"F6_group_spectra{suffix}", fig_dir)


def fig_topomaps(cfg: dict, chan: pd.DataFrame, fig_dir: Path, source: str, suffix: str = "") -> None:
    """Topomaps of relative theta and alpha power (F7)."""
    info = montage_info(cfg)
    chs = cfg["channels"]
    feats = [("rel_theta", "Relative θ power (4-8 Hz)"), ("rel_alpha", "Relative α power (8-13 Hz)")]
    cols = GROUP_ORDER + ["AD−CN", "FTD−CN"]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.6))
    for r, (feat, label) in enumerate(feats):
        means = {g: chan.loc[chan["group"] == g, [f"{feat}__{c}" for c in chs]].mean().to_numpy()
                 for g in GROUP_ORDER}
        vmin = min(v.min() for v in means.values())
        vmax = max(v.max() for v in means.values())
        diffs = {"AD−CN": means["AD"] - means["CN"], "FTD−CN": means["FTD"] - means["CN"]}
        dmax = max(np.abs(v).max() for v in diffs.values())
        for c, col in enumerate(cols):
            ax = axes[r, c]
            if col in means:
                im, _ = mne.viz.plot_topomap(means[col], info, axes=ax, show=False, cmap="viridis",
                                             vlim=(vmin, vmax), contours=4)
                if c == 2:
                    cb = fig.colorbar(im, ax=axes[r, :3].tolist(), shrink=0.7, pad=0.02)
                    cb.set_label("Relative power (fraction of 1-45 Hz)")
            else:
                im, _ = mne.viz.plot_topomap(diffs[col], info, axes=ax, show=False, cmap="RdBu_r",
                                             vlim=(-dmax, dmax), contours=4)
                if c == 4:
                    cb = fig.colorbar(im, ax=axes[r, 3:].tolist(), shrink=0.7, pad=0.02)
                    cb.set_label("Difference of group means")
            n = int(chan.loc[chan["group"] == col, f"{feat}__{chs[0]}"].notna().sum()) if col in means else None
            ax.set_title(f"{col} (n={n})" if n else col)
        axes[r, 0].text(-0.25, 0.5, label, transform=axes[r, 0].transAxes, rotation=90, va="center",
                        ha="center", fontsize=10)
    fig.suptitle(f"F7. Topography of relative θ and α power (group means), source = {source}")
    save_fig(fig, f"F7_topomaps{suffix}", fig_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["deriv", "own"], default="deriv")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging(f"03_spectral_{args.source}", cfg)
    set_style()
    parts = read_participants(get_path(cfg, "raw"), cfg)
    tab_dir, fig_dir = get_path(cfg, "tables"), get_path(cfg, "figures")

    for win in cfg["robustness"]["welch_window_sec"]:
        res = compute_psd(cfg, parts, args.source, win, args.force, log)
        if win == cfg["welch"]["window_sec"]:
            main_res = res
    freqs, psd = main_res["freqs"], main_res["psd"]
    log.info("Frequency resolution %.3f Hz; PSD shape %s", freqs[1] - freqs[0], psd.shape)
    if np.isnan(psd).any():
        log.warning("NaN PSD for: %s", list(parts["participant_id"][np.isnan(psd).any(axis=(1, 2))]))

    reg_rows, ch_rows = [], []
    for i, pid in enumerate(parts["participant_id"]):
        reg, ch = features_from_psd(cfg, freqs, psd[i])
        reg_rows.append({"participant_id": pid, **reg, "n_epochs_kept": int(main_res["n_epochs_kept"][i])})
        ch_rows.append({"participant_id": pid, **ch})
    feats = parts[META_COLS].merge(pd.DataFrame(reg_rows), on="participant_id")
    feats.insert(5, "source", args.source)
    chan = parts[META_COLS].merge(pd.DataFrame(ch_rows), on="participant_id")
    chan.insert(5, "source", args.source)

    suffix = "" if args.source == cfg["default_source"] else f"_{args.source}"
    feats.to_csv(tab_dir / f"features_spectral{suffix}.csv", index=False)
    chan.to_csv(tab_dir / f"features_spectral_channels{suffix}.csv", index=False)

    show = ["theta_alpha_posterior", "iaf_posterior", "iaf_cog_posterior", "rel_theta_posterior",
            "rel_alpha_posterior", "slow_fast_posterior", "sef95_all"]
    log.info("Group medians:\n%s", feats.groupby("group", observed=True)[show].median().T.to_string())
    log.info("IAF peak at edge of %s Hz: %d participants (%s)", cfg["alpha_search"],
             int(feats["iaf_peak_at_edge"].sum()),
             feats.loc[feats["iaf_peak_at_edge"], ["participant_id", "group", "iaf_posterior"]].values.tolist())
    log.info("NaN counts in features: %d", int(feats.drop(columns=META_COLS + ["source"]).isna().sum().sum()))
    rel_sum = feats[[f"rel_{b}_all" for b in cfg["bands"]]].sum(axis=1, min_count=1).dropna()
    log.info("Sum of relative band powers (all): %.4f-%.4f (should be 1)", rel_sum.min(), rel_sum.max())

    if not args.no_figures:
        fig_welch_demo(cfg, parts, args.source, fig_dir, log, suffix)
        fig_group_spectra(cfg, parts, freqs, psd, args.source, fig_dir, suffix)
        fig_topomaps(cfg, chan, fig_dir, args.source, suffix)
    log.info("Done.")


if __name__ == "__main__":
    main()
