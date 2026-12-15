"""Entropy and DFA features."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal, stats  # noqa: E402

from src.io import META_COLS, read_participants  # noqa: E402
from src.nonlinear import (alpha_envelope, dfa_exponent, perm_entropy, sample_entropy,  # noqa: E402
                           spectral_entropy)
from src.plotting import GROUP_COLORS, GROUP_ORDER, group_strip, save_fig, set_style  # noqa: E402
from src.preprocessing import continuous  # noqa: E402
from src.stats import partial_spearman  # noqa: E402
from src.utils import get_path, load_config, region_indices, setup_logging  # noqa: E402


def participant_features(cfg: dict, pid: str, z, psd: np.ndarray, freqs: np.ndarray) -> dict:
    se, pe, dfa = cfg["sampen"], cfg["permen"], cfg["dfa"]
    fs = cfg["fs"]
    chans = cfg["channels"]
    post = region_indices(cfg, "posterior")
    out = {"participant_id": pid}
    keep = z["keep"]
    if keep.sum() == 0:
        return out
    spe = np.array([spectral_entropy(freqs, psd[c], cfg["spectral_entropy_range"]) for c in range(len(chans))])
    rng = np.random.default_rng(cfg["seed"] + int(pid.split("-")[1]))
    valid = np.where(keep)[0]
    pick = np.sort(rng.choice(valid, size=min(se["n_epochs"], valid.size), replace=False))
    ep = z["epochs"][pick].astype(np.float64)
    down = fs // se["downsample_to"]
    ep = signal.resample_poly(ep, 1, down, axis=-1)
    sam = np.full((len(pick), len(chans)), np.nan)
    per = {o: np.full((len(pick), len(chans)), np.nan) for o in pe["orders"]}
    for i in range(len(pick)):
        for c in range(len(chans)):
            x = ep[i, c]
            sam[i, c] = sample_entropy(x, se["order"], se["r_factor"])
            for o in pe["orders"]:
                per[o][i, c] = perm_entropy(x, o, pe["delay"])
    sam_ch = np.nanmean(sam, axis=0)
    xc = continuous(z["epochs"]).astype(np.float64)
    dfa_ch = np.array([dfa_exponent(alpha_envelope(xc[c], fs, dfa["band"]), fs, dfa["min_win_sec"],
                                    dfa["max_win_sec"], dfa["n_windows"], dfa["overlap"])[0]
                       for c in range(len(chans))])
    out.update({
        "spectral_entropy_mean": float(np.nanmean(spe)), "spectral_entropy_posterior": float(np.nanmean(spe[post])),
        "sample_entropy_mean": float(np.nanmean(sam_ch)), "sample_entropy_posterior": float(np.nanmean(sam_ch[post])),
        "n_epochs_sampen": int(len(pick)), "n_sampen_nonfinite": int(np.isnan(sam).sum()),
        "dfa_alpha_env_mean": float(np.mean(dfa_ch)), "dfa_alpha_env_posterior": float(np.mean(dfa_ch[post])),
    })
    for o in pe["orders"]:
        out[f"perm_entropy_o{o}_mean"] = float(np.nanmean(per[o]))
        out[f"perm_entropy_o{o}_posterior"] = float(np.nanmean(per[o][:, post]))
    for c, ch in enumerate(chans):
        out[f"spectral_entropy__{ch}"] = spe[c]
        out[f"sample_entropy__{ch}"] = sam_ch[c]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["deriv", "own"], default="deriv")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging(f"06_nonlinear_{args.source}", cfg)
    set_style()
    parts = read_participants(get_path(cfg, "raw"), cfg)
    tab_dir, fig_dir, interim = get_path(cfg, "tables"), get_path(cfg, "figures"), get_path(cfg, "interim")
    suffix = "" if args.source == cfg["default_source"] else f"_{args.source}"
    cache = interim / f"nonlinear_{args.source}.parquet"

    if cache.exists() and not args.force:
        res = pd.read_parquet(cache)
        log.info("Loaded cache %s", cache.name)
    else:
        zp = np.load(interim / f"psd_{args.source}.npz")
        ids = list(zp["ids"])
        rows = []
        for pid in parts["participant_id"]:
            z = np.load(interim / f"epochs_{args.source}" / f"{pid}.npz")
            rows.append(participant_features(cfg, pid, z, zp["psd"][ids.index(pid)], zp["freqs"]))
            log.info("%s done", pid)
        res = pd.DataFrame(rows)
        res.to_parquet(cache)

    ch_cols = [c for c in res.columns if "__" in c]
    feats = parts[META_COLS].merge(res.drop(columns=ch_cols), on="participant_id", how="left")
    feats.insert(5, "source", args.source)
    feats.to_csv(tab_dir / f"features_nonlinear{suffix}.csv", index=False)
    parts[META_COLS].merge(res[["participant_id"] + ch_cols], on="participant_id", how="left").to_csv(
        tab_dir / f"features_nonlinear_channels{suffix}.csv", index=False)
    show = ["spectral_entropy_mean", "sample_entropy_mean", "perm_entropy_o3_mean", "perm_entropy_o4_mean",
            "perm_entropy_o5_mean", "dfa_alpha_env_mean", "dfa_alpha_env_posterior", "n_epochs_sampen"]
    log.info("Group medians:\n%s", feats.groupby("group", observed=True)[show].median().round(4).T.to_string())
    log.info("Non-finite sample entropy values (no template matches): %d", int(feats["n_sampen_nonfinite"].sum()))
    log.info("Participants with <30 epochs for SampEn: %s",
             feats.loc[feats["n_epochs_sampen"] < cfg["sampen"]["n_epochs"], ["participant_id", "n_epochs_sampen"]]
             .values.tolist())

    spec = pd.read_csv(tab_dir / f"features_specparam{suffix}.csv")[["participant_id", "exponent_mean"]]
    d = feats.merge(spec, on="participant_id")
    d["is_AD"] = (d["group"] == "AD").astype(float)
    ents = ["spectral_entropy_mean", "sample_entropy_mean", "perm_entropy_o3_mean", "perm_entropy_o4_mean",
            "perm_entropy_o5_mean"]
    rows = []
    for e in ents:
        r = partial_spearman(d, e, "exponent_mean", [])
        rows.append({"feature": e, "analysis": "all participants: entropy vs exponent", "covariates": "", **r})
        adcn = d[d["group"].isin(["AD", "CN"])]
        for cov, lab in (([], ""), (["exponent_mean"], "exponent_mean")):
            r = partial_spearman(adcn, e, "is_AD", cov)
            rows.append({"feature": e, "analysis": "AD vs CN: entropy vs group (AD=1)", "covariates": lab, **r})
        pat = d[d["group"].isin(["AD", "FTD"])]
        for cov, lab in ((["is_AD", "age"], "group, age"), (["is_AD", "age", "exponent_mean"],
                                                          "group, age, exponent_mean")):
            r = partial_spearman(pat, e, "mmse", cov)
            rows.append({"feature": e, "analysis": "patients: entropy vs MMSE", "covariates": lab, **r})
    h5 = pd.DataFrame(rows)
    h5.to_csv(tab_dir / f"h5_entropy_exponent{suffix}.csv", index=False)
    log.info("H5:\n%s", h5.round(4).to_string(index=False))

    if args.source != cfg["default_source"]:
        log.info("Done (no figures for non-default source).")
        return
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    seed = cfg["seed"]
    group_strip(axes[0, 0], feats, "spectral_entropy_mean", "Spectral entropy (normalized, 1-45 Hz)", seed=seed)
    group_strip(axes[0, 1], feats, "sample_entropy_mean", "Sample entropy (m=2, r=0.2 SD)", seed=seed)
    group_strip(axes[0, 2], feats, "perm_entropy_o4_mean", "Permutation entropy (order 4, normalized)", seed=seed)
    group_strip(axes[1, 0], feats, "dfa_alpha_env_mean", "DFA exponent of α envelope", seed=seed)
    axes[1, 0].axhline(0.5, color="grey", ls=":", lw=1)
    for ax, e, lab in ((axes[1, 1], "spectral_entropy_mean", "Spectral entropy"),
                       (axes[1, 2], "sample_entropy_mean", "Sample entropy")):
        for g in GROUP_ORDER:
            dd = d[d["group"] == g]
            ax.scatter(dd["exponent_mean"], dd[e], s=14, color=GROUP_COLORS[g], label=g, edgecolor="none")
        r = h5[(h5["feature"] == e) & (h5["analysis"].str.startswith("all"))].iloc[0]
        ax.set_title(f"{lab} vs exponent: Spearman ρ = {r['r']:+.2f}, p = {r['p']:.2g} (n={int(r['n'])})",
                     fontsize=9)
        ax.set_xlabel("Aperiodic exponent (mean of channels)")
        ax.set_ylabel(lab)
        ax.legend(fontsize=8)
    for ax, t in zip(axes[0], ["Spectral entropy", "Sample entropy", "Permutation entropy"]):
        ax.set_title(t)
    axes[1, 0].set_title("DFA of α amplitude envelope (dotted: 0.5 = uncorrelated)")
    fig.suptitle("F12. Nonlinear measures by group (bar = median) and their relation to the aperiodic exponent")
    fig.tight_layout()
    save_fig(fig, "F12_nonlinear", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
