"""Exploratory: IAAFT surrogate test of entropy."""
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
from src.nonlinear import iaaft_surrogate, perm_entropy, sample_entropy  # noqa: E402
from src.plotting import GROUP_COLORS, GROUP_ORDER, group_strip, save_fig, set_style  # noqa: E402
from src.stats import cliffs_delta, cliffs_delta_ci, kruskal_eta2, mwu, partial_spearman  # noqa: E402
from src.utils import get_path, load_config, setup_logging  # noqa: E402

MEASURES = ["sampen", "permen"]


def participant(cfg: dict, pid: str, z) -> dict:
    se, sg = cfg["sampen"], cfg["exploratory"]["surrogate"]
    keep = z["keep"]
    if keep.sum() == 0:
        return {"participant_id": pid}
    rng = np.random.default_rng(cfg["seed"] + int(pid.split("-")[1]))
    valid = np.where(keep)[0]
    pick = np.sort(rng.choice(valid, size=min(se["n_epochs"], valid.size), replace=False))
    ep = signal.resample_poly(z["epochs"][pick].astype(np.float64), 1, cfg["fs"] // se["downsample_to"], axis=-1)
    srng = np.random.default_rng(cfg["seed"] + 100000 + int(pid.split("-")[1]))
    acc = {f"{m}_{k}": [] for m in MEASURES for k in ("orig", "surr")}
    for i in range(ep.shape[0]):
        for c in range(ep.shape[1]):
            x = ep[i, c]
            s = iaaft_surrogate(x, sg["n_iter"], srng)
            acc["sampen_orig"].append(sample_entropy(x, se["order"], se["r_factor"]))
            acc["sampen_surr"].append(sample_entropy(s, se["order"], se["r_factor"]))
            acc["permen_orig"].append(perm_entropy(x, sg["permen_order"], cfg["permen"]["delay"]))
            acc["permen_surr"].append(perm_entropy(s, sg["permen_order"], cfg["permen"]["delay"]))
    out = {"participant_id": pid}
    for k, v in acc.items():
        out[k] = float(np.nanmean(v))
    for m in MEASURES:
        out[f"{m}_diff"] = out[f"{m}_orig"] - out[f"{m}_surr"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging("13_surrogate_entropy", cfg)
    set_style()
    tab, fig_dir, interim = get_path(cfg, "tables"), get_path(cfg, "figures"), get_path(cfg, "interim")
    parts = read_participants(get_path(cfg, "raw"), cfg)
    cache = interim / "surrogate_entropy_deriv.parquet"
    if cache.exists() and not args.force:
        res = pd.read_parquet(cache)
    else:
        rows = []
        for pid in parts["participant_id"]:
            rows.append(participant(cfg, pid, np.load(interim / "epochs_deriv" / f"{pid}.npz")))
            log.info("%s done", pid)
        res = pd.DataFrame(rows)
        res.to_parquet(cache)
    d = parts[META_COLS].merge(res, on="participant_id", how="left")
    sp = pd.read_csv(tab / "features_specparam.csv")[["participant_id", "exponent_mean"]]
    nl = pd.read_csv(tab / "features_nonlinear.csv")[["participant_id", "sample_entropy_mean", "perm_entropy_o4_mean"]]
    d = d.merge(sp, on="participant_id").merge(nl, on="participant_id")
    d.to_csv(tab / "E4_surrogate_entropy.csv", index=False)
    log.info("EXPLORATORY (post hoc). Consistency with step 6: max |SampEn diff| = %.2e, max |PermEn diff| = %.2e",
             (d["sampen_orig"] - d["sample_entropy_mean"]).abs().max(),
             (d["permen_orig"] - d["perm_entropy_o4_mean"]).abs().max())
    log.info("Group medians:\n%s", d.groupby("group", observed=True)[
        [f"{m}_{k}" for m in MEASURES for k in ("orig", "surr", "diff")]].median().round(4).T.to_string())

    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for m in MEASURES:
        for k in ("orig", "surr", "diff"):
            col = f"{m}_{k}"
            vals = {g: d.loc[d["group"] == g, col].dropna().to_numpy(float) for g in GROUP_ORDER}
            h, p_kw, eta = kruskal_eta2([vals[g] for g in GROUP_ORDER])
            r_exp = partial_spearman(d, col, "exponent_mean", [])
            row = {"variable": col, "H": h, "p_kw": p_kw, "eta2_H": eta, "rho_with_exponent": r_exp["r"],
                   "p_rho_exponent": r_exp["p"]}
            for a, b in cfg["pairs"]:
                lo, hi = cliffs_delta_ci(vals[a], vals[b], cfg["bootstrap_n"], rng)
                row[f"delta_{a}_vs_{b}"] = cliffs_delta(vals[a], vals[b])
                row[f"ci_{a}_vs_{b}"] = f"[{lo:+.2f}, {hi:+.2f}]"
                row[f"p_{a}_vs_{b}"] = mwu(vals[a], vals[b])[1]
            rows.append(row)
        w = stats.wilcoxon(d[f"{m}_orig"], d[f"{m}_surr"], nan_policy="omit")
        log.info("%s: original vs surrogate (paired Wilcoxon, all participants): median diff %.4f, p = %.2e",
                 m, d[f"{m}_diff"].median(), w.pvalue)
    t = pd.DataFrame(rows)
    t.to_csv(tab / "E4_surrogate_entropy_tests.csv", index=False)
    log.info("Group tests and correlation with the exponent:\n%s", t.round(4).to_string(index=False))
    ad_cn = d[d["group"].isin(["AD", "CN"])].assign(is_AD=lambda x: (x["group"] == "AD").astype(float))
    for m in MEASURES:
        r = partial_spearman(ad_cn, f"{m}_diff", "is_AD", ["exponent_mean"])
        log.info("%s_diff vs AD (controlling exponent): rho = %.3f, p = %.4f, n = %d", m, r["r"], r["p"], r["n"])

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    labels = {"sampen": "Sample entropy", "permen": f"Permutation entropy (order {cfg['exploratory']['surrogate']['permen_order']})"}
    for r, m in enumerate(MEASURES):
        ax = axes[r, 0]
        for g in GROUP_ORDER:
            dd = d[d["group"] == g]
            ax.scatter(dd[f"{m}_surr"], dd[f"{m}_orig"], s=14, color=GROUP_COLORS[g], label=g, edgecolor="none")
        lims = [np.nanmin(d[[f"{m}_orig", f"{m}_surr"]].values), np.nanmax(d[[f"{m}_orig", f"{m}_surr"]].values)]
        ax.plot(lims, lims, "k--", lw=0.8)
        ax.set_xlabel(f"{labels[m]}: IAAFT surrogate")
        ax.set_ylabel(f"{labels[m]}: original EEG")
        ax.legend(fontsize=8)
        ax.set_title("Each dot = participant (mean of 30 epochs × 19 channels)", fontsize=9)
        group_strip(axes[r, 1], d, f"{m}_surr", f"{labels[m]} of surrogates", seed=cfg["seed"])
        axes[r, 1].set_title("Spectrum-only (surrogate) entropy", fontsize=10)
        group_strip(axes[r, 2], d, f"{m}_diff", "Original − surrogate", seed=cfg["seed"])
        axes[r, 2].axhline(0, color="grey", lw=0.8)
        axes[r, 2].set_title("Structure beyond the spectrum", fontsize=10)
    fig.suptitle("FE3 (exploratory). Entropy of EEG vs IAAFT surrogates with identical spectra")
    fig.tight_layout()
    save_fig(fig, "FE3_surrogate_entropy", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
