"""Robustness of the primary effects across processing settings."""
from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from src.io import read_participants  # noqa: E402
from src.nonlinear import spectral_entropy  # noqa: E402
from src.plotting import save_fig, set_style  # noqa: E402
from src.specparam_feats import fit_one  # noqa: E402
from src.spectral import band_power, iaf_peak, individual_band_ratio  # noqa: E402
from src.stats import cliffs_delta, fdr, mwu  # noqa: E402
from src.utils import get_path, load_config, region_indices, setup_logging  # noqa: E402

FEATURES = ["theta_alpha", "iaf", "exponent", "alpha_pw", "spectral_entropy", "sample_entropy"]
LABELS = {"theta_alpha": "θ/α", "iaf": "IAF", "exponent": "Exponent", "alpha_pw": "α PW",
          "spectral_entropy": "Spectral entropy", "sample_entropy": "Sample entropy"}
PARAMS = ["source", "window", "sp_range", "mode", "channels", "alpha_bounds"]


def psd_path(interim: Path, source: str, win: float, main_win: float) -> Path:
    return interim / (f"psd_{source}.npz" if win == main_win else f"psd_{source}_w{win:g}.npz")


def fit_task(args: tuple) -> list[dict]:
    """Specparam fits of one participant for one setting."""
    cfg, key, pid, freqs, psd = args
    source, win, rng, mode = key
    out = []
    regions = {"posterior": region_indices(cfg, "posterior"), "all": region_indices(cfg, "all")}
    for i, ch in enumerate(cfg["channels"]):
        r = fit_one(freqs, psd[i], cfg, aperiodic_mode=mode, freq_range=list(rng))
        out.append({"target": ch, "exponent": r["exponent"], "alpha_pw": np.nan})
    for reg, idx in regions.items():
        r = fit_one(freqs, psd[idx].mean(axis=0), cfg, aperiodic_mode=mode, freq_range=list(rng))
        out.append({"target": f"region:{reg}", "exponent": r["exponent"],
                    "alpha_pw": r["alpha_pw"] if r["fit_ok"] else np.nan})
    return [{"source": source, "window": win, "sp_range": f"{rng[0]}-{rng[1]}", "mode": mode,
             "participant_id": pid, **o} for o in out]


def run_fits(cfg: dict, parts: pd.DataFrame, force: bool, log) -> pd.DataFrame:
    interim = get_path(cfg, "interim")
    cache = interim / "robustness_fits.parquet"
    if cache.exists() and not force:
        log.info("Loaded %s", cache.name)
        return pd.read_parquet(cache)
    rb = cfg["robustness"]
    tasks = []
    for source, win in itertools.product(rb["source"], rb["welch_window_sec"]):
        z = np.load(psd_path(interim, source, win, cfg["welch"]["window_sec"]))
        ids, freqs, psd_all = list(z["ids"]), z["freqs"], z["psd"]
        for rng, mode in itertools.product(rb["specparam_range"], rb["aperiodic_mode"]):
            for pid in parts["participant_id"]:
                tasks.append((cfg, (source, win, tuple(rng), mode), pid, freqs,
                              psd_all[ids.index(pid)].copy()))
        del psd_all
    log.info("Specparam tasks: %d (participant x source x window x range x mode)", len(tasks))
    rows = []
    with ProcessPoolExecutor(max_workers=cfg["robustness"]["n_jobs"]) as ex:
        for k, res in enumerate(ex.map(fit_task, tasks, chunksize=8)):
            rows.extend(res)
            if (k + 1) % 400 == 0:
                log.info("  %d / %d", k + 1, len(tasks))
    fits = pd.DataFrame(rows)
    fits.to_parquet(cache)
    return fits


def config_features(cfg: dict, parts: pd.DataFrame, fits: pd.DataFrame, log) -> pd.DataFrame:
    """Primary features for every participant and configuration."""
    interim, tab = get_path(cfg, "interim"), get_path(cfg, "tables")
    rb = cfg["robustness"]
    chans = cfg["channels"]
    sampen = {}
    for s in rb["source"]:
        sfx = "" if s == cfg["default_source"] else f"_{s}"
        sampen[s] = pd.read_csv(tab / f"features_nonlinear_channels{sfx}.csv").set_index("participant_id")
    fit_idx = fits.set_index(["source", "window", "sp_range", "mode", "participant_id", "target"]).sort_index()
    rows = []
    for source, win in itertools.product(rb["source"], rb["welch_window_sec"]):
        z = np.load(psd_path(interim, source, win, cfg["welch"]["window_sec"]))
        freqs, psd, ids = z["freqs"], z["psd"], list(z["ids"])
        for chset, ab in itertools.product(rb["channels"], rb["alpha_bounds"]):
            idx = region_indices(cfg, chset)
            names = [chans[i] for i in idx]
            for pid in parts["participant_id"]:
                p = psd[ids.index(pid)]
                reg = p[idx].mean(axis=0)
                if not np.all(np.isfinite(reg)):
                    base = {k: np.nan for k in ("theta_alpha", "iaf", "spectral_entropy", "sample_entropy")}
                else:
                    iaf, _ = iaf_peak(freqs, reg, cfg["alpha_search"])
                    if ab == "fixed":
                        ta = band_power(freqs, reg, *cfg["bands"]["theta"]) / band_power(freqs, reg, *cfg["bands"]["alpha"])
                    else:
                        ta = individual_band_ratio(freqs, reg, iaf, cfg)
                    spe = np.mean([spectral_entropy(freqs, p[i], cfg["spectral_entropy_range"]) for i in idx])
                    se = sampen[source].loc[pid, [f"sample_entropy__{c}" for c in names]].astype(float).mean()
                    base = {"theta_alpha": ta, "iaf": iaf, "spectral_entropy": spe, "sample_entropy": se}
                for rng, mode in itertools.product(rb["specparam_range"], rb["aperiodic_mode"]):
                    rs = f"{rng[0]}-{rng[1]}"
                    f = fit_idx.loc[(source, win, rs, mode, pid)]
                    rows.append({"source": source, "window": win, "sp_range": rs, "mode": mode, "channels": chset,
                                 "alpha_bounds": ab, "participant_id": pid, **base,
                                 "exponent": f.loc[names, "exponent"].astype(float).mean(),
                                 "alpha_pw": float(f.loc[f"region:{chset}", "alpha_pw"])})
    out = pd.DataFrame(rows).merge(parts[["participant_id", "group"]], on="participant_id")
    log.info("Configuration feature table: %d rows (%d configs x %d participants)", len(out),
             len(out) // len(parts), len(parts))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging("08_robustness", cfg)
    set_style()
    rb = cfg["robustness"]
    parts = read_participants(get_path(cfg, "raw"), cfg)
    tab_dir, fig_dir = get_path(cfg, "tables"), get_path(cfg, "figures")

    fits = run_fits(cfg, parts, args.force, log)
    feats = config_features(cfg, parts, fits, log)

    rows = []
    for key, d in feats.groupby(PARAMS, sort=False):
        sub = []
        for f in FEATURES:
            for a, b in rb["pairs"]:
                x = d.loc[d["group"] == a, f].dropna().to_numpy(float)
                y = d.loc[d["group"] == b, f].dropna().to_numpy(float)
                _, p = mwu(x, y)
                sub.append({**dict(zip(PARAMS, key)), "feature": f, "pair": f"{a} vs {b}", "n_a": x.size,
                            "n_b": y.size, "cliffs_delta": cliffs_delta(x, y), "p": p})
        sub = pd.DataFrame(sub)
        sub["p_fdr"] = fdr(sub["p"])
        rows.append(sub)
    lng = pd.concat(rows, ignore_index=True)
    lng["config"] = lng[PARAMS].astype(str).agg("|".join, axis=1)
    alpha = cfg["alpha_level"]
    lng["significant"] = lng["p_fdr"] < alpha
    base_key = {"source": cfg["default_source"], "window": cfg["welch"]["window_sec"],
                "sp_range": f"{cfg['specparam']['freq_range'][0]}-{cfg['specparam']['freq_range'][1]}",
                "mode": cfg["specparam"]["aperiodic_mode"], "channels": "posterior", "alpha_bounds": "fixed"}
    is_base = np.all([lng[k].astype(str) == str(v) for k, v in base_key.items()], axis=0)
    base = lng[is_base].set_index(["feature", "pair"])
    lng["base_sign"] = [np.sign(base.loc[(f, p), "cliffs_delta"]) for f, p in zip(lng["feature"], lng["pair"])]
    lng["holds"] = lng["significant"] & (np.sign(lng["cliffs_delta"]) == lng["base_sign"])
    lng.to_csv(tab_dir / "T5_robustness_long.csv", index=False)
    n_cfg = lng["config"].nunique()
    log.info("Configurations: %d; baseline: %s", n_cfg, base_key)
    log.info("N per group range across configs: n_a %d-%d, n_b %d-%d", lng["n_a"].min(), lng["n_a"].max(),
             lng["n_b"].min(), lng["n_b"].max())

    summ = (lng.groupby(["feature", "pair"], sort=False)
            .agg(n_configs=("config", "size"), baseline_delta=("cliffs_delta", lambda s: np.nan),
                 delta_median=("cliffs_delta", "median"), delta_min=("cliffs_delta", "min"),
                 delta_max=("cliffs_delta", "max"), pct_significant=("significant", "mean"),
                 pct_same_sign=("cliffs_delta", lambda s: np.nan), pct_holds=("holds", "mean"))
            .reset_index())
    for i, r in summ.iterrows():
        b = base.loc[(r["feature"], r["pair"])]
        d = lng[(lng["feature"] == r["feature"]) & (lng["pair"] == r["pair"])]
        summ.loc[i, "baseline_delta"] = b["cliffs_delta"]
        summ.loc[i, "baseline_p_fdr"] = b["p_fdr"]
        summ.loc[i, "pct_same_sign"] = (np.sign(d["cliffs_delta"]) == np.sign(b["cliffs_delta"])).mean()
    for c in ("pct_significant", "pct_same_sign", "pct_holds"):
        summ[c] = 100 * summ[c]
    summ["verdict"] = np.where(summ["pct_holds"] >= 100 * rb["robust_fraction"], "robust",
                               np.where(summ["pct_significant"] == 0, "consistently n.s.", "method-dependent"))
    summ.to_csv(tab_dir / "T5_robustness_summary.csv", index=False)
    log.info("Robustness summary:\n%s", summ.round(3).to_string(index=False))

    byp = []
    for prm in PARAMS:
        g = lng.groupby(["feature", "pair", prm])
        t = g.agg(pct_holds=("holds", "mean"), delta_median=("cliffs_delta", "median")).reset_index()
        t = t.rename(columns={prm: "value"})
        t.insert(2, "parameter", prm)
        t["value"] = t["value"].astype(str)
        byp.append(t)
    byp = pd.concat(byp, ignore_index=True)
    byp["pct_holds"] *= 100
    byp.to_csv(tab_dir / "T5_robustness_by_parameter.csv", index=False)
    piv = byp.pivot_table(index=["feature", "pair"], columns=["parameter", "value"], values="pct_holds")
    log.info("%% configurations where the baseline conclusion holds, by parameter value:\n%s",
             piv.round(0).to_string())

    order = (lng[PARAMS].drop_duplicates()
             .sort_values(["source", "mode", "sp_range", "window", "channels", "alpha_bounds"],
                          key=lambda s: s.astype(str)))
    order["config"] = order[PARAMS].astype(str).agg("|".join, axis=1)
    cfg_order = order["config"].tolist()
    rows_order = [(f, p) for f in FEATURES for p in [f"{a} vs {b}" for a, b in rb["pairs"]]]
    M = np.full((len(rows_order), len(cfg_order)), np.nan)
    S = np.zeros_like(M, dtype=bool)
    li = lng.set_index(["feature", "pair", "config"])
    for i, (f, p) in enumerate(rows_order):
        for j, c in enumerate(cfg_order):
            M[i, j] = li.loc[(f, p, c), "cliffs_delta"]
            S[i, j] = li.loc[(f, p, c), "significant"]
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[len(rows_order), len(PARAMS) * 0.9], width_ratios=[40, 1],
                          hspace=0.05, wspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    yy, xx = np.where(S)
    ax.scatter(xx, yy, s=6, color="black", marker="o", lw=0)
    ax.set_yticks(range(len(rows_order)))
    summ_i = summ.set_index(["feature", "pair"])
    ax.set_yticklabels([f"{LABELS[f]} — {p}  [{summ_i.loc[(f, p), 'pct_holds']:.0f}%, "
                        f"{summ_i.loc[(f, p), 'verdict']}]" for f, p in rows_order], fontsize=8)
    ax.set_xticks([])
    jb = cfg_order.index("|".join(str(base_key[k]) for k in PARAMS))
    ax.add_patch(plt.Rectangle((jb - 0.5, -0.5), 1, len(rows_order), fill=False, ec="lime", lw=1.5))
    ax.set_title(f"F15. Robustness of primary effects across {n_cfg} processing configurations "
                 f"(colour: Cliff's δ; dot: p_FDR < {alpha}; green box: baseline; [% configs where the "
                 "baseline conclusion holds])", fontsize=10)
    cax = fig.add_subplot(gs[0, 1])
    fig.colorbar(im, cax=cax).set_label("Cliff's δ (first group higher > 0)")
    axp = fig.add_subplot(gs[1, 0], sharex=ax)
    P = np.zeros((len(PARAMS), len(cfg_order)))
    labels = []
    for k, prm in enumerate(PARAMS):
        vals = sorted(order[prm].astype(str).unique())
        P[k] = [vals.index(v) / max(1, len(vals) - 1) for v in order[prm].astype(str)]
        labels.append(f"{prm}: " + " / ".join(f"{v}" for v in vals) + "  (light → dark)")
    axp.imshow(P, aspect="auto", cmap=ListedColormap(plt.cm.Greys(np.linspace(0.15, 0.8, 256))),
               interpolation="nearest")
    axp.set_yticks(range(len(PARAMS)))
    axp.set_yticklabels(labels, fontsize=8)
    axp.set_xlabel("Configuration")
    save_fig(fig, "F15_robustness_heatmap", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
