"""Group statistics and MMSE correlations."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy import stats  # noqa: E402

from src.io import META_COLS, read_participants  # noqa: E402
from src.plotting import GROUP_COLORS, GROUP_ORDER, save_fig, set_style  # noqa: E402
from src.stats import fdr, group_comparison, mwu, cliffs_delta, partial_spearman  # noqa: E402
from src.utils import get_path, load_config, setup_logging  # noqa: E402

LABELS = {
    "theta_alpha_posterior": "θ/α power ratio (posterior)",
    "iaf_posterior": "IAF, peak (posterior, Hz)",
    "exponent_mean": "Aperiodic exponent (all channels)",
    "alpha_pw_posterior": "α peak power above 1/f (posterior)",
    "spectral_entropy_mean": "Spectral entropy (normalized)",
    "sample_entropy_mean": "Sample entropy",
}

FEATURE_FILES = ["features_spectral", "features_specparam", "features_timefreq", "features_nonlinear"]

SECONDARY = [
    "rel_delta_posterior", "rel_theta_posterior", "rel_alpha_posterior", "rel_beta_posterior",
    "rel_gamma_posterior", "slow_fast_posterior", "theta_alpha_all", "iaf_cog_posterior", "sef95_all",
    "offset_mean", "exponent_posterior", "alpha_cf_posterior", "alpha_bw_posterior",
    "flat_theta_alpha_posterior", "flat_theta_posterior", "flat_alpha_posterior",
    "exponent_frontal", "exponent_central", "exponent_temporal", "exponent_parietal", "exponent_occipital",
    "iaf_sd_epochs", "alpha_power_cv_epochs",
    "perm_entropy_o3_mean", "perm_entropy_o4_mean", "perm_entropy_o5_mean",
    "dfa_alpha_env_mean", "dfa_alpha_env_posterior",
]


def load_features(cfg: dict, suffix: str, log) -> pd.DataFrame:
    tab = get_path(cfg, "tables")
    parts = read_participants(get_path(cfg, "raw"), cfg)
    df = parts[META_COLS].copy()
    for name in FEATURE_FILES:
        p = tab / f"{name}{suffix}.csv"
        if not p.exists():
            log.warning("Missing %s (step not run yet)", p.name)
            continue
        f = pd.read_csv(p)
        f = f.drop(columns=[c for c in META_COLS[1:] if c in f.columns])
        if "source" in f.columns:
            f = f.drop(columns="source")
        dup = [c for c in f.columns if c in df.columns and c != "participant_id"]
        f = f.drop(columns=dup)
        df = df.merge(f, on="participant_id", how="left")
        log.info("Merged %s: %d rows, %d columns", p.name, len(f), f.shape[1] - 1)
    df["group"] = pd.Categorical(df["group"], GROUP_ORDER, ordered=True)
    return df


def fmt_delta(r: pd.Series) -> str:
    return f"{r['cliffs_delta']:+.2f} [{r['delta_ci_lo']:+.2f}, {r['delta_ci_hi']:+.2f}]"


def run_family(df: pd.DataFrame, feats: list[str], cfg: dict, family: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    w, lng = group_comparison(df, feats, GROUP_ORDER, cfg["pairs"], cfg["bootstrap_n"], cfg["seed"])
    w["p_kw_fdr"] = fdr(w["p_kw"])
    lng["p_fdr"] = fdr(lng["p"])
    w["family"] = family
    lng["family"] = family
    for pair, d in lng.groupby("pair", sort=False):
        d = d.set_index("feature")
        key = pair.replace(" vs ", "_vs_")
        w[f"delta_{key}"] = w["feature"].map(d.apply(fmt_delta, axis=1))
        w[f"p_{key}"] = w["feature"].map(d["p"])
        w[f"p_fdr_{key}"] = w["feature"].map(d["p_fdr"])
    return w, lng


def age_sensitivity(df: pd.DataFrame, feats: list[str], log) -> pd.DataFrame:
    """Group effect adjusted for age (OLS and rank ANCOVA)."""
    rows = []
    for f in feats:
        d = df[["group", "age", f]].dropna().copy()
        d["group"] = d["group"].astype(str)
        d = d.rename(columns={f: "y"})
        for kind in ("OLS", "rank ANCOVA"):
            dd = d.copy()
            if kind == "rank ANCOVA":
                dd["y"] = stats.rankdata(dd["y"])
                dd["age"] = stats.rankdata(dd["age"])
            m = smf.ols("y ~ C(group, Treatment('CN')) + age", data=dd).fit()
            an = m.compare_f_test(smf.ols("y ~ age", data=dd).fit())
            row = {"feature": f, "model": kind, "n": int(m.nobs), "group_F": an[0], "group_p": an[1],
                   "age_beta": m.params["age"], "age_p": m.pvalues["age"],
                   "resid_shapiro_p": stats.shapiro(m.resid).pvalue}
            for g in ("AD", "FTD"):
                k = f"C(group, Treatment('CN'))[T.{g}]"
                row[f"{g}_vs_CN_beta"] = m.params[k]
                row[f"{g}_vs_CN_p"] = m.pvalues[k]
            rows.append(row)
    out = pd.DataFrame(rows)
    log.info("Age sensitivity:\n%s", out.round(4).to_string(index=False))
    return out


def mmse_correlations(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    rows = []
    pat = df[df["group"].isin(["AD", "FTD"])].copy()
    pat["is_AD"] = (pat["group"] == "AD").astype(float)
    ad = df[df["group"] == "AD"]
    for analysis, d, cov in (("patients (AD+FTD), covariates: group, age", pat, ["is_AD", "age"]),
                             ("AD only, covariate: age", ad, ["age"])):
        sub = []
        for f in feats:
            r = partial_spearman(d, f, "mmse", cov)
            sub.append({"analysis": analysis, "feature": f, **r})
        sub = pd.DataFrame(sub)
        sub["p_fdr"] = fdr(sub["p"])
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def topography(df_ch: pd.DataFrame, chans: list[str], feats: list[str], pairs: list[list[str]]) -> pd.DataFrame:
    rows = []
    for feat in feats:
        for a, b in pairs:
            sub = []
            for c in chans:
                col = f"{feat}__{c}"
                x = df_ch.loc[df_ch["group"] == a, col].dropna().to_numpy(float)
                y = df_ch.loc[df_ch["group"] == b, col].dropna().to_numpy(float)
                u, p = mwu(x, y)
                sub.append({"feature": feat, "pair": f"{a} vs {b}", "channel": c, "n_a": x.size, "n_b": y.size,
                            "cliffs_delta": cliffs_delta(x, y), "p": p})
            sub = pd.DataFrame(sub)
            sub["p_fdr"] = fdr(sub["p"])
            rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def forest_plot(lng: pd.DataFrame, feats: list[str], fig_dir: Path, alpha: float) -> None:
    pair_style = {"AD vs CN": (GROUP_COLORS["AD"], "o"), "FTD vs CN": (GROUP_COLORS["FTD"], "s"),
                  "AD vs FTD": ("#555555", "D")}
    fig, ax = plt.subplots(figsize=(8.5, 0.9 * len(feats) + 1.5))
    y0 = 0
    yt, yl = [], []
    for f in feats:
        d = lng[lng["feature"] == f]
        for k, (pair, (col, mk)) in enumerate(pair_style.items()):
            r = d[d["pair"] == pair].iloc[0]
            y = y0 - k * 0.25
            sig = r["p_fdr"] < alpha
            ax.plot([r["delta_ci_lo"], r["delta_ci_hi"]], [y, y], color=col, lw=1.8)
            ax.plot(r["cliffs_delta"], y, marker=mk, color=col, ms=7, mfc=col if sig else "white", mew=1.5,
                    label=pair if f == feats[0] else None, ls="none")
        yt.append(y0 - 0.25)
        yl.append(f"{LABELS.get(f, f)}\n(n = {int(d['n_a'].iloc[0])}/{int(d['n_b'].iloc[0])}, "
                  f"{int(d.iloc[1]['n_a'])}/{int(d.iloc[1]['n_b'])})")
        y0 -= 1
    ax.axvline(0, color="grey", lw=1)
    for v in (-0.474, -0.33, -0.147, 0.147, 0.33, 0.474):
        ax.axvline(v, color="grey", lw=0.5, ls=":")
    ax.set_yticks(yt)
    ax.set_yticklabels([LABELS.get(f, f) for f in feats])
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Cliff's δ with 95% bootstrap CI  (δ > 0: first group higher)")
    ax.legend(title="Comparison (filled: p_FDR < 0.05)", loc="upper left", fontsize=8, framealpha=0.9)
    ax.set_title("F13. Effect sizes for the primary features\n"
                 "(dotted: |δ| = 0.147 / 0.33 / 0.474, small / medium / large)")
    fig.tight_layout()
    save_fig(fig, "F13_forest_primary", fig_dir)


def mmse_scatter(df: pd.DataFrame, t4: pd.DataFrame, feats: list[str], fig_dir: Path) -> None:
    n = len(feats)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    pa = t4[t4["analysis"].str.startswith("patients")].set_index("feature")
    for ax, f in zip(axes, feats):
        for g in GROUP_ORDER:
            d = df[df["group"] == g]
            ax.scatter(d["mmse"], d[f], s=16, color=GROUP_COLORS[g], alpha=0.85, label=g, edgecolor="none")
        r = pa.loc[f]
        ax.set_title(f"{LABELS.get(f, f)}\npatients: partial ρ = {r['r']:+.2f}, p = {r['p']:.3f}, "
                     f"p_FDR = {r['p_fdr']:.3f} (n={int(r['n'])})", fontsize=9)
        ax.set_xlabel("MMSE score")
        ax.set_ylabel(LABELS.get(f, f))
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=8)
    fig.suptitle("F14. Primary features vs MMSE (CN shown for reference; correlations in AD+FTD, "
                 "controlling for group and age)")
    fig.tight_layout()
    save_fig(fig, "F14_mmse_scatter", fig_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["deriv", "own"], default="deriv")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging(f"07_stats_{args.source}", cfg)
    set_style()
    tab_dir, fig_dir = get_path(cfg, "tables"), get_path(cfg, "figures")
    suffix = "" if args.source == cfg["default_source"] else f"_{args.source}"

    df = load_features(cfg, suffix, log)
    df.to_csv(tab_dir / f"features_all{suffix}.csv", index=False)
    log.info("Participants: %d; groups %s", len(df), df["group"].value_counts().to_dict())

    primary = [f for f in cfg["primary_features"] if f in df.columns]
    missing = [f for f in cfg["primary_features"] if f not in df.columns]
    if missing:
        log.warning("Primary features not available yet: %s", missing)
    for f in primary:
        if df[f].isna().all():
            raise ValueError(f"{f} is all NaN")

    w, lng = run_family(df, primary, cfg, "primary")
    w.to_csv(tab_dir / f"T3_primary{suffix}.csv", index=False)
    lng.to_csv(tab_dir / f"T3_primary_pairwise{suffix}.csv", index=False)
    log.info("T3 primary (omnibus):\n%s", w[["feature", "N_CN", "N_FTD", "N_AD", "median_IQR_CN", "median_IQR_FTD",
                                             "median_IQR_AD", "H", "p_kw", "p_kw_fdr", "eta2_H"]]
             .to_string(index=False))
    log.info("T3 primary (pairwise):\n%s", lng[["feature", "pair", "n_a", "n_b", "cliffs_delta", "delta_ci_lo",
                                                "delta_ci_hi", "p", "p_fdr"]].round(4).to_string(index=False))

    age_p = stats.kruskal(*[df.loc[df["group"] == g, "age"] for g in GROUP_ORDER]).pvalue
    log.info("Age Kruskal-Wallis p = %.4f -> sensitivity analysis %s", age_p,
             "REQUIRED" if age_p < cfg["alpha_level"] else "reported for completeness")
    sens = age_sensitivity(df, primary, log)
    sens["age_kw_p"] = age_p
    sens.to_csv(tab_dir / f"T3_age_sensitivity{suffix}.csv", index=False)

    secondary = [f for f in SECONDARY if f in df.columns]
    w2, l2 = run_family(df, secondary, cfg, "secondary (exploratory)")
    w2.to_csv(tab_dir / f"T3_secondary{suffix}.csv", index=False)
    l2.to_csv(tab_dir / f"T3_secondary_pairwise{suffix}.csv", index=False)
    log.info("T3 secondary (omnibus, exploratory):\n%s",
             w2[["feature", "N_CN", "N_FTD", "N_AD", "p_kw", "p_kw_fdr", "eta2_H"]].round(4).to_string(index=False))

    t4 = mmse_correlations(df, primary)
    t4.to_csv(tab_dir / f"T4_mmse_correlations{suffix}.csv", index=False)
    log.info("T4 MMSE (partial Spearman):\n%s", t4.round(4).to_string(index=False))
    log.info("MMSE in CN: %s", df.loc[df["group"] == "CN", "mmse"].describe().round(2).to_dict())

    ch_tabs = []
    for name in ("features_spectral_channels", "features_specparam_channels"):
        p = tab_dir / f"{name}{suffix}.csv"
        if p.exists():
            ch_tabs.append(pd.read_csv(p).drop(columns=["source"], errors="ignore"))
    if ch_tabs:
        ch = ch_tabs[0]
        for t in ch_tabs[1:]:
            ch = ch.merge(t.drop(columns=[c for c in META_COLS[1:] if c in t.columns]), on="participant_id")
        topo_feats = [f for f in ("rel_theta", "rel_alpha", "theta_alpha", "exponent")
                      if f"{f}__{cfg['channels'][0]}" in ch.columns]
        topo = topography(ch, cfg["channels"], topo_feats, cfg["robustness"]["pairs"])
        topo.to_csv(tab_dir / f"topography_channel_tests{suffix}.csv", index=False)
        s = topo.groupby(["feature", "pair"]).apply(
            lambda d: pd.Series({"n_sig_fdr": int((d["p_fdr"] < cfg["alpha_level"]).sum()),
                                 "channels": ",".join(d.loc[d["p_fdr"] < cfg["alpha_level"], "channel"]),
                                 "delta_range": f"{d['cliffs_delta'].min():+.2f}..{d['cliffs_delta'].max():+.2f}"}),
            include_groups=False)
        log.info("Channel-wise tests (FDR over 19 channels):\n%s", s.to_string())

    if args.source == cfg["default_source"]:
        forest_plot(lng, primary, fig_dir, cfg["alpha_level"])
        mmse_scatter(df, t4, primary, fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
