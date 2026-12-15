"""Exploratory: sex as a covariate and equivalence tests."""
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

from src.plotting import GROUP_COLORS, save_fig, set_style  # noqa: E402
from src.stats import cliffs_delta, cliffs_delta_ci, tost_correlation  # noqa: E402
from src.utils import get_path, load_config, setup_logging  # noqa: E402

LABELS = {"theta_alpha_posterior": "θ/α", "iaf_posterior": "IAF", "exponent_mean": "Exponent",
          "alpha_pw_posterior": "α PW", "spectral_entropy_mean": "Spectral entropy",
          "sample_entropy_mean": "Sample entropy"}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = load_config()
    log = setup_logging("11_sex_equivalence", cfg)
    set_style()
    tab, fig_dir = get_path(cfg, "tables"), get_path(cfg, "figures")
    eq = cfg["exploratory"]["equivalence"]
    df = pd.read_csv(tab / "features_all.csv")
    feats = cfg["primary_features"]
    log.info("EXPLORATORY (post hoc). Sex x group:\n%s", pd.crosstab(df["group"], df["sex"]).to_string())

    rows = []
    for f in feats:
        d = df[["group", "age", "sex", f]].dropna().rename(columns={f: "y"})
        for kind in ("OLS", "rank ANCOVA"):
            dd = d.copy()
            if kind == "rank ANCOVA":
                dd["y"] = stats.rankdata(dd["y"])
                dd["age"] = stats.rankdata(dd["age"])
            full = smf.ols("y ~ C(group, Treatment('CN')) + age + C(sex)", data=dd).fit()
            nogroup = smf.ols("y ~ age + C(sex)", data=dd).fit()
            F, p, _ = full.compare_f_test(nogroup)
            r = {"feature": f, "model": kind, "n": int(full.nobs), "group_F": F, "group_p": p,
                 "sex_M_beta": full.params["C(sex)[T.M]"], "sex_p": full.pvalues["C(sex)[T.M]"],
                 "age_p": full.pvalues["age"], "resid_shapiro_p": stats.shapiro(full.resid).pvalue}
            for g in ("AD", "FTD"):
                k = f"C(group, Treatment('CN'))[T.{g}]"
                r[f"{g}_vs_CN_beta"], r[f"{g}_vs_CN_p"] = full.params[k], full.pvalues[k]
            rows.append(r)
    sexcov = pd.DataFrame(rows)
    sexcov.to_csv(tab / "E1_sex_covariate.csv", index=False)
    log.info("Group effects with age + sex as covariates:\n%s", sexcov.round(4).to_string(index=False))

    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for f in feats:
        for sex in ("F", "M"):
            ds = df[df["sex"] == sex]
            for a, b in (("AD", "CN"), ("FTD", "CN")):
                x = ds.loc[ds["group"] == a, f].dropna().to_numpy(float)
                y = ds.loc[ds["group"] == b, f].dropna().to_numpy(float)
                lo, hi = cliffs_delta_ci(x, y, cfg["bootstrap_n"], rng)
                rows.append({"feature": f, "sex": sex, "pair": f"{a} vs {b}", "n_a": x.size, "n_b": y.size,
                             "cliffs_delta": cliffs_delta(x, y), "ci_lo": lo, "ci_hi": hi,
                             "p": stats.mannwhitneyu(x, y).pvalue})
    strat = pd.DataFrame(rows)
    strat.to_csv(tab / "E1_sex_stratified.csv", index=False)
    log.info("Cliff's delta within sex:\n%s", strat.round(3).to_string(index=False))

    lvl = 1 - 2 * eq["alpha"]
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for f in feats:
        for a, b in cfg["pairs"]:
            x = df.loc[df["group"] == a, f].dropna().to_numpy(float)
            y = df.loc[df["group"] == b, f].dropna().to_numpy(float)
            lo, hi = cliffs_delta_ci(x, y, cfg["bootstrap_n"], rng, level=lvl)
            r = {"feature": f, "pair": f"{a} vs {b}", "n_a": x.size, "n_b": y.size,
                 "cliffs_delta": cliffs_delta(x, y), "ci90_lo": lo, "ci90_hi": hi}
            for m in eq["delta_margins"]:
                r[f"equivalent_within_{m}"] = bool(-m < lo and hi < m)
            rows.append(r)
    eqg = pd.DataFrame(rows)
    pw = pd.read_csv(tab / "T3_primary_pairwise.csv")[["feature", "pair", "p_fdr"]]
    eqg = eqg.merge(pw, on=["feature", "pair"])
    eqg.to_csv(tab / "E2_equivalence_groups.csv", index=False)
    log.info("Equivalence of group effects (90%% bootstrap CI vs bounds %s):\n%s", eq["delta_margins"],
             eqg.round(3).to_string(index=False))

    t4 = pd.read_csv(tab / "T4_mmse_correlations.csv")
    rows = []
    for _, r in t4.iterrows():
        k = 2 if r["analysis"].startswith("patients") else 1
        rows.append({**r.to_dict(), "n_covariates": k, "r_margin": eq["r_margin"],
                     **tost_correlation(r["r"], int(r["n"]), k, eq["r_margin"], eq["alpha"])})
    eqm = pd.DataFrame(rows)
    eqm.to_csv(tab / "E2_equivalence_mmse.csv", index=False)
    log.info("Equivalence of MMSE correlations (bound |rho| < %.2f):\n%s", eq["r_margin"],
             eqm[["analysis", "feature", "n", "r", "ci90_lo", "ci90_hi", "p_tost", "equivalent"]]
             .round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    cols = {"AD vs CN": GROUP_COLORS["AD"], "FTD vs CN": GROUP_COLORS["FTD"], "AD vs FTD": "#555555"}
    yt, yl = [], []
    for i, (_, r) in enumerate(eqg.iterrows()):
        y = -i
        ax.plot([r["ci90_lo"], r["ci90_hi"]], [y, y], color=cols[r["pair"]], lw=2)
        ax.plot(r["cliffs_delta"], y, "o", color=cols[r["pair"]], mfc="white" if r["p_fdr"] >= 0.05 else
                cols[r["pair"]])
        yt.append(y)
        yl.append(f"{LABELS[r['feature']]} — {r['pair']}")
    for m, ls in zip(eq["delta_margins"], ("--", ":")):
        for s in (-1, 1):
            ax.axvline(s * m, color="grey", ls=ls, lw=1)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Cliff's δ with 90% bootstrap CI (filled: p_FDR < 0.05)")
    ax.set_title(f"Group effects vs equivalence bounds (dashed ±{eq['delta_margins'][0]}, "
                 f"dotted ±{eq['delta_margins'][1]})", fontsize=10)
    ax = axes[1]
    for i, (_, r) in enumerate(eqm.iterrows()):
        y = -i
        c = GROUP_COLORS["AD"] if r["analysis"].startswith("AD") else "#555555"
        ax.plot([r["ci90_lo"], r["ci90_hi"]], [y, y], color=c, lw=2)
        ax.plot(r["r"], y, "o", color=c, mfc=c if r["equivalent"] else "white")
    ax.axvline(-eq["r_margin"], color="grey", ls="--")
    ax.axvline(eq["r_margin"], color="grey", ls="--")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks([-i for i in range(len(eqm))])
    ax.set_yticklabels([f"{LABELS[r['feature']]} — {'patients' if r['analysis'].startswith('patients') else 'AD only'}"
                        for _, r in eqm.iterrows()], fontsize=8)
    ax.set_xlim(-0.8, 0.8)
    ax.set_xlabel("Partial Spearman ρ with MMSE, 90% CI (filled: equivalent within ±0.3)")
    ax.set_title("MMSE correlations vs equivalence bounds", fontsize=10)
    fig.suptitle("FE1 (exploratory). Equivalence tests: which null results exclude medium / large effects?")
    fig.tight_layout()
    save_fig(fig, "FE1_equivalence", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
