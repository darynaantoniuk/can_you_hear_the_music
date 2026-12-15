from __future__ import annotations

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: P(X > Y) - P(X < Y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size == 0 or y.size == 0:
        return np.nan
    return float(np.sign(x[:, None] - y[None, :]).mean())


def cliffs_delta_ci(x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator,
                    level: float = 0.95) -> tuple[float, float]:
    """Bootstrap CI of Cliff's delta."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2 or y.size < 2:
        return np.nan, np.nan
    out = np.empty(n_boot)
    chunk = 500
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        xb = x[rng.integers(0, x.size, (m, x.size))]
        yb = y[rng.integers(0, y.size, (m, y.size))]
        out[s:s + m] = np.sign(xb[:, :, None] - yb[:, None, :]).mean(axis=(1, 2))
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(out, [a, 100 - a])
    return float(lo), float(hi)


def kruskal_eta2(samples: list[np.ndarray]) -> tuple[float, float, float]:
    """Kruskal-Wallis test and eta squared."""
    samples = [np.asarray(s, float) for s in samples if len(s) > 0]
    k = len(samples)
    n = sum(s.size for s in samples)
    if k < 2:
        return np.nan, np.nan, np.nan
    allv = np.concatenate(samples)
    if np.ptp(allv) == 0:
        return np.nan, np.nan, np.nan
    h, p = stats.kruskal(*samples)
    return float(h), float(p), float((h - k + 1) / (n - k))


def mwu(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(u), float(p)


def fdr(p: np.ndarray | list) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def med_iqr_str(v: np.ndarray, fmt: str = "{:.3g}") -> str:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "NA"
    q1, m, q3 = np.percentile(v, [25, 50, 75])
    return f"{fmt.format(m)} [{fmt.format(q1)}, {fmt.format(q3)}]"


def group_comparison(df: pd.DataFrame, features: list[str], groups: list[str], pairs: list[list[str]],
                     n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kruskal-Wallis and pairwise Mann-Whitney tests for each feature."""
    rng = np.random.default_rng(seed)
    wide, long = [], []
    for f in features:
        vals = {g: df.loc[df["group"] == g, f].dropna().to_numpy(float) for g in groups}
        h, p, eta2 = kruskal_eta2([vals[g] for g in groups])
        row = {"feature": f}
        for g in groups:
            row[f"N_{g}"] = vals[g].size
            row[f"median_IQR_{g}"] = med_iqr_str(vals[g])
        row.update({"H": h, "p_kw": p, "eta2_H": eta2})
        for a, b in pairs:
            u, pp = mwu(vals[a], vals[b])
            d = cliffs_delta(vals[a], vals[b])
            lo, hi = cliffs_delta_ci(vals[a], vals[b], n_boot, rng)
            long.append({"feature": f, "pair": f"{a} vs {b}", "group_a": a, "group_b": b,
                         "n_a": vals[a].size, "n_b": vals[b].size, "U": u, "p": pp,
                         "cliffs_delta": d, "delta_ci_lo": lo, "delta_ci_hi": hi})
        wide.append(row)
    return pd.DataFrame(wide), pd.DataFrame(long)


def fisher_presence(df: pd.DataFrame, col: str, pairs: list[list[str]]) -> pd.DataFrame:
    """Fisher exact test for the presence of a feature between groups."""
    rows = []
    for a, b in pairs:
        da = df.loc[df["group"] == a, col].dropna().astype(bool)
        db = df.loc[df["group"] == b, col].dropna().astype(bool)
        table = [[da.sum(), (~da).sum()], [db.sum(), (~db).sum()]]
        odds, p = stats.fisher_exact(table)
        rows.append({"feature": col, "pair": f"{a} vs {b}", "present_a": int(da.sum()), "n_a": len(da),
                     "present_b": int(db.sum()), "n_b": len(db), "odds_ratio": odds, "p_fisher": p})
    return pd.DataFrame(rows)


def partial_spearman(df: pd.DataFrame, x: str, y: str, covar: list[str]) -> dict:
    """Partial Spearman correlation."""
    d = df[[x, y] + covar].dropna()
    if len(d) < len(covar) + 4:
        return {"n": len(d), "r": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan}
    if covar:
        res = pg.partial_corr(data=d, x=x, y=y, covar=covar, method="spearman")
    else:
        res = pg.corr(d[x], d[y], method="spearman")
    ci = res["CI95"].iloc[0] if "CI95" in res.columns else res.filter(like="CI").iloc[0, 0]
    return {"n": int(res["n"].iloc[0]), "r": float(res["r"].iloc[0]), "ci_lo": float(ci[0]),
            "ci_hi": float(ci[1]), "p": float(res["p_val"].iloc[0] if "p_val" in res.columns else
                                              res["p-val"].iloc[0])}


def ols_standardized(df: pd.DataFrame, y: str, xs: list[str]) -> tuple[pd.DataFrame, dict]:
    """OLS on z-scored variables with partial R^2."""
    d = df[[y] + xs].dropna()
    z = (d - d.mean()) / d.std(ddof=1)
    X = sm.add_constant(z[xs])
    full = sm.OLS(z[y], X).fit()
    rows = []
    for x in xs:
        red = sm.OLS(z[y], sm.add_constant(z[[c for c in xs if c != x]])).fit()
        rows.append({"predictor": x, "beta_std": full.params[x], "ci_lo": full.conf_int().loc[x, 0],
                     "ci_hi": full.conf_int().loc[x, 1], "p": full.pvalues[x],
                     "partial_r2": (red.ssr - full.ssr) / red.ssr})
    info = {"n": int(full.nobs), "r2": full.rsquared, "r2_adj": full.rsquared_adj, "f_p": full.f_pvalue,
            "resid_shapiro_p": stats.shapiro(full.resid).pvalue}
    return pd.DataFrame(rows), info


def tost_correlation(r: float, n: int, n_covar: int, margin: float, alpha: float = 0.05) -> dict:
    """Equivalence test (TOST) for a correlation."""
    if not np.isfinite(r) or n - 3 - n_covar <= 0:
        return {"p_tost": np.nan, "ci90_lo": np.nan, "ci90_hi": np.nan, "equivalent": False}
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = np.sqrt(1.06 / (n - 3 - n_covar))
    p_lower = 1 - stats.norm.cdf((z - np.arctanh(-margin)) / se)
    p_upper = stats.norm.cdf((z - np.arctanh(margin)) / se)
    q = stats.norm.ppf(1 - alpha)
    p = max(p_lower, p_upper)
    return {"p_tost": float(p), "ci90_lo": float(np.tanh(z - q * se)), "ci90_hi": float(np.tanh(z + q * se)),
            "equivalent": bool(p < alpha)}
