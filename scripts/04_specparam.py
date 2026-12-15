"""Spectral parameterization (periodic vs aperiodic)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.io import META_COLS, read_participants  # noqa: E402
from src.plotting import GROUP_COLORS, GROUP_ORDER, group_strip, mean_ci_line, save_fig, set_style  # noqa: E402
from src.specparam_feats import (fit_one, fit_participant, flat_band_features,  # noqa: E402
                                 validate_synthetic)
from src.spectral import pick_representatives  # noqa: E402
from src.stats import fdr, fisher_presence, group_comparison, ols_standardized  # noqa: E402
from src.utils import get_path, load_config, region_indices, setup_logging  # noqa: E402

MODES = ["fixed", "knee"]
PEAK_COLS = ["alpha_cf", "alpha_pw", "alpha_bw", "alpha_peak_present", "theta_cf", "theta_pw", "theta_bw",
             "theta_peak_present", "n_peaks"]


def synthetic_check(cfg: dict, tab_dir: Path, force: bool, log) -> None:
    out = tab_dir / "specparam_synthetic_validation.csv"
    if out.exists() and not force:
        df = pd.read_csv(out)
    else:
        df = pd.DataFrame(validate_synthetic(cfg))
        df.to_csv(out, index=False)
    pk = df[df["true_alpha_pw"] > 0]
    rows = []
    for (pw, noise), d in pk.groupby(["true_alpha_pw", "noise_sd"]):
        r = {"true_alpha_pw": pw, "noise_sd": noise, "n": len(d), "frac_fit_ok": d["fit_ok"].mean(),
             "frac_alpha_found": d["alpha_found"].mean()}
        for k in ("exponent", "offset", "alpha_cf", "alpha_pw", "alpha_bw"):
            e = d[f"est_{k}"] - d[f"true_{k}"]
            r[f"{k}_bias"] = e.mean()
            r[f"{k}_mae"] = e.abs().mean()
        rows.append(r)
    nop = df[df["true_alpha_pw"] == 0]
    rows.append({"true_alpha_pw": 0.0, "noise_sd": nop["noise_sd"].iloc[0], "n": len(nop),
                 "frac_fit_ok": nop["fit_ok"].mean(), "frac_alpha_found": nop["alpha_found"].mean(),
                 "exponent_bias": (nop["est_exponent"] - nop["true_exponent"]).mean(),
                 "exponent_mae": (nop["est_exponent"] - nop["true_exponent"]).abs().mean()})
    summ = pd.DataFrame(rows)
    summ.to_csv(tab_dir / "specparam_synthetic_validation_summary.csv", index=False)
    log.info("Synthetic validation (%d spectra):\n%s", len(df), summ.round(4).to_string(index=False))
    r = np.corrcoef(pk["true_exponent"], pk["est_exponent"])[0, 1]
    log.info("Synthetic: r(true, est exponent) = %.4f; r(true, est alpha CF) = %.4f", r,
             np.corrcoef(pk["true_alpha_cf"], pk["est_alpha_cf"].fillna(0))[0, 1])


def run_fits(cfg: dict, parts: pd.DataFrame, source: str, force: bool, log) -> tuple[pd.DataFrame, dict]:
    interim = get_path(cfg, "interim")
    cache = interim / f"specparam_{source}.parquet"
    flat_cache = interim / f"flat_{source}.npz"
    if cache.exists() and flat_cache.exists() and not force:
        log.info("Loaded fit cache %s", cache.name)
        z = np.load(flat_cache)
        return pd.read_parquet(cache), dict(z)
    zp = np.load(interim / f"psd_{source}.npz")
    freqs, psd, ids = zp["freqs"], zp["psd"], list(zp["ids"])
    assert ids == list(parts["participant_id"]), "PSD cache order differs from participants.tsv"
    regions = {r: region_indices(cfg, r) for r in ("posterior", "all")}
    rows, flat_post = [], None
    for i, pid in enumerate(ids):
        for mode in MODES:
            res, flats = fit_participant(freqs, psd[i], cfg, cfg["channels"], regions, aperiodic_mode=mode)
            for r in res:
                rows.append({"participant_id": pid, "mode": mode, **r})
            if mode == "fixed":
                if "posterior" in flats:
                    f_fit, fl = flats["posterior"]
                    if flat_post is None:
                        flat_post = np.full((len(ids), f_fit.size), np.nan)
                    flat_post[i] = fl
        if (i + 1) % 10 == 0:
            log.info("fitted %d/%d", i + 1, len(ids))
    fits = pd.DataFrame(rows)
    fits.to_parquet(cache)
    out = {"freqs": f_fit, "flat_posterior": flat_post, "ids": np.array(ids, dtype=str)}
    np.savez(flat_cache, **out)
    return fits, out


def wide_features(cfg: dict, fits: pd.DataFrame, flat: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, ch_rows = [], []
    chans = cfg["channels"]
    for pid, d in fits.groupby("participant_id", sort=False):
        row = {"participant_id": pid}
        for mode in MODES:
            sfx = "" if mode == "fixed" else "_knee"
            dm = d[d["mode"] == mode].set_index("target")
            ch = dm.loc[chans]
            ok = ch["fit_ok"].astype(bool)
            row[f"exponent_mean{sfx}"] = ch.loc[ok, "exponent"].mean()
            row[f"offset_mean{sfx}"] = ch.loc[ok, "offset"].mean()
            row[f"r2_mean_channels{sfx}"] = ch["r2"].mean()
            row[f"error_mean_channels{sfx}"] = ch["error"].mean()
            row[f"n_channel_fits_ok{sfx}"] = int(ok.sum())
            if mode == "knee":
                row["knee_mean_knee"] = ch.loc[ok, "knee"].mean()
            for reg in ("frontal", "central", "temporal", "parietal", "occipital"):
                rc = [c for c in cfg["regions"][reg]]
                sel = ch.loc[rc]
                row[f"exponent_{reg}{sfx}"] = sel.loc[sel["fit_ok"].astype(bool), "exponent"].mean()
            for reg in ("posterior", "all"):
                r = dm.loc[f"region:{reg}"]
                fit_ok = bool(r["fit_ok"])
                row[f"fit_ok_{reg}{sfx}"] = fit_ok
                row[f"r2_{reg}{sfx}"] = r["r2"]
                row[f"error_{reg}{sfx}"] = r["error"]
                row[f"exponent_{reg}fit{sfx}" if reg == "all" else f"exponent_{reg}{sfx}"] = r["exponent"]
                row[f"offset_{reg}fit{sfx}" if reg == "all" else f"offset_{reg}{sfx}"] = r["offset"]
                for c in PEAK_COLS:
                    v = r[c] if fit_ok else np.nan
                    row[f"{c}_{reg}{sfx}"] = v
        dm = d[d["mode"] == "fixed"].set_index("target")
        ch_rows.append({"participant_id": pid,
                        **{f"exponent__{c}": dm.loc[c, "exponent"] for c in chans},
                        **{f"offset__{c}": dm.loc[c, "offset"] for c in chans},
                        **{f"r2__{c}": dm.loc[c, "r2"] for c in chans}})
        rows.append(row)
    feats = pd.DataFrame(rows)
    f_fit, flat_post = flat["freqs"], flat["flat_posterior"]
    fl_rows = []
    for i, pid in enumerate(flat["ids"]):
        if np.all(np.isfinite(flat_post[i])):
            fl_rows.append({"participant_id": pid,
                            **{f"{k}_posterior": v for k, v in flat_band_features(f_fit, flat_post[i], cfg).items()}})
        else:
            fl_rows.append({"participant_id": pid})
    feats = feats.merge(pd.DataFrame(fl_rows), on="participant_id", how="left")
    feats["alpha_peak_present"] = feats["alpha_peak_present_posterior"].astype(float)
    return feats, pd.DataFrame(ch_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["deriv", "own"], default="deriv")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logging(f"04_specparam_{args.source}", cfg)
    set_style()
    tab_dir, fig_dir = get_path(cfg, "tables"), get_path(cfg, "figures")
    parts = read_participants(get_path(cfg, "raw"), cfg)
    suffix = "" if args.source == cfg["default_source"] else f"_{args.source}"
    seed, n_boot = cfg["seed"], cfg["bootstrap_n"]

    if args.source == cfg["default_source"]:
        synthetic_check(cfg, tab_dir, args.force, log)

    fits, flat = run_fits(cfg, parts, args.source, args.force, log)

    fits = fits.merge(parts[["participant_id", "group"]], on="participant_id")
    fits["kind"] = np.where(fits["target"].str.startswith("region:"), fits["target"], "channel")
    q = (fits.groupby(["mode", "kind", "group"], observed=True)
         .agg(n_fits=("fit_ok", "size"), n_rejected=("fit_ok", lambda s: int((~s.astype(bool)).sum())),
              r2_median=("r2", "median"), r2_min=("r2", "min"), error_median=("error", "median"))
         .reset_index())
    q["frac_rejected"] = q["n_rejected"] / q["n_fits"]
    q.to_csv(tab_dir / f"specparam_fit_quality{suffix}.csv", index=False)
    log.info("Fit quality (R^2 < %.2f rejected):\n%s", cfg["specparam"]["min_r2"], q.round(4).to_string(index=False))
    for mode in MODES:
        fm = fits[fits["mode"] == mode]
        log.info("[%s] rejected fits overall: %d / %d (%.2f%%)", mode, int((~fm["fit_ok"].astype(bool)).sum()),
                 len(fm), 100 * (~fm["fit_ok"].astype(bool)).mean())

    feats, chan = wide_features(cfg, fits, flat)
    spec = pd.read_csv(tab_dir / f"features_spectral{suffix}.csv")
    feats = parts[META_COLS].merge(feats, on="participant_id")
    feats.insert(5, "source", args.source)
    chan = parts[META_COLS].merge(chan, on="participant_id")
    chan.insert(5, "source", args.source)
    feats.to_csv(tab_dir / f"features_specparam{suffix}.csv", index=False)
    chan.to_csv(tab_dir / f"features_specparam_channels{suffix}.csv", index=False)

    neg = (feats["exponent_mean"] < 0).sum()
    log.info("Exponent (mean over channels): median %.3f, range %.3f-%.3f; negative: %d",
             feats["exponent_mean"].median(), feats["exponent_mean"].min(), feats["exponent_mean"].max(), neg)
    log.info("Alpha peak present (posterior fit): %s",
             feats.groupby("group", observed=True)["alpha_peak_present"].agg(["sum", "count"]).to_dict("index"))
    show = ["exponent_mean", "offset_mean", "exponent_posterior", "alpha_cf_posterior", "alpha_pw_posterior",
            "alpha_bw_posterior", "flat_theta_alpha_posterior", "r2_posterior", "exponent_mean_knee",
            "r2_mean_channels", "r2_mean_channels_knee"]
    log.info("Group medians:\n%s", feats.groupby("group", observed=True)[show].median().T.round(4).to_string())

    rows = []
    for metric in ("r2_mean_channels", "error_mean_channels", "r2_posterior", "error_posterior"):
        a, b = feats[metric], feats[f"{metric}_knee"]
        rows.append({"metric": metric, "fixed_median": a.median(), "knee_median": b.median(),
                     "frac_participants_knee_better": float(((b > a) if "r2" in metric else (b < a)).mean())})
    kc = pd.DataFrame(rows)
    pairs = cfg["pairs"]
    knee_feats = ["exponent_mean", "exponent_mean_knee", "alpha_cf_posterior", "alpha_cf_posterior_knee",
                  "alpha_pw_posterior", "alpha_pw_posterior_knee"]
    kw_w, kw_l = group_comparison(feats, knee_feats, GROUP_ORDER, pairs, n_boot, seed)
    kc.to_csv(tab_dir / f"specparam_knee_comparison{suffix}.csv", index=False)
    kw_l.to_csv(tab_dir / f"specparam_knee_effects{suffix}.csv", index=False)
    log.info("fixed vs knee fit quality:\n%s", kc.round(4).to_string(index=False))
    log.info("fixed vs knee group effects:\n%s", kw_l[["feature", "pair", "n_a", "n_b", "cliffs_delta", "p"]]
             .round(4).to_string(index=False))
    log.info("knee frequency (Hz) = knee^(1/exponent) is not computed; knee param median %.3g",
             feats["knee_mean_knee"].median())

    allf = spec.merge(feats.drop(columns=["group", "age", "sex", "mmse", "source"]), on="participant_id")
    rq2_feats = ["exponent_mean", "offset_mean", "exponent_posterior", "alpha_cf_posterior", "alpha_pw_posterior",
                 "alpha_bw_posterior", "theta_alpha_posterior", "rel_theta_posterior", "rel_alpha_posterior",
                 "iaf_posterior", "flat_theta_alpha_posterior", "flat_delta_posterior", "flat_theta_posterior",
                 "flat_alpha_posterior", "flat_beta_posterior"]
    w, lng = group_comparison(allf, rq2_feats, GROUP_ORDER, pairs, n_boot, seed)
    w["p_kw_fdr"] = fdr(w["p_kw"])
    lng["p_fdr"] = fdr(lng["p"])
    w["family"] = "RQ2 (secondary; FDR within this table)"
    w.to_csv(tab_dir / f"rq2_group_differences{suffix}.csv", index=False)
    lng.to_csv(tab_dir / f"rq2_pairwise{suffix}.csv", index=False)
    log.info("RQ2 omnibus:\n%s", w[["feature", "N_CN", "N_FTD", "N_AD", "H", "p_kw", "p_kw_fdr", "eta2_H"]]
             .round(4).to_string(index=False))
    log.info("RQ2 pairwise:\n%s", lng[["feature", "pair", "cliffs_delta", "delta_ci_lo", "delta_ci_hi", "p",
                                       "p_fdr"]].round(3).to_string(index=False))
    fp = fisher_presence(feats, "alpha_peak_present", pairs)
    fp.to_csv(tab_dir / f"rq2_alpha_peak_presence{suffix}.csv", index=False)
    log.info("Alpha peak presence (Fisher):\n%s", fp.round(4).to_string(index=False))

    allf["log_theta_alpha_posterior"] = np.log10(allf["theta_alpha_posterior"])
    preds = ["alpha_cf_posterior", "alpha_pw_posterior", "exponent_posterior", "age"]
    coefs, info = ols_standardized(allf, "log_theta_alpha_posterior", preds)
    coefs["n"], coefs["r2_model"], coefs["r2_adj"] = info["n"], info["r2"], info["r2_adj"]
    coefs["resid_shapiro_p"] = info["resid_shapiro_p"]
    coefs.to_csv(tab_dir / f"rq2_regression{suffix}.csv", index=False)
    log.info("Regression log10(theta/alpha) ~ %s (z-scored): n=%d, R2=%.3f, adj R2=%.3f, Shapiro p=%.3g\n%s",
             " + ".join(preds), info["n"], info["r2"], info["r2_adj"], info["resid_shapiro_p"],
             coefs[["predictor", "beta_std", "ci_lo", "ci_hi", "p", "partial_r2"]].round(4).to_string(index=False))

    if args.source != cfg["default_source"]:
        log.info("Done (no figures for non-default source).")
        return

    reps = pick_representatives(spec, "iaf_posterior", GROUP_ORDER)
    rep_df = pd.DataFrame([{"group": g, "participant_id": p,
                            "iaf_posterior": spec.set_index("participant_id").loc[p, "iaf_posterior"],
                            "group_median_iaf": spec.loc[spec["group"] == g, "iaf_posterior"].median()}
                           for g, p in reps.items()])
    rep_df.to_csv(tab_dir / "representatives.csv", index=False)
    log.info("Representatives (IAF closest to group median):\n%s", rep_df.to_string(index=False))

    zp = np.load(get_path(cfg, "interim") / f"psd_{args.source}.npz")
    freqs, psd, ids = zp["freqs"], zp["psd"], list(zp["ids"])
    post_idx = region_indices(cfg, "posterior")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, g in zip(axes, GROUP_ORDER):
        pid = reps[g]
        p = psd[ids.index(pid)][post_idx].mean(axis=0)
        res, fm = fit_one(freqs, p, cfg, return_model=True)
        f = fm.data.freqs
        ap_fit = fm.results.model.get_component("aperiodic", space="log")
        full = fm.results.model.get_component("full", space="log")
        ax.plot(f, fm.data.power_spectrum, color="k", lw=1.4, label="Data (log10 PSD)")
        ax.plot(f, full, color=GROUP_COLORS[g], lw=2, alpha=0.9, label="Full model")
        ax.plot(f, ap_fit, color="grey", ls="--", lw=1.5, label="Aperiodic fit (1/f)")
        ax.fill_between(f, ap_fit, full, color=GROUP_COLORS[g], alpha=0.2, label="Periodic peaks")
        txt = f"exponent = {res['exponent']:.2f}\noffset = {res['offset']:.2f}\nR² = {res['r2']:.3f}"
        if res["alpha_peak_present"]:
            txt += f"\nα CF = {res['alpha_cf']:.2f} Hz\nα PW = {res['alpha_pw']:.2f}\nα BW = {res['alpha_bw']:.2f} Hz"
        else:
            txt += "\nno α peak (6-14 Hz)"
        ax.text(0.97, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        ax.set_title(f"{g}: {pid} (IAF closest to group median)")
        ax.set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("log10 PSD (µV²/Hz)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("F8. Spectral parameterization of the posterior spectrum: aperiodic background + periodic peaks")
    fig.tight_layout()
    save_fig(fig, "F8_specparam_examples", fig_dir)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    group_strip(axes[0], feats, "exponent_mean", "Aperiodic exponent (mean of 19 channels)", seed=seed)
    group_strip(axes[1], feats, "offset_mean", "Aperiodic offset (log10 µV²/Hz)", seed=seed)
    group_strip(axes[2], feats, "alpha_cf_posterior", "α peak centre frequency (Hz)", seed=seed)
    group_strip(axes[3], feats, "alpha_pw_posterior", "α peak power above 1/f (log10)", seed=seed)
    for ax, t in zip(axes, ["Exponent", "Offset", "Alpha CF (posterior)", "Alpha PW (posterior)"]):
        ax.set_title(t)
    pres = feats.groupby("group", observed=True)["alpha_peak_present"].agg(["sum", "count"])
    note = "α peak present: " + ", ".join(f"{g} {int(pres.loc[g, 'sum'])}/{int(pres.loc[g, 'count'])}"
                                          for g in GROUP_ORDER)
    fig.suptitle(f"F9. Aperiodic and periodic parameters by group (bar = median). {note}")
    fig.tight_layout()
    save_fig(fig, "F9_specparam_features", fig_dir)

    f_fit, flat_post = flat["freqs"], flat["flat_posterior"]
    fl_ids = list(flat["ids"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for g in GROUP_ORDER:
        gi = [fl_ids.index(p) for p in parts.loc[parts["group"] == g, "participant_id"]]
        Y = flat_post[gi]
        Y = Y[np.all(np.isfinite(Y), axis=1)]
        mean_ci_line(ax, f_fit, Y, GROUP_COLORS[g], g, cfg["bootstrap_ci_n"], seed)
    ax.axhline(0, color="grey", lw=0.8)
    for b in ("theta", "alpha"):
        lo, hi = cfg["bands"][b]
        ax.axvspan(lo, hi, color="grey", alpha=0.07 if b == "theta" else 0.14, lw=0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Flattened PSD (log10 power above 1/f fit)")
    ax.set_xlim(f_fit[0], f_fit[-1])
    ax.legend(title="Group (mean, 95% bootstrap CI)")
    ax.set_title("F10. Posterior spectra with the aperiodic component removed")
    save_fig(fig, "F10_flattened_spectra", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
