"""Exploratory: synthetic AD-like spectra and the aperiodic exponent."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.plotting import GROUP_COLORS, save_fig, set_style  # noqa: E402
from src.specparam_feats import fit_one, synth_spectrum_ap  # noqa: E402
from src.utils import get_path, load_config, setup_logging  # noqa: E402


def scenarios(cfg: dict, med: pd.DataFrame) -> dict:
    """Peak sets for the synthetic spectra: CN-like baseline and AD-like changes."""
    beta = tuple(cfg["exploratory"]["synthetic_ad"]["beta_peak"])
    a_cn = tuple(med.loc["CN", ["alpha_cf_posterior", "alpha_pw_posterior", "alpha_bw_posterior"]])
    a_ad = tuple(med.loc["AD", ["alpha_cf_posterior", "alpha_pw_posterior", "alpha_bw_posterior"]])
    theta_ad = tuple(med.loc["AD", ["theta_cf_posterior", "theta_pw_posterior", "theta_bw_posterior"]])
    beta_low = (beta[0], beta[1] / 2, beta[2])
    return {
        "CN-like": [a_cn, beta],
        "alpha PW down": [(a_cn[0], a_ad[1], a_cn[2]), beta],
        "alpha slower+wider": [(a_ad[0], a_cn[1], a_ad[2]), beta],
        "alpha AD (all 3)": [a_ad, beta],
        "+ theta peak": [a_cn, beta, theta_ad],
        "beta PW halved": [a_cn, beta_low],
        "AD-like (all)": [a_ad, beta_low, theta_ad],
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = load_config()
    log = setup_logging("12_synthetic_exponent", cfg)
    set_style()
    tab, fig_dir = get_path(cfg, "tables"), get_path(cfg, "figures")
    sa = cfg["exploratory"]["synthetic_ad"]
    rng = np.random.default_rng(cfg["seed"])
    df = 1.0 / cfg["welch"]["window_sec"]
    freqs = np.arange(df, sa["freq_max"] + df / 2, df)
    med = pd.read_csv(tab / "features_specparam.csv").groupby("group")[
        ["alpha_cf_posterior", "alpha_pw_posterior", "alpha_bw_posterior", "theta_cf_posterior",
         "theta_pw_posterior", "theta_bw_posterior"]].median()
    scen = scenarios(cfg, med)
    log.info("EXPLORATORY (post hoc). Scenarios (CF, PW, BW):\n%s",
             "\n".join(f"  {k}: {[tuple(round(v, 2) for v in p) for p in pk]}" for k, pk in scen.items()))

    rows = []
    for truth_name, truth in sa["aperiodic_truths"].items():
        for s_name, peaks in scen.items():
            for i in range(sa["n_per_scenario"]):
                p = synth_spectrum_ap(freqs, truth, peaks, sa["noise_sd"], rng)
                for mode in ("fixed", "knee"):
                    for rngf in cfg["robustness"]["specparam_range"]:
                        r = fit_one(freqs, p, cfg, aperiodic_mode=mode, freq_range=list(rngf))
                        rows.append({"truth": truth_name, "true_exponent": truth["exponent"], "scenario": s_name,
                                     "rep": i, "fit_mode": mode, "fit_range": f"{rngf[0]}-{rngf[1]}",
                                     "exponent": r["exponent"], "offset": r["offset"], "r2": r["r2"],
                                     "fit_ok": r["fit_ok"], "alpha_pw": r["alpha_pw"]})
        log.info("truth %s done", truth_name)
    res = pd.DataFrame(rows)
    res.to_csv(tab / "E3_synthetic_exponent.csv", index=False)

    g = (res[res["fit_ok"].astype(bool)].groupby(["truth", "fit_mode", "fit_range", "scenario"], sort=False)
         .agg(n_ok=("exponent", "size"), exponent_mean=("exponent", "mean"), exponent_sd=("exponent", "std"),
              r2_mean=("r2", "mean"), true_exponent=("true_exponent", "first")).reset_index())
    base = g[g["scenario"] == "CN-like"].set_index(["truth", "fit_mode", "fit_range"])["exponent_mean"]
    g["shift_vs_CN_like"] = [r["exponent_mean"] - base.loc[(r["truth"], r["fit_mode"], r["fit_range"])]
                             for _, r in g.iterrows()]
    g["bias_vs_truth"] = g["exponent_mean"] - g["true_exponent"]
    g.to_csv(tab / "E3_synthetic_exponent_summary.csv", index=False)
    log.info("Exponent estimates (mean over %d spectra; shift = scenario - CN-like):\n%s", sa["n_per_scenario"],
             g.round(3).to_string(index=False))

    obs = pd.read_csv(tab / "features_specparam.csv").groupby("group")[
        ["exponent_posterior", "exponent_posterior_knee", "exponent_mean", "exponent_mean_knee"]].median()
    log.info("Observed group medians for comparison (real data):\n%s\nAD - CN: %s", obs.round(3).to_string(),
             (obs.loc["AD"] - obs.loc["CN"]).round(3).to_dict())

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    ax = axes[0]
    truth = sa["aperiodic_truths"]["fixed"]
    rr = np.random.default_rng(cfg["seed"])
    m = freqs <= 40
    for s_name, col in (("CN-like", GROUP_COLORS["CN"]), ("AD-like (all)", GROUP_COLORS["AD"])):
        p = synth_spectrum_ap(freqs, truth, scen[s_name], 0.0, rr)
        ax.plot(freqs[m], np.log10(p[m]), color=col, lw=2, label=s_name)
    ap = truth["offset"] - truth["exponent"] * np.log10(freqs[m])
    ax.plot(freqs[m], ap, "k--", lw=1, label=f"same true 1/f (exponent {truth['exponent']})")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("log10 power (a.u.)")
    ax.set_title("Synthetic spectra: only the peaks differ")
    ax.legend(fontsize=8)
    order = list(scen)
    for ax, tname in zip(axes[1:], ("fixed", "knee")):
        sub = g[(g["truth"] == tname) & (g["fit_range"] == "1-40")]
        for k, (mode, mk, col) in enumerate((("fixed", "o", "#333333"), ("knee", "s", "#999999"))):
            s = sub[sub["fit_mode"] == mode].set_index("scenario").loc[order]
            x = np.arange(len(order)) + (k - 0.5) * 0.25
            ax.errorbar(x, s["exponent_mean"], yerr=s["exponent_sd"], fmt=mk, color=col, capsize=3,
                        label=f"fitted in {mode} mode")
        ax.axhline(sa["aperiodic_truths"][tname]["exponent"], color="green", ls="--", lw=1, label="true exponent")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Estimated aperiodic exponent (mean ± SD)")
        ax.set_title(f"True aperiodic = {tname} (1-40 Hz fit)")
        ax.legend(fontsize=8)
    fig.suptitle("FE2 (exploratory). Do AD-like peak changes alone shift the estimated exponent? "
                 f"({sa['n_per_scenario']} noisy spectra per scenario)")
    fig.tight_layout()
    save_fig(fig, "FE2_synthetic_exponent", fig_dir)
    log.info("Done.")


if __name__ == "__main__":
    main()
