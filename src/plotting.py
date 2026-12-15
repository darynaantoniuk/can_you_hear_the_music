from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GROUP_ORDER = ["CN", "FTD", "AD"]
GROUP_COLORS = {"CN": "#0072B2", "FTD": "#E69F00", "AD": "#D55E00"}
DPI = 300


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def save_fig(fig: plt.Figure, name: str, fig_dir: Path) -> list[Path]:
    """Save a figure as PNG and PDF and close it."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("png", "pdf"):
        p = fig_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=DPI)
        out.append(p)
    plt.close(fig)
    return out


def group_strip(ax: plt.Axes, df: pd.DataFrame, col: str, ylabel: str,
                violin: bool = True, seed: int = 42) -> None:
    """Violin, points and median bar for each group."""
    rng = np.random.default_rng(seed)
    for i, g in enumerate(GROUP_ORDER):
        v = df.loc[df["group"] == g, col].dropna().to_numpy(dtype=float)
        if v.size == 0:
            continue
        if violin and v.size > 2 and np.ptp(v) > 0:
            parts = ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
            for b in parts["bodies"]:
                b.set_facecolor(GROUP_COLORS[g])
                b.set_alpha(0.25)
                b.set_edgecolor("none")
        x = i + rng.uniform(-0.15, 0.15, v.size)
        ax.scatter(x, v, s=12, color=GROUP_COLORS[g], alpha=0.85, edgecolor="none", zorder=3)
        med = np.median(v)
        ax.plot([i - 0.28, i + 0.28], [med, med], color="black", lw=2, zorder=4)
    ax.set_xticks(range(len(GROUP_ORDER)))
    labels = [f"{g}\n(n={df.loc[df['group'] == g, col].notna().sum()})" for g in GROUP_ORDER]
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.6, len(GROUP_ORDER) - 0.4)


def mean_ci_line(ax: plt.Axes, x: np.ndarray, Y: np.ndarray, color: str, label: str,
                 n_boot: int, seed: int = 42) -> None:
    """Mean curve with a bootstrap 95% CI band."""
    Y = Y[~np.all(np.isnan(Y), axis=1)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, Y.shape[0], size=(n_boot, Y.shape[0]))
    boots = np.nanmean(Y[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.25, lw=0)
    ax.plot(x, np.nanmean(Y, axis=0), color=color, lw=1.6, label=f"{label} (n={Y.shape[0]})")
