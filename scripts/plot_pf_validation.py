"""Generate rank-correlation scatter figure for PCRB vs PF validation.

Reads:  data/analysis/pf_validation/pf_experiment_results.csv
Writes: paper/figures/fig_pf_rank_validation.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
from scipy import stats


SIGMA_MEAS_COLORS = {0.01: "#1f77b4", 0.1: "#ff7f0e", 0.5: "#d62728"}
SIGMA_INIT_MARKERS = {50: "o", 250: "s", 1000: "^"}


def main(csv_path: str, out_path: str) -> None:
    df = pd.read_csv(csv_path)
    df = df[df["status"] == "ok"].copy()

    log_pcrb = np.log10(df["pcrb_cep_improvement_ratio"])
    log_pf   = np.log10(df["pf_cep_improvement_ratio"])
    rho_all, _ = stats.spearmanr(log_pcrb, log_pf)

    fig, ax = plt.subplots(figsize=(4.5, 4.0))

    # scatter: color = sigma_meas, marker = sigma_init
    for sm, color in SIGMA_MEAS_COLORS.items():
        for s0, marker in SIGMA_INIT_MARKERS.items():
            sub = df[(df["sigma_meas"] == sm) & (df["sigma_init_m"] == s0)]
            if sub.empty:
                continue
            ax.scatter(
                np.log10(sub["pcrb_cep_improvement_ratio"]),
                np.log10(sub["pf_cep_improvement_ratio"]),
                c=color, marker=marker,
                s=22, alpha=0.75, linewidths=0.3, edgecolors="k",
            )

    # y = x line (perfect agreement)
    lims = [
        min(log_pcrb.min(), log_pf.min()) - 0.2,
        max(log_pcrb.max(), log_pf.max()) + 0.2,
    ]
    ax.plot(lims, lims, "k--", lw=0.8, label="$y = x$", zorder=0)
    ax.set_xlim(lims); ax.set_ylim(lims)

    # overall rho annotation
    ax.text(0.04, 0.96, f"Overall $\\rho = {rho_all:.3f}$  ($N={len(df)}$)",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))

    # per-sigma_meas rho text block
    lines = []
    for sm in sorted(SIGMA_MEAS_COLORS):
        sub = df[df["sigma_meas"] == sm]
        r, _ = stats.spearmanr(
            np.log10(sub["pcrb_cep_improvement_ratio"]),
            np.log10(sub["pf_cep_improvement_ratio"]),
        )
        lines.append(f"$\\sigma_{{\\rm meas}}={sm}$: $\\rho={r:.2f}$")
    ax.text(0.96, 0.04, "\n".join(lines),
            transform=ax.transAxes, va="bottom", ha="right",
            fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))

    # legend: sigma_meas colors
    sm_handles = [
        mlines.Line2D([], [], color=c, marker="o", linestyle="None",
                      markersize=5, label=f"$\\sigma_{{\\rm meas}}={sm}$")
        for sm, c in SIGMA_MEAS_COLORS.items()
    ]
    # legend: sigma_init markers
    s0_handles = [
        mlines.Line2D([], [], color="gray", marker=m, linestyle="None",
                      markersize=5, label=f"$\\sigma_0={s0}\\,\\mathrm{{m}}$")
        for s0, m in SIGMA_INIT_MARKERS.items()
    ]
    ax.legend(handles=sm_handles + s0_handles,
              loc="upper left", fontsize=7, ncol=2,
              framealpha=0.85, bbox_to_anchor=(0.0, 0.88))

    ax.set_xlabel("PCRB improvement ratio $\\varrho_\\mathrm{PCRB}$ [$\\log_{10}$]",
                  fontsize=9)
    ax.set_ylabel("PF improvement ratio $\\varrho_\\mathrm{PF}$ [$\\log_{10}$]",
                  fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal")
    ax.grid(True, lw=0.4, alpha=0.5)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",
                        default="data/analysis/pf_validation/pf_experiment_results.csv")
    parser.add_argument("--out",
                        default="paper/figures/fig_pf_rank_validation.png")
    args = parser.parse_args()
    main(args.csv, args.out)
