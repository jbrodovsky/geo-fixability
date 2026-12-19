"""
Where the PCRB's absolute numbers hold, and why they fail elsewhere (#28).

Three outputs, all from existing runs:

1. **Operating envelope.** For every particle-filter campaign scenario the
   bound "holds" when at least 90 % of trials converge and the empirical CEP is
   below 1.5x the PCRB CEP. The script tabulates that against the ratio of
   path length to initial uncertainty, picks the smallest threshold that gives
   a target hold rate on half of the maps and reports the rate on the other
   half.
2. **Failure classes.** Each scenario of the particle-count study
   (``pf-scaling``) is labelled from its behaviour at the largest count:
   ``converged`` (the failure was a shortage of particles), ``broad`` (the
   filter is consistent, its own uncertainty matches its error and both sit
   far above the PCRB: the posterior really is wide), or ``overconfident``
   (error far above the reported uncertainty: collapsed onto a wrong mode).
3. **Posterior pictures.** Exact posteriors of the static offset problem for
   growing initial uncertainty, showing the look-alike modes.
4. **Ziv-Zakai screen** (``--zzb``, output of ``zzb-campaign``). Static
   ZZB / BCRB as a flag for scenarios where the PCRB fails, against and
   together with the path length / sigma0 envelope (#29).

Usage::

    uv run analyze-ambiguity --campaign data/analysis_pf/campaign_rebased.csv.gz \\
        --scaling data/analysis_m3/pf_scaling/pf_scaling_runs.csv.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geo_fixability.baselines import CEP_FACTOR
from geo_fixability.bounds import static_bcrb, static_grid_posterior
from geo_fixability.scripts.zzb_prototype import DX, LAMBDA_M, _field, path

EDGES = [0, 1, 3, 10, 30, 100, 300, 1000, np.inf]
THRESHOLDS = [3, 5, 10, 20, 30, 50, 100, 200, 300]


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add the dimensionless ratios used by the envelope, and the ``holds`` flag."""
    d = df[df["status"] == "ok"].copy()
    d["s0_over_lambda"] = d["sigma_init"] / d["correlation_length_m"]
    d["path_over_s0"] = d["total_distance"] / d["sigma_init"]
    d["improvement"] = d["initial_cep_m"] / d["final_cep_m"]
    d["pf_over_pcrb"] = d["pf_cep_empirical_final_m"] / d["final_cep_m"]
    d["holds"] = (d["pf_convergence_rate"] >= 0.9) & (d["pf_over_pcrb"] < 1.5)
    return d


def envelope_table(d: pd.DataFrame) -> pd.DataFrame:
    """Hold rate, convergence and PF/PCRB ratio by path length over initial uncertainty."""
    g = d.groupby(pd.cut(d["path_over_s0"], EDGES), observed=True)
    return pd.DataFrame({
        "n": g.size(), "holds": g["holds"].mean(), "mean_convergence": g["pf_convergence_rate"].mean(),
        "median_pf_over_pcrb": g["pf_over_pcrb"].median(), "p90_pf_over_pcrb": g["pf_over_pcrb"].quantile(0.9),
    }).reset_index()


def fit_threshold(d: pd.DataFrame, target: float, seed: int = 0) -> dict[str, float]:
    """
    Smallest path/sigma0 threshold whose hold rate reaches ``target`` on half
    of the maps, scored on the other half (maps split at random by ``map_seed``).
    """
    maps = d["map_seed"].unique()
    rng = np.random.default_rng(seed)
    fit_maps = set(rng.permutation(maps)[: len(maps) // 2])
    is_fit = d["map_seed"].isin(fit_maps).to_numpy()
    fit, test = d[is_fit], d[~is_fit]
    chosen = np.nan
    for thr in THRESHOLDS:
        if fit.loc[fit["path_over_s0"] >= thr, "holds"].mean() >= target:
            chosen = thr
            break
    inside = test[test["path_over_s0"] >= chosen]
    outside = test[test["path_over_s0"] < chosen]
    return {
        "target": target, "threshold": chosen, "n_test": len(test),
        "coverage": len(inside) / len(test), "holds_inside": inside["holds"].mean(),
        "holds_outside": outside["holds"].mean(),
        "mean_convergence_inside": inside["pf_convergence_rate"].mean(),
        "median_pf_over_pcrb_inside": inside["pf_over_pcrb"].median(),
        "p95_pf_over_pcrb_inside": inside["pf_over_pcrb"].quantile(0.95),
    }


def plot_envelope(d: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    sc = ax[0].scatter(d["path_over_s0"], d["s0_over_lambda"], c=d["pf_convergence_rate"], s=6, cmap="viridis",
                       vmin=0, vmax=1)
    ax[0].set(xscale="log", yscale="log", xlabel="path length / initial sigma", ylabel="initial sigma / correlation length")
    fig.colorbar(sc, ax=ax[0], label="PF convergence rate")
    t = envelope_table(d)
    ax[1].plot(range(len(t)), t["holds"], "o-", label="bound holds")
    ax[1].plot(range(len(t)), t["mean_convergence"], "s--", label="mean convergence")
    ax[1].set_xticks(range(len(t)), [str(i) for i in t["path_over_s0"]], rotation=30, ha="right")
    ax[1].set(xlabel="path length / initial sigma", ylabel="fraction of scenarios", ylim=(0, 1.02))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def classify_scaling(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per scenario of the particle-count study, labelled at the largest count."""
    r = runs.copy()
    r["median_error_m"] = r["pf_radial_error_final_m"].map(lambda s: float(np.median(np.array(s.split(";"), dtype=float))))
    r["error_over_pcrb"] = r["median_error_m"] / r["final_cep_m"]
    # reported sqrt(trace P) against the PCRB's sqrt(trace P)
    r["reported_over_pcrb"] = r["pf_reported_sigma_final_m"] / (np.sqrt(2.0) * r["final_cep_m"] / CEP_FACTOR)
    n_max, n_min = r["pf_n_particles"].max(), r["pf_n_particles"].min()
    top = r[r["pf_n_particles"] == n_max].set_index("noise_seed")
    low = r[r["pf_n_particles"] == n_min].set_index("noise_seed")
    out = top[["band", "sigma_init", "sigma_meas", "beta", "dx", "final_cep_m", "trajectory_type",
               "error_over_pcrb", "reported_over_pcrb"]].copy()
    out["s0_over_lambda"] = top["sigma_init"] / top["correlation_length_m"]
    out["path_over_s0"] = top["total_distance"] / top["sigma_init"]
    out["improvement"] = top["initial_cep_m"] / top["final_cep_m"]
    out["convergence_min_n"] = low["pf_convergence_rate"]
    out["convergence_max_n"] = top["pf_convergence_rate"]
    consistency = out["reported_over_pcrb"] / out["error_over_pcrb"]
    out["klass"] = np.select(
        [out["convergence_max_n"] >= 0.9, consistency < 1.0 / 3.0],
        ["converged", "overconfident"], default="broad")
    out.loc[(out["klass"] == "broad") & (out["convergence_max_n"] >= 0.5), "klass"] = "partly_converged"
    return out.reset_index()


def plot_scaling(runs: pd.DataFrame, classes: pd.DataFrame, out: Path) -> None:
    order = ["converged", "partly_converged", "broad", "overconfident"]
    fig, ax = plt.subplots(1, len(order), figsize=(14, 3.6), sharey=True)
    for a, k in zip(ax, order):
        seeds = classes.loc[classes["klass"] == k, "noise_seed"]
        for s in seeds:
            r = runs[runs["noise_seed"] == s].sort_values("pf_n_particles")
            a.plot(r["pf_n_particles"], r["pf_convergence_rate"], "-", color="C0", alpha=0.5)
        a.set(xscale="log", title=f"{k} (n = {len(seeds)})", xlabel="particles")
    ax[0].set_ylabel("convergence rate")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_posteriors(out: Path, beta: float = 2.0, map_seed: int = 11, sigma_meas: float = 0.1) -> None:
    """Exact static posteriors: rows are path length, columns initial uncertainty."""
    field = _field(beta, map_seed)
    s0s, lengths = [0.1, 0.3, 1.0], [0.5, 2.0, 8.0]
    fig, ax = plt.subplots(len(lengths), len(s0s), figsize=(11, 10.5))
    for i, pl in enumerate(lengths):
        pos = path(pl * LAMBDA_M)
        for j, s in enumerate(s0s):
            s0 = s * LAMBDA_M
            local = static_bcrb(field, DX, pos, sigma_meas, s0, dim=2)["rms_m"] / np.sqrt(2.0)
            spacing = max(local / 2.0, 8.0 * s0 / 800)
            p = static_grid_posterior(field, DX, pos, sigma_meas, s0, spacing, seed=100 * i + j)
            ext = np.array([p["axis"][0], p["axis"][-1], p["axis"][0], p["axis"][-1]]) / LAMBDA_M
            post = p["posterior"] / p["posterior"].max()
            ax[i, j].imshow(np.log10(np.maximum(post, 1e-6)), origin="lower", extent=ext, cmap="magma", vmin=-6, vmax=0)
            ax[i, j].plot(*(p["truth"] / LAMBDA_M), "c+", ms=12, mew=2)
            ax[i, j].plot(*(p["mean"] / LAMBDA_M), "wx", ms=8)
            ax[i, j].set_title(f"path {pl:g} λ, σ0 {s:g} λ, local σ {local:.0f} m", fontsize=9)
    fig.supxlabel("east offset / λ   (+ truth, x posterior mean; colour: log10 posterior, 6 decades)")
    fig.supylabel("north offset / λ")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def zzb_screen(d: pd.DataFrame, zzb: pd.DataFrame, out: Path, flag: float = 1.5) -> dict:
    """
    Static ZZB / BCRB as a screen for PCRB failure on the PF campaign.

    Scores, as AUC for "the bound does not hold" and for "under 90 % of trials
    converge": -log(path/sigma0), log(ZZB/BCRB), and both together (logistic
    regression, out-of-fold on held-out maps). Then the flag ZZB/BCRB > ``flag``
    inside and outside the path/sigma0 >= 30 envelope.
    """
    import json

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from geo_fixability.evaluation import grouped_kfold

    m = d.merge(zzb[zzb.status == "ok"], on="noise_seed", how="inner")
    # ZZB << BCRB only where the BCRB is below the smallest test separation
    # (h_min = 1e-4 sigma0): every tested offset is perfectly resolved, i.e. no
    # ambiguity at any resolved scale. For screening that is ratio 1.
    unresolved = m["zzb_over_bcrb"] < 0.9
    m["zzb_over_bcrb"] = m["zzb_over_bcrb"].clip(lower=1.0)
    m["log_zzb_ratio"] = np.log(m["zzb_over_bcrb"])
    m["neg_log_path"] = -np.log(m["path_over_s0"])
    m["flag"] = m["zzb_over_bcrb"] > flag
    res: dict = {"n": len(m), "flag_threshold": flag, "frac_flagged": float(m["flag"].mean()),
                 "n_zzb_below_bcrb_clipped": int(unresolved.sum()),
                 "clipped_frac_nonconverged": float((m.loc[unresolved, "pf_convergence_rate"] < 0.9).mean())}
    X2 = m[["neg_log_path", "log_zzb_ratio"]].to_numpy()
    splits = list(grouped_kfold(m["map_seed"].to_numpy(), 5, 0, strategy="grouped_map_seed"))
    for target, y in {"fails": (~m["holds"]).astype(int).to_numpy(),
                      "nonconverged": (m["pf_convergence_rate"] < 0.9).astype(int).to_numpy()}.items():
        oof = np.full(len(m), np.nan)
        for sp in splits:
            oof[sp.test] = LogisticRegression().fit(X2[sp.train], y[sp.train]).predict_proba(X2[sp.test])[:, 1]
        res[f"auc_{target}"] = {
            "-log(path/sigma0)": float(roc_auc_score(y, m["neg_log_path"])),
            "log(ZZB/BCRB)": float(roc_auc_score(y, m["log_zzb_ratio"])),
            "both (logistic, held-out maps)": float(roc_auc_score(y, oof)),
        }
    for name, sel in {"inside envelope (path/sigma0 >= 30)": m["path_over_s0"] >= 30,
                      "outside envelope": m["path_over_s0"] < 30}.items():
        s_ = m[sel]
        res[name] = {
            "n": len(s_), "frac_flagged": float(s_["flag"].mean()),
            "holds_if_flagged": float(s_.loc[s_["flag"], "holds"].mean()) if s_["flag"].any() else float("nan"),
            "holds_if_not_flagged": float(s_.loc[~s_["flag"], "holds"].mean()) if (~s_["flag"]).any() else float("nan"),
            "recall_of_failures": float(s_.loc[~s_["holds"], "flag"].mean()) if (~s_["holds"]).any() else float("nan"),
            "precision": float((~s_.loc[s_["flag"], "holds"]).mean()) if s_["flag"].any() else float("nan"),
        }
    g = m.groupby(pd.cut(m["path_over_s0"], EDGES), observed=True)
    table = pd.DataFrame({"n": g.size(), "holds": g["holds"].mean(), "median_zzb_over_bcrb": g["zzb_over_bcrb"].median(),
                          "frac_flagged": g["flag"].mean(),
                          "median_zzb_cep_over_pcrb": g.apply(lambda x: (x["zzb_cep_m"] / x["final_cep_m"]).median(),
                                                              include_groups=False),
                          "median_pf_over_pcrb": g["pf_over_pcrb"].median()}).reset_index()
    table.to_csv(out / "zzb_screen_by_band.csv", index=False)
    m.to_csv(out / "zzb_screen_rows.csv.gz", index=False)
    (out / "zzb_screen.json").write_text(json.dumps(res, indent=2))
    print(table.round(3).to_string(index=False))
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="data/analysis_pf/campaign_rebased.csv.gz")
    ap.add_argument("--scaling", default="data/analysis_m3/pf_scaling/pf_scaling_runs.csv.gz")
    ap.add_argument("--outdir", default="data/analysis_m3/envelope")
    ap.add_argument("--no-posteriors", action="store_true")
    ap.add_argument("--zzb", default=None, help="zzb-campaign output (zzb_campaign.csv): run the ZZB screen only.")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    d = add_ratios(pd.read_csv(args.campaign))
    if args.zzb:
        zzb_screen(d, pd.read_csv(args.zzb), out)
        return
    table = envelope_table(d)
    table.to_csv(out / "envelope_table.csv", index=False)
    print(table.round(3).to_string(index=False))
    fits = pd.DataFrame([fit_threshold(d, t) for t in (0.9, 0.95, 0.98)])
    fits.to_csv(out / "envelope_thresholds.csv", index=False)
    print(fits.round(3).to_string(index=False))
    plot_envelope(d, out / "envelope.png")

    runs = pd.read_csv(args.scaling)
    classes = classify_scaling(runs)
    classes.to_csv(out / "scaling_classes.csv", index=False)
    print(pd.crosstab(classes["band"], classes["klass"]).to_string())
    print(classes.groupby("klass")[["path_over_s0", "sigma_meas", "improvement", "error_over_pcrb",
                                    "reported_over_pcrb"]].median().round(2).to_string())
    plot_scaling(runs, classes, out / "scaling_classes.png")
    if not args.no_posteriors:
        plot_posteriors(out / "posterior_modes.png")


if __name__ == "__main__":
    main()
