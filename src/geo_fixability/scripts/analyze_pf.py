"""
PCRB vs. particle-filter analysis for the PF ground-truth campaign (#27).

Usage::

    uv run analyze-pf --csv runs/<pf-run-id>/merged.csv.gz --outdir data/analysis_pf

Writes, to ``--outdir``:

``qa.json``                     Campaign QA: failures, consistency (NEES), convergence, weight collapses.
``ratio_by_regime.csv``         PF / PCRB CEP ratio by operating regime.
``rank_agreement.csv``          Spearman / Kendall of each predictor against PF error, with
                                cluster-bootstrap intervals, overall and by regime.
``noise_ceiling.json``          Split-half reliability of the PF error itself (the best any
                                predictor can score given the number of Monte Carlo trials).
``convergence_by_regime.csv``   Convergence probability by regime.
``convergence_model.json``      Held-out-map skill of a model for convergence probability.
``calibration_models.csv``      Held-out-map skill of models for PF CEP: the bound alone, the bound
                                recalibrated, and learned corrections.
``calibration_regimes.csv``     Error of the best calibration model by regime.
``baselines_pf.csv``            Classic suitability metrics, the closed form, the PCRB and the
                                held-out-map calibration model as rank predictors of PF CEP, for
                                all scenarios and for fully converged ones (#19).
``coverage.csv``                Coverage of the [5 %, 95 %] interval for PF CEP, overall, by
                                predicted-CEP bin and by regime, with reliability flags.

PF accuracy is the Monte Carlo error against truth. ``pf_final_cep_m`` is the
CEP implied by the mean-squared error (same definition as the PCRB CEP, and
bounded below by it); ``pf_cep_empirical_final_m`` is the median radial error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LinearRegression

from geo_fixability.baselines import CEP_FACTOR, closed_form_cep
from geo_fixability.evaluation import bootstrap_ci, cross_validate, grouped_kfold, regime_table, summarize
from geo_fixability.ml import build_xgb_pipeline, build_xgb_quantile_pipeline
from geo_fixability.scripts.analyze_results import TARGET, _load_data, _select_features

GROUP = "map_seed"
PF_MSE = "pf_final_cep_m"
PF_MED = "pf_cep_empirical_final_m"


def _regimes(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, list[float]]]:
    fam = df["trajectory_type"].astype("category")
    return {
        "sigma_meas": (df["sigma_meas"].to_numpy(), [0.02, 0.1, 0.3]),
        "sigma0_over_corr_len": ((df["sigma_init_m"] / df["correlation_length_m"]).to_numpy(), [0.03, 0.1, 0.3, 1.0]),
        "sigma0_m": (df["sigma_init_m"].to_numpy(), [50.0, 250.0, 1000.0]),
        "speed_m_s": (df["speed_m_s"].to_numpy(), [3.0, 10.0]),
        "duration_s": (df["duration_s"].to_numpy(), [600.0, 1800.0]),
        "ins_drift_m_per_hr": ((df["ins_drift_rate"] * 3600).to_numpy(), [150.0, 600.0]),
        "dx_m": (df["dx_m"].to_numpy(), [17.0, 75.0]),
        "beta": (df["beta"].to_numpy(), [1.65, 3.1]),
        "path_len_over_corr_len": (df["effective_dof"].to_numpy(), [0.5, 2.0, 10.0]),
        f"trajectory ({', '.join(f'{i}={c}' for i, c in enumerate(fam.cat.categories))})":
            (fam.cat.codes.to_numpy().astype(float), list(np.arange(0.5, len(fam.cat.categories) - 1))),
    }


def _bins(values: np.ndarray, edges: list[float]) -> list[tuple[str, np.ndarray]]:
    b = np.digitize(values, edges)
    bounds = [-np.inf, *edges, np.inf]
    return [(f"[{bounds[i]:.3g}, {bounds[i + 1]:.3g})", b == i) for i in range(len(edges) + 1)]


def _trial_matrix(df: pd.DataFrame) -> np.ndarray:
    """Per-trial final radial errors [m], shape (n_scenarios, n_trials)."""
    return np.array([[float(x) for x in s.split(";")] for s in df["pf_radial_error_final_m"]])


def _save(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"  -> {path}")


def rebase_bound(pf: pd.DataFrame, sweep: pd.DataFrame) -> pd.DataFrame:
    """
    Replace a PF campaign's bound columns with those of a matched PCRB sweep.

    The campaign is a subset of the sweep design (joined on ``noise_seed``) and
    its PF trials do not depend on the bound, so when only the bound changes
    the trials need not be rerun. Every non-``pf_`` column is taken from the
    sweep; ``pf_convergence_radius_m`` (3 sigma of the bound, or one pixel) and
    ``pf_convergence_rate`` are recomputed from the stored per-trial errors.

    Parameters
    ----------
    pf : DataFrame
        Merged PF campaign rows (with ``pf_radial_error_final_m``).
    sweep : DataFrame
        Merged PCRB sweep rows from the same design.

    Returns
    -------
    DataFrame
        One row per campaign scenario, in campaign order.
    """
    pf_cols = [c for c in pf.columns if c.startswith("pf_")]
    out = pf[["noise_seed", *pf_cols]].merge(sweep.drop(columns=pf_cols, errors="ignore"), on="noise_seed",
                                             how="left", validate="one_to_one")
    if out["final_cep_m"].isna().any():
        raise ValueError("Some campaign scenarios are missing from the sweep; are the designs matched?")
    for c in ("sigma_init", "sigma_meas", "map_seed", "trajectory_type"):
        if not (out[c].to_numpy() == pf[c].to_numpy()).all():
            raise ValueError(f"Campaign and sweep disagree on {c!r}; are the designs matched?")
    # final_cep = CEP_FACTOR * sqrt(trace(P)/2)  ->  sqrt(trace(P)) = sqrt(2) * final_cep / CEP_FACTOR
    radius = np.maximum(3.0 * np.sqrt(2.0) * out["final_cep_m"].to_numpy() / CEP_FACTOR, out["dx"].to_numpy())
    out["pf_convergence_radius_m"] = radius
    out["pf_convergence_rate"] = (_trial_matrix(out) < radius[:, None]).mean(axis=1)
    order = [c for c in pf.columns if c in out.columns]
    return out[order + [c for c in out.columns if c not in order]]


# ---------------------------------------------------------------------------


def qa(raw: pd.DataFrame, df: pd.DataFrame, outdir: Path) -> None:
    ratio = df[PF_MSE] / df[TARGET]
    res = {
        "n_rows": int(len(raw)),
        "status_counts": {str(k): int(v) for k, v in raw["status"].value_counts().items()},
        "n_analysed": int(len(df)),
        "n_maps": int(df[GROUP].nunique()),
        "n_trials": sorted(int(x) for x in df["pf_n_mc"].unique()),
        "n_particles": sorted(int(x) for x in df["pf_n_particles"].unique()),
        "roughening": sorted(float(x) for x in df["pf_roughening"].unique()),
        "git_sha": sorted(str(x) for x in df["git_sha"].unique()) if "git_sha" in df else [],
        "pf_over_pcrb_quantiles": {q: float(ratio.quantile(float(q))) for q in ("0.05", "0.25", "0.5", "0.75", "0.95")},
        "frac_pf_below_pcrb": float((ratio < 1).mean()),
        "frac_pf_below_0.8_pcrb": float((ratio < 0.8).mean()),
        "frac_within_1.5x": float((ratio < 1.5).mean()),
        "frac_within_3x": float((ratio < 3).mean()),
        "median_nees": float(df["pf_nees_final"].median()),
        "frac_nees_below_3": float((df["pf_nees_final"] < 3).mean()),
        "mean_convergence_rate": float(df["pf_convergence_rate"].mean()),
        "frac_scenarios_fully_converged": float((df["pf_convergence_rate"] >= 1.0).mean()),
        "frac_scenarios_conv_below_0.5": float((df["pf_convergence_rate"] < 0.5).mean()),
    }
    if "pf_weight_reset_fraction" in df:
        res["frac_scenarios_with_weight_collapse"] = float((df["pf_weight_reset_fraction"] > 0).mean())
    if "runtime_s" in df:
        res["cpu_hours"] = float(df["runtime_s"].sum() / 3600)
    (outdir / "qa.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def ratio_by_regime(df: pd.DataFrame, outdir: Path) -> None:
    ratio = (df[PF_MSE] / df[TARGET]).to_numpy()
    ratio_med = (df[PF_MED] / df[TARGET]).to_numpy()
    conv = df["pf_convergence_rate"].to_numpy()
    nees = df["pf_nees_final"].to_numpy()
    rows = []
    for name, (v, edges) in _regimes(df).items():
        for label, m in _bins(v, edges):
            if m.sum() < 20:
                continue
            rows.append({
                "regime": name, "bin": label, "n": int(m.sum()),
                "median_pf_over_pcrb": float(np.median(ratio[m])),
                "p90_pf_over_pcrb": float(np.quantile(ratio[m], 0.9)),
                "median_pf_median_error_over_pcrb": float(np.median(ratio_med[m])),
                "frac_within_1.5x": float(np.mean(ratio[m] < 1.5)),
                "mean_convergence": float(conv[m].mean()),
                "median_nees": float(np.median(nees[m])),
            })
    _save(pd.DataFrame(rows), outdir / "ratio_by_regime.csv")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    sc = ax.scatter(df[TARGET], df[PF_MSE], c=conv, s=4, alpha=0.5, cmap="viridis", rasterized=True)
    lim = [df[TARGET].min() * 0.7, max(df[TARGET].max(), df[PF_MSE].max()) * 1.4]
    ax.plot(lim, lim, "r--", lw=1, label="PF = PCRB")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("PCRB CEP_final [m]")
    ax.set_ylabel("PF CEP_final from Monte Carlo error [m]")
    fig.colorbar(sc, ax=ax, label="Convergence rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "pf_vs_pcrb.png", dpi=150)
    plt.close(fig)


def rank_agreement(df: pd.DataFrame, outdir: Path, n_boot: int) -> None:
    groups = df[GROUP].to_numpy()
    cf = closed_form_cep(df["sigma_init_m"], df["localization_bound_m"], df["duration_s"], df["sigma_a"], df["dt"])["cep"]
    predictors = {
        "PCRB CEP_final": np.log10(df[TARGET].to_numpy()),
        "closed form": np.log10(np.asarray(cf)),
        "single-measurement bound b_m": np.log10(df["localization_bound_m"].to_numpy()),
        "1 / gradient RMS": -np.log10(df["gradient_rms"].to_numpy()),
        "sigma0": np.log10(df["sigma_init_m"].to_numpy()),
    }
    targets = {"PF CEP (MSE)": np.log10(df[PF_MSE].to_numpy()), "PF median radial error": np.log10(df[PF_MED].to_numpy())}
    regimes = {"all": (np.zeros(len(df)), [])} | _regimes(df)
    # Rank agreement where the filter converged, and where it did not.
    regimes["convergence_rate"] = (df["pf_convergence_rate"].to_numpy(), [0.5, 0.9, 0.999])
    rows = []
    for tname, y in targets.items():
        for pname, x in predictors.items():
            for rname, (v, edges) in regimes.items():
                if rname != "all" and pname not in ("PCRB CEP_final", "closed form"):
                    continue
                for label, m in _bins(v, edges):
                    if m.sum() < 30:
                        continue
                    ym, xm, gm = y[m], x[m], groups[m]
                    boot = n_boot if (rname == "all" or pname == "PCRB CEP_final") else 0
                    row = {"target": tname, "predictor": pname, "regime": rname, "bin": label if rname != "all" else "all",
                           "n": int(m.sum()), "spearman": float(spearmanr(ym, xm).statistic),
                           "kendall": float(kendalltau(ym, xm).statistic)}
                    if boot:
                        row["spearman_lo"], row["spearman_hi"] = bootstrap_ci(
                            lambda ix: spearmanr(ym[ix], xm[ix]).statistic, len(ym), groups=gm, n_boot=boot)
                        row["kendall_lo"], row["kendall_hi"] = bootstrap_ci(
                            lambda ix: kendalltau(ym[ix], xm[ix]).statistic, len(ym), groups=gm, n_boot=boot)
                    rows.append(row)
    res = pd.DataFrame(rows)
    _save(res, outdir / "rank_agreement.csv")
    print(res[(res.regime == "all")].round(3).to_string(index=False))

    # Noise ceiling: how well does one half of the trials rank the other half?
    trials = _trial_matrix(df)
    rng = np.random.default_rng(0)
    half, rho_mse, rho_med = trials.shape[1] // 2, [], []
    for _ in range(20):
        perm = rng.permutation(trials.shape[1])
        a, b = trials[:, perm[:half]], trials[:, perm[half:2 * half]]
        rho_mse.append(spearmanr(np.mean(a**2, 1), np.mean(b**2, 1)).statistic)
        rho_med.append(spearmanr(np.median(a, 1), np.median(b, 1)).statistic)

    def full_length(r: float) -> float:      # Spearman-Brown: reliability of the full-length estimate
        return 2 * r / (1 + r)

    ceil = {
        "n_trials": int(trials.shape[1]),
        "split_half_spearman_mse": float(np.mean(rho_mse)), "split_half_spearman_median": float(np.mean(rho_med)),
        "reliability_full_mse": full_length(float(np.mean(rho_mse))),
        "reliability_full_median": full_length(float(np.mean(rho_med))),
    }
    # Best Spearman an exact predictor of the true value could reach against the noisy estimate.
    ceil["max_attainable_spearman_mse"] = float(np.sqrt(ceil["reliability_full_mse"]))
    ceil["max_attainable_spearman_median"] = float(np.sqrt(ceil["reliability_full_median"]))
    (outdir / "noise_ceiling.json").write_text(json.dumps(ceil, indent=2))
    print("  noise ceiling:", json.dumps(ceil))


def convergence(df: pd.DataFrame, features: list[str], outdir: Path, k: int) -> None:
    conv = df["pf_convergence_rate"].to_numpy()
    rows = []
    for name, (v, edges) in _regimes(df).items():
        for label, m in _bins(v, edges):
            if m.sum() >= 20:
                rows.append({"regime": name, "bin": label, "n": int(m.sum()), "mean_convergence": float(conv[m].mean()),
                             "frac_fully_converged": float(np.mean(conv[m] >= 1.0)),
                             "frac_below_0.5": float(np.mean(conv[m] < 0.5))})
    _save(pd.DataFrame(rows), outdir / "convergence_by_regime.csv")

    from sklearn.metrics import brier_score_loss, roc_auc_score

    groups = df[GROUP].to_numpy()
    splits = list(grouped_kfold(groups, k, 0, strategy="grouped_map_seed"))
    res = {"mean_convergence": float(conv.mean()), "frac_reliable(>=0.9)": float(np.mean(conv >= 0.9))}
    label = (conv >= 0.9).astype(int)
    sets = {
        "features + PCRB": features + ["log_pcrb"],
        "features only": features,
        "sigma0/lambda and b_m only": ["log_s0_over_lambda", "log_b_m"],
    }
    for name, cols in sets.items():
        X = df[cols].to_numpy()
        oof = np.full(len(df), np.nan)
        for sp in splits:
            oof[sp.test] = np.clip(build_xgb_pipeline(n_estimators=300, max_depth=4).fit(X[sp.train], conv[sp.train]).predict(X[sp.test]), 0, 1)
        res[name] = {
            "r2_convergence_rate": float(1 - np.sum((conv - oof) ** 2) / np.sum((conv - conv.mean()) ** 2)),
            "mae_convergence_rate": float(np.mean(np.abs(conv - oof))),
            "auc_reliable": float(roc_auc_score(label, oof)) if 0 < label.mean() < 1 else float("nan"),
            "brier_reliable": float(brier_score_loss(label, oof)),
        }
    res["brier_reliable_baseline(base rate)"] = float(brier_score_loss(label, np.full(len(label), label.mean())))
    (outdir / "convergence_model.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def calibration(df: pd.DataFrame, features: list[str], outdir: Path, k: int, n_boot: int) -> np.ndarray:
    groups = df[GROUP].to_numpy()
    y = np.log10(df[PF_MSE].to_numpy())
    splits = list(grouped_kfold(groups, k, 0, strategy="grouped_map_seed"))

    class _Identity:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return X[:, 0]

    models = {
        "PCRB as is (no fit)": (["log_pcrb"], _Identity),
        "closed form as is (no fit)": (["log_closed_form"], _Identity),
        "PCRB, linear recalibration": (["log_pcrb"], LinearRegression),
        "PCRB + sigma0/lambda, b_m (XGBoost)": (["log_pcrb", "log_s0_over_lambda", "log_b_m"], build_xgb_pipeline),
        "features only, no PCRB (XGBoost)": (features, build_xgb_pipeline),
        "PCRB + closed form + features (XGBoost)": (features + ["log_pcrb", "log_closed_form"], build_xgb_pipeline),
    }
    rows, best_oof = [], None
    for name, (cols, make) in models.items():
        scores, oof = cross_validate(make, df[cols].to_numpy(), y, splits)
        pooled = summarize(y, oof, groups=groups, n_boot=n_boot)
        rows.append({"model": name, "n_inputs": len(cols), **pooled})
        print(f"  {name:42s} R2={pooled['r2']:.3f}  x{pooled['factor_error']:.2f}  bias={pooled['bias_log10']:+.3f}"
              f"  rho={pooled['spearman']:.3f}  top10={pooled['top_k_overlap']:.2f}")
        if name.startswith("PCRB + closed form"):
            best_oof = oof
    _save(pd.DataFrame(rows), outdir / "calibration_models.csv")
    _save(regime_table(df, y, best_oof, _regimes(df)), outdir / "calibration_regimes.csv")
    return best_oof


def baselines(df: pd.DataFrame, outdir: Path, n_boot: int, oof_cal: np.ndarray | None,
              suitability_cache: Path, n_jobs: int) -> None:
    """Classic suitability metrics as rank predictors of PF CEP (#19, the M1 table with the PF target)."""
    from geo_fixability.scripts.evaluate_m1 import _conditional_spearman, _suitability_table, suitability_candidates

    suit = _suitability_table(df, suitability_cache, n_jobs)
    d = df.merge(suit, on=GROUP, how="left", validate="many_to_one")
    assert len(d) == len(df) and d["roughness"].notna().all()
    d["closed_form_cep_m"] = 10 ** d["log_closed_form"]
    cands = suitability_candidates(d)
    cands["PCRB CEP_final"] = d["log_pcrb"].to_numpy()
    if oof_cal is not None:
        cands["calibration model (held-out maps)"] = oof_cal

    def tercile(c: str) -> np.ndarray:
        return np.digitize(d[c], np.quantile(d[c], [1 / 3, 2 / 3]))

    strata = sum(tercile(c) * 3 ** i for i, c in enumerate(["sigma_init_m", "speed_m_s", "duration_s", "ins_drift_rate"]))
    y_all, g_all = np.log10(d[PF_MSE].to_numpy()), d[GROUP].to_numpy()
    subsets = {"all": np.ones(len(d), bool), "fully converged": d["pf_convergence_rate"].to_numpy() >= 1.0}
    rows = []
    for sname, m in subsets.items():
        y, g = y_all[m], g_all[m]
        for name, score in cands.items():
            s = score[m]
            lo, hi = bootstrap_ci(lambda ix, s=s: spearmanr(y[ix], s[ix]).statistic, len(y), groups=g,
                                  n_boot=n_boot) if n_boot else (np.nan, np.nan)
            rows.append({"subset": sname, "n": int(m.sum()), "predictor": name,
                         "spearman": float(spearmanr(y, s).statistic), "spearman_lo": lo, "spearman_hi": hi,
                         "spearman_within_mission": _conditional_spearman(y, s, strata[m])})
    res = pd.DataFrame(rows).sort_values(["subset", "spearman"], ascending=[True, False])
    _save(res, outdir / "baselines_pf.csv")
    print(res.round(3).to_string(index=False))


def coverage(df: pd.DataFrame, features: list[str], outdir: Path, k: int) -> None:
    groups = df[GROUP].to_numpy()
    y = np.log10(df[PF_MSE].to_numpy())
    X = df[features + ["log_pcrb", "log_closed_form"]].to_numpy()
    q = {a: np.full(len(df), np.nan) for a in (0.05, 0.5, 0.95)}
    for sp in grouped_kfold(groups, k, 0):
        for a in q:
            q[a][sp.test] = build_xgb_quantile_pipeline(quantile=a).fit(X[sp.train], y[sp.train]).predict(X[sp.test])
    lo, hi = np.minimum(q[0.05], q[0.95]), np.maximum(q[0.05], q[0.95])
    inside = (y >= lo) & (y <= hi)
    width = hi - lo

    rows = [{"regime": "all", "bin": "all", "n": len(y), "coverage": float(inside.mean()),
             "below": float((y < lo).mean()), "above": float((y > hi).mean()), "median_width_factor": float(10 ** np.median(width))}]
    regimes = {"predicted_median_cep_m": (10 ** q[0.5], [1.0, 3.0, 10.0, 30.0, 100.0])} | _regimes(df)
    regimes["convergence_rate"] = (df["pf_convergence_rate"].to_numpy(), [0.5, 0.9, 0.999])
    for name, (v, edges) in regimes.items():
        for label, m in _bins(np.asarray(v, dtype=float), edges):
            if m.sum() >= 30:
                rows.append({"regime": name, "bin": label, "n": int(m.sum()), "coverage": float(inside[m].mean()),
                             "below": float((y[m] < lo[m]).mean()), "above": float((y[m] > hi[m]).mean()),
                             "median_width_factor": float(10 ** np.median(width[m]))})
    res = pd.DataFrame(rows)
    # Flag a bin when its coverage is more than 5 points under nominal (binomial noise is ~1-2 points at these n).
    res["flag_under_coverage"] = res["coverage"] < 0.85
    _save(res, outdir / "coverage.csv")
    print(res[res.regime.isin(["all", "predicted_median_cep_m", "sigma_meas", "convergence_rate"])].round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="Merged PF campaign output (csv or csv.gz).")
    ap.add_argument("--outdir", default="data/analysis_pf")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--bound-from", default=None,
                    help="Merged PCRB sweep of the same design: take the bound (and every other non-PF column) "
                         "from it instead of the campaign file. Use after the bound changes without rerunning the PF.")
    ap.add_argument("--suitability-cache", default="data/analysis_m1/suitability_per_map.csv",
                    help="Per-map classic suitability metrics (written by evaluate-m1; computed if missing).")
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv = args.csv
    if args.bound_from:
        rebased = rebase_bound(pd.read_csv(args.csv, low_memory=False), pd.read_csv(args.bound_from, low_memory=False))
        csv = str(outdir / "campaign_rebased.csv.gz")
        rebased.to_csv(csv, index=False)
        print(f"Bound columns taken from {args.bound_from} -> {csv}")
    raw = pd.read_csv(csv, low_memory=False)
    df = _load_data(csv)
    df = df[df[PF_MSE].notna() & (df[PF_MSE] > 0)].reset_index(drop=True)
    if df.empty:
        raise SystemExit("No rows with PF results; was the campaign run with --run-pf?")
    features = _select_features(df, "final")
    df["log_pcrb"] = np.log10(df[TARGET])
    df["log_closed_form"] = np.log10(closed_form_cep(
        df["sigma_init_m"], df["localization_bound_m"], df["duration_s"], df["sigma_a"], df["dt"])["cep"])
    df["log_s0_over_lambda"] = np.log10(df["sigma_init_m"] / df["correlation_length_m"])
    df["log_b_m"] = np.log10(df["localization_bound_m"])
    assert CEP_FACTOR > 1

    print("\n[qa]")
    qa(raw, df, outdir)
    print("\n[ratio by regime]")
    ratio_by_regime(df, outdir)
    print("\n[rank agreement]")
    rank_agreement(df, outdir, args.n_boot)
    print("\n[convergence]")
    convergence(df, features, outdir, args.folds)
    print("\n[calibration models, pooled out-of-fold on held-out maps]")
    oof_cal = calibration(df, features, outdir, args.folds, args.n_boot)
    print("\n[suitability baselines against PF CEP]")
    baselines(df, outdir, args.n_boot, oof_cal, Path(args.suitability_cache), args.n_jobs)
    print("\n[interval coverage]")
    coverage(df, features, outdir, args.folds)
    print(f"\nDone. Outputs in {outdir}")


if __name__ == "__main__":
    main()
