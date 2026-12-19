"""
M1 evaluation: leak-free splits, ranking metrics, baselines, regressor
comparison, feature ablation and the denominator-effect analysis.

Usage::

    uv run evaluate-m1 --csv runs/<run-id>/merged.csv.gz --outdir data/analysis_m1
    uv run evaluate-m1 --csv ... --stages splits baselines     # subset of stages
    uv run evaluate-m1 --csv ... --quick                       # smoke test on a subsample

Stages (each writes CSVs, and some a figure, to ``--outdir``):

``splits``       XGBoost under random, grouped-by-map, parameter-region and
                 trajectory-family holdouts; error by operating regime. (#16, #17)
``baselines``    Classic suitability metrics, the closed-form approximation and
                 the empirical scaling law as rank predictors. (#19, #20)
``regressors``   Ridge, kNN, random forest, gradient boosting, XGBoost, MLP and
                 GP on the same features and splits. (#21)
``ablation``     Drop-one and drop-group feature ablation with fold intervals. (#53)
``denominator``  How much of the sigma0-vs-improvement-ratio relation is arithmetic;
                 partial dependence of CEP_final. (#22)
``shap``         SHAP summary for the chosen feature set on held-out maps. (#53)

The target everywhere is log10 of the PCRB final CEP [m].
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from geo_fixability.baselines import SUITABILITY_ORIENTATION, closed_form_cep, suitability_metrics
from geo_fixability.evaluation import (
    Split, bootstrap_ci, category_holdouts, cross_validate, grouped_kfold, level_holdouts,
    random_kfold, regime_table, summarize,
)
from geo_fixability.ml import build_xgb_pipeline, compute_shap_values, plot_shap_summary
from geo_fixability.scripts.analyze_results import (
    ALL_FEATURES, INTERACTION_FEATURES, MAP_FEATURES, NAV_FEATURES, SPECTRAL_FEATURES, TARGET,
    TRAJ_FEATURES, _load_data, _select_features, _traj_shape_features,
)

GROUP = "map_seed"
SPECTRAL = SPECTRAL_FEATURES
# Features in [0, 1] or one-hot stay linear; every other input is positive and
# spans decades, so scale-sensitive models see its log10.
_LINEAR_PREFIXES = ("traj_is_",)
_LINEAR_NAMES = set(SPECTRAL) | {"revisit_fraction", "self_crossing_count", "heading_variance_rad2", "anisotropy_index"}

# Feature set recommended by the ablation (see #53): no spectral indices.
FINAL_FEATURES_DROP = SPECTRAL


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _log_transformer(features: list[str]) -> FunctionTransformer:
    cols = np.array([not (f in _LINEAR_NAMES or f.startswith(_LINEAR_PREFIXES)) for f in features])

    def fwd(X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=float, copy=True)
        X[:, cols] = np.log10(np.maximum(X[:, cols], 1e-300))
        return X

    return FunctionTransformer(fwd)


def _mean_ci(values: np.ndarray) -> tuple[float, float]:
    """Mean and half-width of the 95 % t-interval across folds."""
    from scipy.stats import t

    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def _agg(scores: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Average the per-split metrics within each strategy, with fold intervals."""
    metric_cols = [c for c in scores.columns if c not in {*by, "split", "strategy", "n", "n_train"}]
    rows = []
    for key, g in scores.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key)) | {"n_splits": len(g), "n_test": int(g["n"].sum())}
        for c in metric_cols:
            row[c] = float(g[c].mean())
        row["r2_ci"] = _mean_ci(g["r2"].to_numpy())[1]
        row["spearman_fold_ci"] = _mean_ci(g["spearman"].to_numpy())[1]
        rows.append(row)
    return pd.DataFrame(rows)


def _standard_splits(df: pd.DataFrame, k: int, seed: int = 0) -> dict[str, list[Split]]:
    groups = df[GROUP].to_numpy()
    out = {
        "random": list(random_kfold(len(df), k, seed)),
        "grouped_map_seed": list(grouped_kfold(groups, k, seed, strategy="grouped_map_seed")),
        "holdout_level": list(level_holdouts(df, ["dx_m", "beta", "correlation_length", "sigma_init_m", "sigma_meas"])),
    }
    if "trajectory_type" in df.columns and df["trajectory_type"].nunique() > 1:
        out["holdout_trajectory"] = list(category_holdouts(df, "trajectory_type"))
    return out


def _save(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# Stage: splits (#16, #17)
# ---------------------------------------------------------------------------


def stage_splits(df: pd.DataFrame, features: list[str], outdir: Path, k: int, n_boot: int) -> np.ndarray:
    print("\n[splits] XGBoost under each split strategy")
    X, y, groups = df[features].to_numpy(), np.log10(df[TARGET].to_numpy()), df[GROUP].to_numpy()
    all_scores, oof_grouped = [], None
    for strategy, splits in _standard_splits(df, k).items():
        scores, oof = cross_validate(build_xgb_pipeline, X, y, splits, groups=groups, n_boot=n_boot)
        all_scores.append(scores)
        if strategy == "grouped_map_seed":
            oof_grouped = oof
        for _, r in scores.iterrows():
            print(f"  {r.strategy:20s} {r.split:28s} n={r.n:6d}  R2={r.r2:.3f}  x{r.factor_error:.2f}"
                  f"  rho={r.spearman:.3f}  top10={r.top_k_overlap:.2f}")
    scores = pd.concat(all_scores, ignore_index=True)
    _save(scores, outdir / "splits_per_split.csv")
    _save(_agg(scores, ["strategy"]), outdir / "splits_summary.csv")

    # Pooled out-of-fold metrics on held-out maps, with a cluster bootstrap by map.
    pooled = summarize(y, oof_grouped, groups=groups, n_boot=max(n_boot, 200))
    (outdir / "splits_grouped_pooled.json").write_text(json.dumps(pooled, indent=2))
    print(f"  pooled grouped OOF: R2={pooled['r2']:.3f}  Spearman={pooled['spearman']:.3f} "
          f"[{pooled['spearman_lo']:.3f}, {pooled['spearman_hi']:.3f}]  Kendall={pooled['kendall']:.3f}")

    regimes = {
        "sigma_meas": (df["sigma_meas"], [0.02, 0.1, 0.3]),
        "sigma0_over_corr_len": (df["sigma_init_m"] / df["correlation_length_m"], [0.03, 0.1, 0.3, 1.0]),
        "speed_m_s": (df["speed_m_s"], [3.0, 10.0]),
        "dx_m": (df["dx_m"], [7.0, 17.0, 37.0, 75.0, 175.0]),
        "beta": (df["beta"], [1.0, 1.65, 2.35, 3.1]),
        "path_len_over_corr_len": (df["effective_dof"], [0.5, 2.0, 10.0]),
        "true_cep_m": (df[TARGET], [1.0, 10.0, 100.0]),
    }
    _save(regime_table(df, y, oof_grouped, regimes), outdir / "regimes_grouped.csv")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, oof_grouped, s=2, alpha=0.15, rasterized=True)
    lim = [min(y.min(), oof_grouped.min()), max(y.max(), oof_grouped.max())]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("PCRB log10 CEP_final [m]")
    ax.set_ylabel("Predicted log10 CEP_final [m], held-out maps")
    ax.set_title(f"Out-of-fold by map: R2={pooled['r2']:.3f}, Spearman={pooled['spearman']:.3f}")
    fig.tight_layout()
    fig.savefig(outdir / "grouped_oof_fit.png", dpi=150)
    plt.close(fig)
    return oof_grouped


# ---------------------------------------------------------------------------
# Stage: baselines (#19, #20)
# ---------------------------------------------------------------------------


def _one_map_metrics(args: tuple) -> dict:
    from geo_fixability.pipeline import _get_field

    map_seed, npix, beta, corr_len, dx = args
    field = _get_field(int(map_seed), int(npix), float(beta), float(corr_len) / float(dx))
    return {"map_seed": int(map_seed), **suitability_metrics(field, float(dx))}


def _suitability_table(df: pd.DataFrame, cache: Path, n_jobs: int) -> pd.DataFrame:
    """Regenerate each sweep map from its seed and compute the classic metrics once."""
    maps = df[[GROUP, "map_npix", "beta", "correlation_length", "dx_m"]].drop_duplicates(GROUP)
    if cache.exists():
        tab = pd.read_csv(cache)
        if set(maps[GROUP]) <= set(tab[GROUP]):
            return tab
    from joblib import Parallel, delayed

    print(f"  computing suitability metrics for {len(maps)} maps ...")
    rows = Parallel(n_jobs=n_jobs)(delayed(_one_map_metrics)(tuple(r)) for r in maps.itertuples(index=False))
    tab = pd.DataFrame(rows)
    tab.to_csv(cache, index=False)
    return tab


def _conditional_spearman(y: np.ndarray, score: np.ndarray, strata: np.ndarray, min_n: int = 30) -> float:
    """Median within-stratum Spearman: rank agreement with operating conditions held roughly fixed."""
    vals = []
    order = np.argsort(strata, kind="stable")
    _, starts = np.unique(strata[order], return_index=True)
    for ix in np.split(order, starts[1:]):
        if len(ix) >= min_n and np.ptp(score[ix]) > 0:
            vals.append(spearmanr(y[ix], score[ix]).statistic)
    return float(np.nanmedian(vals)) if vals else float("nan")


def suitability_candidates(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Rank-predictor scores for the classic suitability baselines (#19).

    ``d`` is a sweep frame joined to :func:`_suitability_table` with a
    ``closed_form_cep_m`` column. Every score is oriented so that larger means
    a worse fix (higher CEP); a positive Spearman against CEP means the metric
    ranks in the expected direction.
    """
    cands: dict[str, np.ndarray] = {}
    for name, sign in SUITABILITY_ORIENTATION.items():
        cands[name] = -sign * d[name].to_numpy()
    cands["std_snr (1/sigma_meas)"] = -(d["field_std"] / d["sigma_meas"]).to_numpy()
    cands["roughness_snr"] = -(d["roughness"] / d["sigma_meas"]).to_numpy()
    cands["slope_snr (1/b_m)"] = d["localization_bound_m"].to_numpy()
    cands["correlation_length_m"] = d["correlation_length_m"].to_numpy()
    cands["information_index"] = -d["information_index"].to_numpy()
    cands["cumulative_fim_trace"] = -d["cumulative_fim_trace"].to_numpy()
    cands["sigma_init_m (no map)"] = d["sigma_init_m"].to_numpy()
    cands["closed_form (zero-parameter)"] = np.log10(d["closed_form_cep_m"].to_numpy())
    return cands


def stage_baselines(df: pd.DataFrame, features: list[str], outdir: Path, k: int, n_boot: int,
                    n_jobs: int, oof_xgb: np.ndarray | None) -> None:
    print("\n[baselines] classic suitability metrics and closed-form approximation")
    y, groups = np.log10(df[TARGET].to_numpy()), df[GROUP].to_numpy()
    suit = _suitability_table(df, outdir / "suitability_per_map.csv", n_jobs)
    d = df.merge(suit, on=GROUP, how="left", validate="many_to_one")
    assert len(d) == len(df) and d["roughness"].notna().all()

    cf = closed_form_cep(d["sigma_init_m"], d["localization_bound_m"], d["duration_s"], d["sigma_a"], d["dt"])
    d["closed_form_cep_m"] = cf["cep"]

    # Operating-condition strata: terciles of the non-map inputs. Within a
    # stratum the mission is roughly fixed and only the map (and noise) vary,
    # which is the question a suitability metric is meant to answer.
    def tercile(c: str) -> np.ndarray:
        return np.digitize(d[c], np.quantile(d[c], [1 / 3, 2 / 3]))

    strata_nav = sum(tercile(c) * 3 ** i for i, c in enumerate(["sigma_init_m", "speed_m_s", "duration_s", "ins_drift_rate"]))
    strata_nav_noise = strata_nav * 3 + tercile("sigma_meas")

    cands = suitability_candidates(d)
    if oof_xgb is not None:
        cands["xgboost_full (held-out maps)"] = oof_xgb

    rows = []
    for name, score in cands.items():
        rho = float(spearmanr(y, score).statistic)
        lo, hi = bootstrap_ci(lambda ix, s=score: spearmanr(y[ix], s[ix]).statistic, len(y),
                              groups=groups, n_boot=n_boot) if n_boot else (np.nan, np.nan)
        rows.append({
            "predictor": name, "spearman": rho, "spearman_lo": lo, "spearman_hi": hi,
            "spearman_within_mission": _conditional_spearman(y, score, strata_nav),
            "spearman_within_mission_and_noise": _conditional_spearman(y, score, strata_nav_noise),
        })
        print(f"  {name:32s} rho={rho:+.3f}  within-mission={rows[-1]['spearman_within_mission']:+.3f}")
    _save(pd.DataFrame(rows).sort_values("spearman", ascending=False), outdir / "baselines_rank.csv")

    # Closed form as an absolute predictor (no fitting), by regime.
    y_cf = np.log10(d["closed_form_cep_m"].to_numpy())
    cf_abs = summarize(y, y_cf, groups=groups, n_boot=n_boot)
    (outdir / "closed_form_absolute.json").write_text(json.dumps(cf_abs, indent=2))
    print(f"  closed form, no fit: R2={cf_abs['r2']:.3f}  x{cf_abs['factor_error']:.2f}  bias={cf_abs['bias_log10']:+.3f} log10")
    _save(regime_table(d, y, y_cf, {
        "path_len_over_corr_len": (d["effective_dof"], [0.5, 2.0, 10.0]),
        "sigma_meas": (d["sigma_meas"], [0.02, 0.1, 0.3]),
        "sigma0_over_corr_len": (d["sigma_init_m"] / d["correlation_length_m"], [0.03, 0.1, 0.3, 1.0]),
        "trajectory": (d["trajectory_type"].astype("category").cat.codes, list(np.arange(0.5, d["trajectory_type"].nunique() - 1))),
    }), outdir / "closed_form_regimes.csv")

    # Fitted baselines on leak-free folds: can cheap inputs match the full model?
    mission = ["sigma_init_m", "speed_m_s", "duration_s", "ins_drift_rate", "total_distance_m"]
    classic = [*SUITABILITY_ORIENTATION, "sigma_meas", "dx_m"]
    d["log_closed_form"] = y_cf
    d["log_cf_static"], d["log_cf_steady"], d["log_cf_unaided"] = (np.log10(cf[c]) for c in ("cep_static", "cep_steady", "cep_unaided"))
    d["log_sigma0"] = np.log10(d["sigma_init_m"])
    d["log_g_d"] = np.log10(d["gradient_rms"] * d["total_distance_m"])
    fitted: dict[str, tuple[list[str], Callable[[], object]]] = {
        "scaling law: sigma0, g_rms*d (log-linear)": (["log_sigma0", "log_g_d"], LinearRegression),
        "closed form, linear recalibration": (["log_closed_form"], LinearRegression),
        "closed-form terms (log-linear)": (["log_cf_static", "log_cf_steady", "log_cf_unaided"], LinearRegression),
        "closed-form terms (XGBoost)": (["log_closed_form", "log_cf_static", "log_cf_steady", "log_cf_unaided"], build_xgb_pipeline),
        "classic metrics + mission (ridge, log)": (classic + mission, lambda: _ridge(classic + mission)),
        "classic metrics + mission (XGBoost)": (classic + mission, build_xgb_pipeline),
        "closed form + full features (XGBoost)": (features + ["log_closed_form"], build_xgb_pipeline),
        "full features (XGBoost)": (features, build_xgb_pipeline),
    }
    splits = list(grouped_kfold(groups, k, 0, strategy="grouped_map_seed"))
    out = []
    for name, (cols, make) in fitted.items():
        scores, _ = cross_validate(make, d[cols].to_numpy(), y, splits)
        a = _agg(scores, ["strategy"]).iloc[0].to_dict()
        out.append({"model": name, "n_inputs": len(cols), **a})
        print(f"  {name:44s} R2={a['r2']:.3f} +-{a['r2_ci']:.3f}  x{a['factor_error']:.2f}  rho={a['spearman']:.3f}")
    _save(pd.DataFrame(out), outdir / "baselines_fitted.csv")


# ---------------------------------------------------------------------------
# Stage: regressors (#21)
# ---------------------------------------------------------------------------


def _ridge(features: list[str]) -> Pipeline:
    return make_pipeline(_log_transformer(features), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))


class _SubsampledGP:
    """Exact GP on a random subsample of the training rows (cubic cost in rows)."""

    def __init__(self, features: list[str], n_max: int = 1500, seed: int = 0):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        self.n_max, self.seed = n_max, seed
        kernel = ConstantKernel(1.0) * RBF(np.ones(len(features)), (1e-1, 1e3)) + WhiteKernel(0.05, (1e-4, 1.0))
        self.pipe = make_pipeline(
            _log_transformer(features), StandardScaler(),
            GaussianProcessRegressor(kernel, normalize_y=True, random_state=seed),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SubsampledGP":
        import warnings

        from sklearn.exceptions import ConvergenceWarning

        ix = np.random.default_rng(self.seed).choice(len(X), min(self.n_max, len(X)), replace=False)
        with warnings.catch_warnings():
            # One-hot columns have no useful length scale and sit on the bound.
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.pipe.fit(X[ix], y[ix])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.concatenate([self.pipe.predict(c) for c in np.array_split(X, max(1, len(X) // 2000))])


def _regressors(features: list[str], with_gp: bool) -> dict[str, Callable[[], object]]:
    models: dict[str, Callable[[], object]] = {
        "ridge (log features)": lambda: _ridge(features),
        "kNN (k=10, log features)": lambda: make_pipeline(
            _log_transformer(features), StandardScaler(), KNeighborsRegressor(10, weights="distance")),
        "random forest (300 trees)": lambda: RandomForestRegressor(300, min_samples_leaf=2, n_jobs=-1, random_state=0),
        "hist gradient boosting": lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0),
        "XGBoost (500 trees)": build_xgb_pipeline,
        "MLP (2x128, log features)": lambda: make_pipeline(
            _log_transformer(features), StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128, 128), early_stopping=True, max_iter=300, random_state=0)),
    }
    if with_gp:
        models["GP, ARD RBF (1,500 training rows)"] = lambda: _SubsampledGP(features)
    return models


def stage_regressors(df: pd.DataFrame, features: list[str], outdir: Path, k: int, with_gp: bool) -> None:
    print("\n[regressors] same features, same splits")
    X, y, groups = df[features].to_numpy(), np.log10(df[TARGET].to_numpy()), df[GROUP].to_numpy()
    std = _standard_splits(df, k)
    splits = std["grouped_map_seed"] + std["holdout_level"] + std.get("holdout_trajectory", [])
    rows, timing = [], []
    for name, make in _regressors(features, with_gp).items():
        t0 = time.perf_counter()
        scores, _ = cross_validate(make, X, y, splits)
        cv_s = time.perf_counter() - t0
        # Timing on one representative fit: train on fold 0, predict 10,000 rows.
        sp = std["grouped_map_seed"][0]
        m = make()
        t0 = time.perf_counter()
        m.fit(X[sp.train], y[sp.train])
        fit_s = time.perf_counter() - t0
        Xp = X[sp.test][:10_000]
        t0 = time.perf_counter()
        m.predict(Xp)
        pred_ms_per_1k = (time.perf_counter() - t0) / len(Xp) * 1e6
        timing.append({"model": name, "fit_s": fit_s, "predict_ms_per_1000_rows": pred_ms_per_1k, "cv_total_s": cv_s})
        scores.insert(0, "model", name)
        rows.append(scores)
        a = _agg(scores, ["model", "strategy"])
        for _, r in a.iterrows():
            print(f"  {name:36s} {r.strategy:20s} R2={r.r2:.3f}  x{r.factor_error:.2f}  rho={r.spearman:.3f}  slope={r.calib_slope:.2f}")
    scores = pd.concat(rows, ignore_index=True)
    _save(scores, outdir / "regressors_per_split.csv")
    summary = _agg(scores, ["model", "strategy"]).merge(pd.DataFrame(timing), on="model")
    _save(summary, outdir / "regressors_summary.csv")


# ---------------------------------------------------------------------------
# Stage: ablation (#53)
# ---------------------------------------------------------------------------


def stage_ablation(df: pd.DataFrame, features: list[str], outdir: Path, k: int, repeats: int) -> None:
    print("\n[ablation] drop-one and drop-group on held-out maps")
    y, groups = np.log10(df[TARGET].to_numpy()), df[GROUP].to_numpy()
    splits = [s for r in range(repeats) for s in grouped_kfold(groups, k, seed=r, strategy="grouped_map_seed")]
    shape = _traj_shape_features(df)
    nav = [f for f in NAV_FEATURES if f in features]
    inter = [f for f in INTERACTION_FEATURES if f in features]
    noise_bearing = [f for f in ("localization_bound_m", "localization_index", "cumulative_fim_trace") if f in features]

    def without(drop: list[str]) -> list[str]:
        return [f for f in features if f not in drop]

    sets: dict[str, list[str]] = {"full": features}
    for f in features:
        if f not in shape:
            sets[f"drop {f}"] = without([f])
    sets |= {
        "drop trajectory family (one-hot)": without(shape),
        "drop spectral indices (I, D, L)": without(SPECTRAL),
        "drop spectral indices, add sigma_meas": without(SPECTRAL) + ["sigma_meas"],
        "drop navigation (drift, duration)": without(nav),
        "drop interaction (FIM trace, eff. dof, dx)": without(inter),
        "drop every noise-bearing feature": without(noise_bearing),
        "drop noise-bearing, add sigma_meas": without(noise_bearing) + ["sigma_meas"],
        "full + sigma_meas": features + ["sigma_meas"],
        "base 9 (submitted paper)": [f for f in ALL_FEATURES if f in df.columns],
        "base 9 + navigation": [f for f in ALL_FEATURES if f in df.columns] + nav,
        "map only": [f for f in MAP_FEATURES if f in features],
        "mission only": [f for f in TRAJ_FEATURES if f in features] + nav,
        "raw inputs only (no map statistics)": ["sigma_init_m", "speed_m_s", "duration_s", "ins_drift_rate", "sigma_meas",
                                                "beta", "correlation_length", "dx_m", *shape],
    }

    per_fold: dict[str, pd.DataFrame] = {}
    for name, cols in sets.items():
        scores, _ = cross_validate(build_xgb_pipeline, df[cols].to_numpy(), y, splits)
        per_fold[name] = scores
    base = per_fold["full"]
    rows = []
    for name, sc in per_fold.items():
        r2, r2_ci = _mean_ci(sc["r2"].to_numpy())
        d_r2, d_ci = _mean_ci(sc["r2"].to_numpy() - base["r2"].to_numpy())           # paired by fold
        d_rho, d_rho_ci = _mean_ci(sc["spearman"].to_numpy() - base["spearman"].to_numpy())
        rows.append({
            "feature_set": name, "n_features": len(sets[name]), "r2": r2, "r2_ci": r2_ci,
            "delta_r2": d_r2, "delta_r2_ci": d_ci, "spearman": float(sc["spearman"].mean()),
            "delta_spearman": d_rho, "delta_spearman_ci": d_rho_ci,
            "factor_error": float(sc["factor_error"].mean()), "top_k_overlap": float(sc["top_k_overlap"].mean()),
        })
        print(f"  {name:44s} n={len(sets[name]):2d}  R2={r2:.4f}  dR2={d_r2:+.4f} +-{d_ci:.4f}  drho={d_rho:+.4f}")
    res = pd.DataFrame(rows)
    _save(res, outdir / "ablation_grouped.csv")

    # Where does "noise enters only through b_m" stop holding? Compare the
    # model with and without explicit sigma_meas by noise level.
    splits1 = list(grouped_kfold(groups, k, seed=0, strategy="grouped_map_seed"))
    _, oof_a = cross_validate(build_xgb_pipeline, df[features].to_numpy(), y, splits1)
    _, oof_b = cross_validate(build_xgb_pipeline, df[features + ["sigma_meas"]].to_numpy(), y, splits1)
    edges = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    ta = regime_table(df, y, oof_a, {"sigma_meas": (df["sigma_meas"], edges)})
    tb = regime_table(df, y, oof_b, {"sigma_meas": (df["sigma_meas"], edges)})
    cmp = ta[["bin", "n", "mae_log10", "spearman"]].merge(
        tb[["bin", "mae_log10", "spearman"]], on="bin", suffixes=("_without_sigma_meas", "_with_sigma_meas"))
    _save(cmp, outdir / "ablation_sigma_meas_by_noise.csv")

    top = res[res.feature_set != "full"].sort_values("delta_r2").head(14)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.feature_set[::-1], top.delta_r2[::-1], xerr=top.delta_r2_ci[::-1], color="steelblue")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Change in R2 vs. full feature set (held-out maps)")
    ax.set_title("Feature ablation, grouped by map")
    fig.tight_layout()
    fig.savefig(outdir / "ablation_grouped.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage: denominator effect (#22)
# ---------------------------------------------------------------------------


def stage_denominator(df: pd.DataFrame, features: list[str], outdir: Path, k: int) -> None:
    print("\n[denominator] sigma0 vs. improvement ratio and vs. CEP_final")
    groups = df[GROUP].to_numpy()
    log_s0 = np.log10(df["sigma_init_m"].to_numpy())
    log_cep = np.log10(df[TARGET].to_numpy())
    log_rho = np.log10(df["cep_improvement_ratio"].to_numpy())
    # log rho = log CEP_init - log CEP_final, and CEP_init is sigma0 times a constant.
    ident = float(np.max(np.abs(log_rho - (np.log10(df["initial_cep_m"].to_numpy()) - log_cep))))

    def r2_lin(x: np.ndarray, t: np.ndarray) -> float:
        return float(np.corrcoef(x, t)[0, 1] ** 2)

    splits = list(grouped_kfold(groups, k, 0, strategy="grouped_map_seed"))
    X = df[features].to_numpy()
    Xs0 = log_s0[:, None]
    res = {
        "identity_max_abs_residual_log10": ident,
        "spearman_sigma0_vs_improvement_ratio": float(spearmanr(log_s0, log_rho).statistic),
        "spearman_sigma0_vs_cep_final": float(spearmanr(log_s0, log_cep).statistic),
        "r2_log_sigma0_alone_on_log_ratio": r2_lin(log_s0, log_rho),
        "r2_log_sigma0_alone_on_log_cep_final": r2_lin(log_s0, log_cep),
        "var_log_sigma0": float(np.var(log_s0)), "var_log_cep_final": float(np.var(log_cep)),
        "var_log_ratio": float(np.var(log_rho)), "cov_log_sigma0_log_cep_final": float(np.cov(log_s0, log_cep)[0, 1]),
    }
    for label, target in (("cep_final", log_cep), ("improvement_ratio", log_rho)):
        full, _ = cross_validate(build_xgb_pipeline, X, target, splits)
        only, _ = cross_validate(LinearRegression, Xs0, target, splits)
        res[f"xgb_r2_target_{label}"] = float(full["r2"].mean())
        res[f"sigma0_only_r2_target_{label}"] = float(only["r2"].mean())
    # Same model, same predictions: score the ratio implied by the CEP_final model.
    _, oof = cross_validate(build_xgb_pipeline, X, log_cep, splits)
    implied = np.log10(df["initial_cep_m"].to_numpy()) - oof
    res["r2_ratio_implied_by_cep_final_model"] = float(1 - np.sum((log_rho - implied) ** 2) / np.sum((log_rho - log_rho.mean()) ** 2))
    res["r2_cep_final_same_predictions"] = float(1 - np.sum((log_cep - oof) ** 2) / np.sum((log_cep - log_cep.mean()) ** 2))
    (outdir / "denominator.json").write_text(json.dumps(res, indent=2))
    for kk, v in res.items():
        print(f"  {kk:44s} {v:.4f}")

    # Partial dependence of predicted CEP_final on sigma0 (association in the
    # model, averaged over the other inputs; not a causal statement).
    from sklearn.inspection import partial_dependence

    model = build_xgb_pipeline().fit(X, log_cep)
    sub = np.random.default_rng(0).choice(len(X), min(4000, len(X)), replace=False)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, feat in zip(axes, ["sigma_init_m", "localization_bound_m", "ins_drift_rate"]):
        j = features.index(feat)
        grid = np.quantile(X[:, j], np.linspace(0.02, 0.98, 25))
        pd_res = partial_dependence(model, X[sub], [j], custom_values={j: grid}, kind="average")
        avg = pd_res["average"][0]
        rows += [{"feature": feat, "value": g, "pd_log10_cep_final": a} for g, a in zip(grid, avg)]
        ax.plot(grid, 10 ** avg)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(feat)
        ax.set_ylabel("Predicted CEP_final [m], others averaged")
        slope = np.polyfit(np.log10(grid), avg, 1)[0]
        ax.set_title(f"log-log slope {slope:.2f}", fontsize=9)
    fig.suptitle("Partial dependence of predicted CEP_final (model association, not causal)", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / "partial_dependence.png", dpi=150)
    plt.close(fig)
    _save(pd.DataFrame(rows), outdir / "partial_dependence.csv")


# ---------------------------------------------------------------------------
# Stage: SHAP on the chosen feature set (#53)
# ---------------------------------------------------------------------------


def stage_shap(df: pd.DataFrame, features: list[str], outdir: Path, k: int) -> None:
    final = [f for f in features if f not in FINAL_FEATURES_DROP]
    print(f"\n[shap] {len(final)} features: {', '.join(final)}")
    X, y, groups = df[final].to_numpy(), np.log10(df[TARGET].to_numpy()), df[GROUP].to_numpy()
    sp = next(iter(grouped_kfold(groups, k, 0)))
    pipe = build_xgb_pipeline().fit(X[sp.train], y[sp.train])
    test = sp.test[np.random.default_rng(0).choice(len(sp.test), min(5000, len(sp.test)), replace=False)]
    shap_dict = compute_shap_values(pipe, X[test], final)
    plot_shap_summary(shap_dict, outdir / "shap_summary_final.png")
    vals = np.asarray(shap_dict["shap_values"])
    imp = pd.DataFrame({"feature": final, "mean_abs_shap_log10": np.abs(vals).mean(axis=0)})
    shape = [f for f in final if f.startswith("traj_is_")]
    if shape:   # report the one-hot family as one input
        fam = float(np.abs(vals[:, [final.index(f) for f in shape]].sum(axis=1)).mean())
        imp = pd.concat([imp[~imp.feature.isin(shape)], pd.DataFrame([{"feature": "trajectory family (one-hot, summed)", "mean_abs_shap_log10": fam}])])
    imp = imp.sort_values("mean_abs_shap_log10", ascending=False).reset_index(drop=True)
    imp["share"] = imp.mean_abs_shap_log10 / imp.mean_abs_shap_log10.sum()
    _save(imp, outdir / "shap_importance_final.csv")
    print(imp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    (outdir / "final_features.json").write_text(json.dumps({"features": final, "dropped": FINAL_FEATURES_DROP}, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

STAGES = ["splits", "baselines", "regressors", "ablation", "denominator", "shap"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="Merged sweep output (csv or csv.gz) with a map_seed column.")
    ap.add_argument("--outdir", default="data/analysis_m1")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=200, help="Cluster-bootstrap resamples for rank-correlation intervals.")
    ap.add_argument("--ablation-repeats", type=int, default=2, help="Repeats of the grouped K-fold with different map assignments.")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--no-gp", action="store_true", help="Skip the Gaussian-process regressor (slowest model).")
    ap.add_argument("--quick", action="store_true", help="Smoke test: 6,000-row subsample, 3 folds, no bootstrap, no GP.")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = _load_data(args.csv)
    if GROUP not in df.columns:
        raise SystemExit(f"{args.csv} has no '{GROUP}' column; leak-free splits need sweep v2 or later.")
    if args.quick:
        df = df.sample(min(6000, len(df)), random_state=0)
        args.folds, args.n_boot, args.ablation_repeats, args.no_gp = 3, 0, 1, True
    df = df.reset_index(drop=True)
    features = _select_features(df, "full")
    print(f"{len(df)} rows, {df[GROUP].nunique()} maps, {len(features)} features: {', '.join(features)}")

    oof = None
    if "splits" in args.stages:
        oof = stage_splits(df, features, outdir, args.folds, args.n_boot)
    if "baselines" in args.stages:
        stage_baselines(df, features, outdir, args.folds, args.n_boot, args.n_jobs, oof)
    if "regressors" in args.stages:
        stage_regressors(df, features, outdir, args.folds, with_gp=not args.no_gp)
    if "ablation" in args.stages:
        stage_ablation(df, features, outdir, args.folds, args.ablation_repeats)
    if "denominator" in args.stages:
        stage_denominator(df, features, outdir, args.folds)
    if "shap" in args.stages:
        stage_shap(df, features, outdir, args.folds)
    print(f"\nDone. Outputs in {outdir}")


if __name__ == "__main__":
    main()
