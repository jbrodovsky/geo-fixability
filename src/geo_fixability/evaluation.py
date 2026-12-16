"""
Evaluation utilities shared by every modelling experiment.

Two things live here:

* **Splits** that do not leak. A sweep reuses each synthetic map for many
  scenarios, so a random row split puts the same map in train and test.
  :func:`grouped_kfold` holds out whole maps; :func:`level_holdouts` and
  :func:`category_holdouts` hold out a parameter region or a trajectory family.
* **Metrics** for an ordinal screening tool. R^2 on log10 CEP over several
  decades says little about whether candidates are ranked correctly, so
  :func:`summarize` also reports rank correlations with bootstrap confidence
  intervals, top-k overlap, pairwise ordering accuracy and error in metres,
  and :func:`regime_table` breaks the error down by operating regime.

All targets and predictions are log10 of CEP in metres unless stated.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    """One train/test partition: positional row indices plus a label."""

    strategy: str   # e.g. "grouped_map_seed", "holdout_level", "random"
    name: str       # e.g. "fold3", "beta=3.5"
    train: np.ndarray
    test: np.ndarray


def random_kfold(n: int, k: int = 5, seed: int = 0) -> Iterator[Split]:
    """
    Row-level K-fold. Leaks maps between train and test; kept only to measure
    how optimistic it is next to :func:`grouped_kfold`.
    """
    perm = np.random.default_rng(seed).permutation(n)
    for i, test in enumerate(np.array_split(perm, k)):
        yield Split("random", f"fold{i}", np.setdiff1d(perm, test), np.sort(test))


def grouped_kfold(groups: Sequence, k: int = 5, seed: int = 0, strategy: str = "grouped") -> Iterator[Split]:
    """
    K-fold in which every group (for example ``map_seed``) is entirely in
    train or entirely in test.

    Parameters
    ----------
    groups : array-like, shape (n,)
        Group label per row.
    k : int
        Number of folds; must not exceed the number of distinct groups.
    seed : int
        Seed for the shuffle that assigns groups to folds.
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if k > len(uniq):
        raise ValueError(f"k={k} folds but only {len(uniq)} groups")
    shuffled = np.random.default_rng(seed).permutation(uniq)
    idx = np.arange(len(groups))
    for i, fold_groups in enumerate(np.array_split(shuffled, k)):
        mask = np.isin(groups, fold_groups)
        yield Split(strategy, f"fold{i}", idx[~mask], idx[mask])


def level_holdouts(
    df: pd.DataFrame,
    columns: Sequence[str],
    max_discrete_levels: int = 20,
    quantile: float = 0.9,
    min_rows: int = 50,
) -> Iterator[Split]:
    """
    Extrapolation holdouts: withhold a whole region of one parameter.

    A column with at most ``max_discrete_levels`` distinct values is a grid
    parameter and its largest level is withheld. Any other column is
    continuous and its top ``1 - quantile`` tail is withheld.
    """
    idx = np.arange(len(df))
    for col in columns:
        if col not in df.columns:
            continue
        vals = df[col].to_numpy()
        if len(np.unique(vals)) <= max_discrete_levels:
            top = vals.max()
            mask, name = vals == top, f"{col}={top:g}"
        else:
            cut = np.quantile(vals, quantile)
            mask, name = vals >= cut, f"{col}>={cut:.3g}"
        if mask.sum() < min_rows or (~mask).sum() < min_rows:
            continue
        yield Split("holdout_level", name, idx[~mask], idx[mask])


def category_holdouts(df: pd.DataFrame, column: str, min_rows: int = 50) -> Iterator[Split]:
    """Leave-one-category-out (for example one trajectory family at a time)."""
    idx = np.arange(len(df))
    vals = df[column].to_numpy()
    for cat in sorted(pd.unique(vals)):
        mask = vals == cat
        if mask.sum() < min_rows or (~mask).sum() < min_rows:
            continue
        yield Split(f"holdout_{column}", str(cat), idx[~mask], idx[mask])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def top_k_overlap(y_true: np.ndarray, y_pred: np.ndarray, frac: float = 0.1) -> float:
    """
    Fraction of the truly best ``frac`` of scenarios (lowest CEP) that the
    prediction also places in its best ``frac``. Chance level is ``frac``.
    """
    k = max(1, int(round(frac * len(y_true))))
    best_true = set(np.argsort(y_true, kind="stable")[:k].tolist())
    best_pred = set(np.argsort(y_pred, kind="stable")[:k].tolist())
    return len(best_true & best_pred) / k


def pairwise_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, n_pairs: int = 200_000, seed: int = 0,
) -> float:
    """
    Probability that a random pair of scenarios is ordered the same way by
    truth and prediction. 0.5 is chance, 1.0 is a perfect ranking. Ties in
    truth are skipped; ties in prediction count as half.
    """
    n = len(y_true)
    if n < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    dt = y_true[i] - y_true[j]
    dp = y_pred[i] - y_pred[j]
    keep = dt != 0
    if not keep.any():
        return float("nan")
    s = np.sign(dt[keep]) * np.sign(dp[keep])
    return float(np.mean(np.where(s > 0, 1.0, np.where(s == 0, 0.5, 0.0))))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def bootstrap_ci(
    stat: Callable[[np.ndarray], float],
    n: int,
    groups: np.ndarray | None = None,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """
    Percentile bootstrap interval for ``stat(row_indices)``.

    If ``groups`` is given the resampling unit is the group (cluster
    bootstrap), which is the honest choice when rows that share a map are
    correlated.
    """
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    if groups is None:
        for b in range(n_boot):
            vals[b] = stat(rng.integers(0, n, n))
    else:
        order = np.argsort(groups, kind="stable")
        uniq, starts = np.unique(np.asarray(groups)[order], return_index=True)
        members = np.split(order, starts[1:])
        for b in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            vals[b] = stat(np.concatenate([members[p] for p in pick]))
    lo, hi = np.nanquantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarize(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 200,
    top_frac: float = 0.1,
    seed: int = 0,
) -> dict[str, float]:
    """
    Accuracy and ranking metrics for predictions of log10 CEP [m].

    Parameters
    ----------
    y_true, y_pred : ndarray, shape (n,)
        log10 of CEP in metres.
    groups : ndarray, shape (n,), optional
        Cluster label (map) for the bootstrap. Row bootstrap if omitted.
    n_boot : int
        Bootstrap resamples for the rank-correlation intervals; 0 disables.
    top_frac : float
        Fraction used for the top-k overlap, in (0, 1).

    Returns
    -------
    dict
        ``r2`` and ``mae_log10`` (log space), ``factor_error`` (10**MAE, the
        typical multiplicative error), ``median_abs_err_m`` and
        ``median_rel_err`` (metres and fraction of truth), ``bias_log10``,
        ``calib_slope`` (slope of truth on prediction; 1 is ideal),
        ``spearman`` and ``kendall`` with ``_lo`` / ``_hi`` 95 % bounds,
        ``top_k_overlap``, ``pairwise_acc`` and ``n``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    cep_true, cep_pred = 10.0 ** y_true, 10.0 ** y_pred
    var_pred = float(np.var(y_pred, ddof=1))
    out = {
        "n": int(len(y_true)),
        "r2": _r2(y_true, y_pred),
        "mae_log10": float(np.mean(np.abs(err))),
        "factor_error": float(10.0 ** np.mean(np.abs(err))),
        "bias_log10": float(np.mean(err)),
        "median_abs_err_m": float(np.median(np.abs(cep_pred - cep_true))),
        "median_rel_err": float(np.median(np.abs(cep_pred - cep_true) / cep_true)),
        "calib_slope": float(np.cov(y_pred, y_true)[0, 1] / var_pred) if var_pred > 0 else float("nan"),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "kendall": float(kendalltau(y_true, y_pred).statistic),
        "top_k_overlap": top_k_overlap(y_true, y_pred, top_frac),
        "pairwise_acc": pairwise_accuracy(y_true, y_pred, seed=seed),
    }
    if n_boot > 0:
        for key, fn in (("spearman", spearmanr), ("kendall", kendalltau)):
            lo, hi = bootstrap_ci(
                lambda ix, fn=fn: fn(y_true[ix], y_pred[ix]).statistic,
                len(y_true), groups=groups, n_boot=n_boot, seed=seed,
            )
            out[f"{key}_lo"], out[f"{key}_hi"] = lo, hi
    return out


def regime_table(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regimes: dict[str, tuple[pd.Series | np.ndarray, Sequence[float]]],
) -> pd.DataFrame:
    """
    Error by operating regime.

    Parameters
    ----------
    df : pd.DataFrame
        Rows aligned with ``y_true`` / ``y_pred`` (only its length is used).
    y_true, y_pred : ndarray
        log10 CEP [m].
    regimes : dict
        ``name -> (values, bin_edges)``. Each row is assigned to the bin of
        ``values`` it falls in; edges are interior cut points.

    Returns
    -------
    pd.DataFrame
        One row per (regime, bin) with ``n``, ``r2``, ``mae_log10``,
        ``factor_error``, ``median_abs_err_m``, ``median_rel_err`` and
        ``spearman``.
    """
    if len(df) != len(y_true):
        raise ValueError("df and y_true must be aligned")
    rows = []
    for name, (values, edges) in regimes.items():
        v = np.asarray(values, dtype=float)
        bins = np.digitize(v, edges)
        bounds = [-np.inf, *edges, np.inf]
        for b in range(len(edges) + 1):
            m = bins == b
            if m.sum() < 20:
                continue
            s = summarize(y_true[m], y_pred[m], n_boot=0)
            rows.append({
                "regime": name,
                "bin": f"[{bounds[b]:.3g}, {bounds[b + 1]:.3g})",
                **{k: s[k] for k in ("n", "r2", "mae_log10", "factor_error", "median_abs_err_m", "median_rel_err", "spearman")},
            })
    return pd.DataFrame(rows)


def cross_validate(
    make_model: Callable[[], object],
    X: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Split],
    groups: np.ndarray | None = None,
    n_boot: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Fit a fresh model on every split and score it.

    Returns
    -------
    scores : pd.DataFrame
        One row per split: ``strategy``, ``split``, ``n_train`` and the
        :func:`summarize` metrics on the test rows.
    oof : ndarray, shape (n,)
        Out-of-fold predictions from the *last* split that tested each row
        (NaN where a row was never tested). For a K-fold this is the full
        out-of-fold prediction vector.
    """
    oof = np.full(len(y), np.nan)
    rows = []
    for sp in splits:
        model = make_model()
        model.fit(X[sp.train], y[sp.train])
        pred = np.asarray(model.predict(X[sp.test]), dtype=float)
        oof[sp.test] = pred
        g = None if groups is None else groups[sp.test]
        rows.append({
            "strategy": sp.strategy, "split": sp.name, "n_train": len(sp.train),
            **summarize(y[sp.test], pred, groups=g, n_boot=n_boot),
        })
    return pd.DataFrame(rows), oof
