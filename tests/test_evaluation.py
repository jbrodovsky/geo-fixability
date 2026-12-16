"""Leak-free splits and ranking metrics (#16, #17)."""

import numpy as np
import pandas as pd
import pytest

from geo_fixability.evaluation import (
    bootstrap_ci, category_holdouts, cross_validate, grouped_kfold, level_holdouts,
    pairwise_accuracy, random_kfold, regime_table, summarize, top_k_overlap,
)


def test_grouped_kfold_never_splits_a_group():
    groups = np.repeat(np.arange(23), 7)
    splits = list(grouped_kfold(groups, k=5, seed=1))
    tested = np.concatenate([s.test for s in splits])
    assert sorted(tested) == list(range(len(groups)))          # each row tested once
    for s in splits:
        assert not set(groups[s.train]) & set(groups[s.test])  # no map on both sides
        assert len(s.train) + len(s.test) == len(groups)


def test_grouped_kfold_rejects_too_many_folds():
    with pytest.raises(ValueError):
        list(grouped_kfold(np.array([0, 0, 1, 1]), k=3))


def test_random_kfold_partitions_rows():
    splits = list(random_kfold(103, k=5, seed=0))
    assert sorted(np.concatenate([s.test for s in splits])) == list(range(103))
    assert all(not set(s.train) & set(s.test) for s in splits)


def test_level_and_category_holdouts():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "beta": np.tile([1.0, 2.0, 3.5], 200),
        "sigma": rng.uniform(1, 100, 600),
        "family": np.tile(["a", "b"], 300),
    })
    by_name = {s.name: s for s in level_holdouts(df, ["beta", "sigma", "missing"])}
    assert set(df.beta.to_numpy()[by_name["beta=3.5"].test]) == {3.5}
    assert 3.5 not in set(df.beta.to_numpy()[by_name["beta=3.5"].train])
    (cont,) = [s for n, s in by_name.items() if n.startswith("sigma>=")]
    assert df.sigma.to_numpy()[cont.test].min() > df.sigma.to_numpy()[cont.train].max()
    assert len(cont.test) == pytest.approx(60, abs=2)
    fams = list(category_holdouts(df, "family"))
    assert [s.name for s in fams] == ["a", "b"]
    assert set(df.family.to_numpy()[fams[0].train]) == {"b"}


def test_ranking_metrics_extremes():
    y = np.linspace(0, 3, 500)
    assert top_k_overlap(y, y) == 1.0
    assert top_k_overlap(y, -y) == 0.0
    assert pairwise_accuracy(y, 2 * y + 1) == 1.0
    assert pairwise_accuracy(y, -y) == 0.0
    assert pairwise_accuracy(y, np.zeros_like(y)) == 0.5
    noise = np.random.default_rng(0).normal(size=5000)
    assert pairwise_accuracy(np.random.default_rng(1).normal(size=5000), noise) == pytest.approx(0.5, abs=0.01)


def test_summarize_values_and_intervals():
    rng = np.random.default_rng(0)
    y = rng.normal(1.0, 1.0, 2000)
    pred = y + rng.normal(0, 0.3, 2000)
    groups = np.repeat(np.arange(100), 20)
    s = summarize(y, pred, groups=groups, n_boot=100)
    assert s["r2"] == pytest.approx(1 - 0.09, abs=0.02)
    assert s["factor_error"] == pytest.approx(10 ** s["mae_log10"])
    assert s["spearman_lo"] < s["spearman"] < s["spearman_hi"]
    assert s["kendall_lo"] < s["kendall"] < s["kendall_hi"]
    assert s["calib_slope"] == pytest.approx(1 / 1.09, abs=0.03)
    # exact prediction: zero error in metres, unit slope
    e = summarize(y, y, n_boot=0)
    assert e["median_abs_err_m"] == 0.0 and e["r2"] == 1.0 and e["calib_slope"] == pytest.approx(1.0)
    assert "spearman_lo" not in e


def test_cluster_bootstrap_is_wider_than_row_bootstrap():
    """Rows that share a map are correlated, so resampling maps must widen the CI."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 50)
    x = rng.normal(size=40)[groups] + 0.1 * rng.normal(size=2000)
    stat = lambda ix: float(np.mean(x[ix]))  # noqa: E731
    lo_r, hi_r = bootstrap_ci(stat, len(x), n_boot=300)
    lo_c, hi_c = bootstrap_ci(stat, len(x), groups=groups, n_boot=300)
    assert (hi_c - lo_c) > 3 * (hi_r - lo_r)


def test_regime_table_and_cross_validate():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 2))
    y = X @ np.array([1.0, -0.5]) + 0.05 * rng.normal(size=600)
    groups = np.repeat(np.arange(30), 20)
    scores, oof = cross_validate(LinearRegression, X, y, list(grouped_kfold(groups, k=5)), groups=groups)
    assert len(scores) == 5 and scores.r2.min() > 0.98 and not np.isnan(oof).any()
    tab = regime_table(pd.DataFrame(X), y, oof, {"x0": (X[:, 0], [-0.5, 0.5])})
    assert list(tab.regime) == ["x0"] * 3 and tab.n.sum() == 600
