"""Tests for building model input rows on new terrain (predict_features)."""

import math

import numpy as np
import pytest

from geo_fixability.metrics import map_information_content
from geo_fixability.pipeline import ScenarioParams, _get_field, run_scenario
from geo_fixability.predict_features import Scenario, feature_row
from geo_fixability.trajectory import sigma_a_for_drift

LEGACY = [
    "gradient_rms", "information_index", "spatial_diversity_index",
    "localization_index", "localization_bound_m", "correlation_length_m",
    "speed_m_s", "total_distance_m", "sigma_init_m",
]
FULL = LEGACY + [
    "cumulative_fim_trace", "effective_dof", "dx_m", "ins_drift_rate", "duration_s",
    "traj_is_dubins", "traj_is_figure8", "traj_is_lawnmower",
    "traj_is_random_waypoints", "traj_is_star", "traj_is_transect",
]


@pytest.fixture(scope="module")
def field_and_metrics():
    rng_state = np.random.get_state()
    np.random.seed(3)
    from geo_fixability.mapping import generate_field_spectral
    field = generate_field_spectral(shape=(128, 128), beta=2.0, correlation_length=10.0)
    np.random.set_state(rng_state)
    return field, map_information_content(field, dx=25.0, sigma_meas=0.1)


def test_legacy_row_matches_manual_order(field_and_metrics):
    _, m = field_and_metrics
    sc = Scenario(speed=5.0, duration=300.0, sigma_init=200.0)
    row = feature_row(LEGACY, m, sc, dx=25.0)
    expected = [m[k] for k in LEGACY[:6]] + [5.0, 1500.0, 200.0]
    np.testing.assert_allclose(row, expected)


def test_full_row_one_hot_and_navigation(field_and_metrics):
    field, m = field_and_metrics
    sc = Scenario(speed=5.0, duration=300.0, sigma_init=200.0,
                  ins_drift_rate=0.1, trajectory_type="figure8")
    row = dict(zip(FULL, feature_row(FULL, m, sc, dx=25.0, field=field, sigma_meas=0.1)))
    assert row["traj_is_figure8"] == 1.0
    assert sum(row[c] for c in FULL if c.startswith("traj_is_")) == 1.0
    assert row["ins_drift_rate"] == 0.1 and row["duration_s"] == 300.0 and row["dx_m"] == 25.0
    assert row["effective_dof"] == pytest.approx(1500.0 / m["correlation_length_m"])
    assert row["cumulative_fim_trace"] > 0


def test_unknown_feature_and_unseen_family_fail_loudly(field_and_metrics):
    field, m = field_and_metrics
    sc = Scenario(speed=5.0, duration=300.0, sigma_init=200.0)
    with pytest.raises(KeyError):
        feature_row(LEGACY + ["no_such_feature"], m, sc, dx=25.0)
    with pytest.raises(ValueError):
        feature_row(["traj_is_star", "traj_is_dubins"], m,
                    Scenario(5.0, 300.0, 200.0, trajectory_type="transect"), dx=25.0)
    with pytest.raises(ValueError):
        feature_row(["cumulative_fim_trace"], m, sc, dx=25.0)  # no field given


@pytest.mark.parametrize("family", ["star", "lawnmower", "dubins"])
def test_row_reproduces_sweep_v2_features(family):
    """Features built for prediction equal those the v2 sweep trained on.

    Path length uses speed*duration; the flown path can differ slightly (turn-rate
    truncation), hence the 1% tolerance on distance-based features.
    """
    p = ScenarioParams(
        sigma_init=100.0, speed=4.0, duration=300.0, ins_drift_rate=0.05,
        sigma_meas=0.1, beta=2.0, correlation_length=300.0, dx=25.0,
        trajectory_type=family, vehicle_model="3dof", star_from_duration=True,
        map_seed=11, noise_seed=5, map_npix_fixed=192, error_model="ins4",
    )
    sigma_a, Q = sigma_a_for_drift(p.ins_drift_rate, eval_time=3600.0, dt=p.dt)
    res = run_scenario(p, sigma_a=sigma_a, Q=Q)
    assert res["status"] == "ok", res["status"]

    field = _get_field(11, 192, 2.0, 300.0 / 25.0)
    m = map_information_content(field, dx=25.0, sigma_meas=0.1)
    sc = Scenario(speed=4.0, duration=300.0, sigma_init=100.0, ins_drift_rate=0.05,
                  trajectory_type=family, seed=5)
    row = dict(zip(FULL, feature_row(FULL, m, sc, dx=25.0, field=field, sigma_meas=0.1)))

    assert row["cumulative_fim_trace"] == pytest.approx(res["cumulative_fim_trace"], rel=1e-9)
    assert row["effective_dof"] == pytest.approx(res["effective_dof"], rel=1e-2)
    assert row["total_distance_m"] == pytest.approx(res["total_distance"], rel=1e-2)
    assert math.isclose(row["gradient_rms"], res["gradient_rms"])


def test_final_feature_mode_drops_spectral_indices():
    import pandas as pd

    from geo_fixability.scripts.analyze_results import (
        ALL_FEATURES, INTERACTION_FEATURES, NAV_FEATURES, SPECTRAL_FEATURES, _select_features,
    )

    cols = ALL_FEATURES + INTERACTION_FEATURES + NAV_FEATURES + ["traj_is_star", "traj_is_dubins"]
    df = pd.DataFrame({c: [1.0, 2.0] for c in cols})
    full = _select_features(df, "full")
    final = _select_features(df, "final")
    assert set(SPECTRAL_FEATURES) <= set(full)
    assert not set(SPECTRAL_FEATURES) & set(final)
    assert final == [f for f in full if f not in SPECTRAL_FEATURES]
