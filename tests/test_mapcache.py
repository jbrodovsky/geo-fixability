"""Cached map quantities must give exactly the uncached results (#58)."""

import numpy as np
import pytest

from geo_fixability.features import extract_all_features
from geo_fixability.mapcache import prepare_map
from geo_fixability.mapping import generate_field_spectral
from geo_fixability.metrics import map_information_content
from geo_fixability.navigation import pcrb_trajectory
from geo_fixability.pipeline import ScenarioParams, run_scenario
from geo_fixability.trajectory import ins_error_model

DX = 20.0


@pytest.fixture(scope="module")
def field():
    np.random.seed(3)
    return generate_field_spectral((192, 192), beta=2.0, correlation_length=12.0)


@pytest.fixture(scope="module")
def path():
    t = np.arange(0.0, 200.0)
    pos = np.column_stack([4.0 * t - 400.0, 300.0 * np.sin(t / 30.0)])
    return pos, t


@pytest.mark.parametrize("sigma_meas", [0.05, 0.5])
def test_map_metrics_identical(field, sigma_meas):
    prepared = prepare_map(field, DX)
    assert prepared.metrics(sigma_meas) == map_information_content(field, dx=DX, sigma_meas=sigma_meas)


def test_pcrb_identical(field, path):
    pos, _ = path
    prepared = prepare_map(field, DX)
    F, Q = ins_error_model(0.01, 1.0)
    P0 = np.eye(2) * 200.0**2
    a = pcrb_trajectory(pos, field, DX, 0.1, P0, Q, F=F, gradient_method="central")
    b = pcrb_trajectory(pos, field, DX, 0.1, P0, Q, F=F, gradients=prepared.gradients, gradient_method="central")
    np.testing.assert_array_equal(a, b)


def test_interpolant_gradient_matches_interpolated_surface(field):
    """The bound's Jacobian is the slope of the surface the PF measures."""
    from geo_fixability.filtering import _interp_batch
    from geo_fixability.navigation import interpolant_gradient

    rng = np.random.default_rng(0)
    half = field.shape[0] * DX / 2.0
    eps = 1e-4 * DX
    for _ in range(50):
        # Stay inside one cell so the finite difference does not cross a kink.
        cx, cy = (np.floor(rng.uniform(-0.8, 0.8, 2) * half / DX) + rng.uniform(0.2, 0.8, 2)) * DX
        gx, gy = interpolant_gradient(field, cx, cy, DX)
        h = lambda x, y: _interp_batch(field, np.array([x]), np.array([y]), DX)[0][0]
        np.testing.assert_allclose(gx, (h(cx + eps, cy) - h(cx - eps, cy)) / (2 * eps), rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(gy, (h(cx, cy + eps) - h(cx, cy - eps)) / (2 * eps), rtol=1e-5, atol=1e-9)


def test_pcrb_gradient_methods(path):
    """Both Jacobians agree on a plane; the interpolant one sees more slope on a rough map."""
    pos, _ = path
    F, Q = ins_error_model(0.01, 1.0)
    P0 = np.eye(2) * 200.0**2
    n = 256
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    plane = 0.01 * jj - 0.02 * ii
    a = pcrb_trajectory(pos, plane, DX, 0.1, P0, Q, F=F)
    b = pcrb_trajectory(pos, plane, DX, 0.1, P0, Q, F=F, gradient_method="central")
    np.testing.assert_allclose(a, b, rtol=1e-9)
    rough = np.random.default_rng(1).standard_normal((n, n))
    a = pcrb_trajectory(pos, rough, DX, 0.1, P0, Q, F=F)
    b = pcrb_trajectory(pos, rough, DX, 0.1, P0, Q, F=F, gradient_method="central")
    assert np.trace(a[-1]) < np.trace(b[-1])
    with pytest.raises(ValueError):
        pcrb_trajectory(pos, rough, DX, 0.1, P0, Q, F=F, gradient_method="nope")


def test_features_identical(field, path):
    pos, t = path
    prepared = prepare_map(field, DX)
    a = extract_all_features(pos, t, field, DX, 0.1)
    b = extract_all_features(pos, t, field, DX, 0.1, gradients=prepared.gradients, map_base=prepared.base)
    assert a == b


def test_pipeline_uses_one_prepared_map_per_field():
    """Two scenarios on one map reuse the prepared map and still differ in output."""
    from geo_fixability import pipeline

    common = dict(speed=5.0, duration=120.0, ins_drift_rate=0.1, beta=2.0, correlation_length=300.0,
                  dx=25.0, dt=1.0, seed=7, map_seed=11, map_npix_fixed=128)
    pipeline._PREPARED_CACHE.clear()
    r1 = run_scenario(ScenarioParams(sigma_init=100.0, sigma_meas=0.05, **common))
    r2 = run_scenario(ScenarioParams(sigma_init=100.0, sigma_meas=0.5, **common))
    assert r1["status"] == r2["status"] == "ok"
    assert len(pipeline._PREPARED_CACHE) == 1
    assert r1["gradient_rms"] == r2["gradient_rms"]
    assert r2["localization_bound_m"] == pytest.approx(10.0 * r1["localization_bound_m"])
    assert r2["final_cep_m"] > r1["final_cep_m"]
