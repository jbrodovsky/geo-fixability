"""
Core unit tests for geo-fixability modules.

All tests use small arrays (64×64 fields, 50-step trajectories) and complete
in under 30 seconds total.
"""

import math

import numpy as np
import pytest

from geo_fixability.features import (
    trajectory_features,
    trajectory_map_features,
    extract_all_features,
)
from geo_fixability.mapping import generate_field_spectral
from geo_fixability.trajectory import (
    star_trajectory,
    straight_trajectory,
    lawnmower_trajectory,
    spiral_trajectory,
    random_walk_trajectory,
    figure8_trajectory,
    imu_dead_reckoning,
)
from geo_fixability.navigation import (
    pcrb_trajectory,
    navigation_improvement,
    compute_field_gradients,
)
from geo_fixability.filtering import particle_filter
from geo_fixability.metrics import map_information_content


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _small_field(seed=42):
    """64×64 synthetic spectral field."""
    np.random.seed(seed)
    return generate_field_spectral((64, 64), beta=2.0, correlation_length=5.0)


def _tiny_star(D=500.0, speed=5.0, dt=10.0):
    """Short star trajectory that stays well within a 64×64 field at dx=30."""
    return star_trajectory(D=D, speed=speed, dt=dt, n_arms=8)


def _pcrb_inputs(field, dx=30.0):
    """Default PCRB inputs for a 64×64 field at 30 m/pixel."""
    P_init = np.eye(2) * 500.0 ** 2
    Q = np.eye(2) * 1.0
    return P_init, Q, dx


# ---------------------------------------------------------------------------
# mapping.py
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0, 3.0])
def test_spectral_field_normalization(beta):
    np.random.seed(42)
    field = generate_field_spectral((64, 64), beta=beta, correlation_length=5.0)
    assert abs(field.mean()) < 0.05
    assert abs(field.std() - 1.0) < 0.05


def test_spectral_field_shape():
    np.random.seed(42)
    field = generate_field_spectral((32, 48), beta=2.0, correlation_length=4.0)
    assert field.shape == (32, 48)


# ---------------------------------------------------------------------------
# trajectory.py
# ---------------------------------------------------------------------------

def test_star_trajectory_origin():
    pos, _ = star_trajectory(D=500.0, speed=5.0, dt=1.0, n_arms=8)
    assert np.allclose(pos[0], [0.0, 0.0], atol=1e-9)
    assert np.allclose(pos[-1], [0.0, 0.0], atol=1e-6)


def test_star_trajectory_distance():
    D, n_arms = 500.0, 8
    pos, _ = star_trajectory(D=D, speed=5.0, dt=1.0, n_arms=n_arms)
    diffs = np.diff(pos, axis=0)
    total_dist = float(np.sum(np.linalg.norm(diffs, axis=1)))
    expected = 2 * n_arms * D
    assert abs(total_dist - expected) / expected < 0.01


def test_star_trajectory_times_monotonic():
    _, times = star_trajectory(D=500.0, speed=5.0, dt=1.0)
    assert np.all(np.diff(times) > 0)


def test_imu_dead_reckoning_shape():
    pos, times = _tiny_star()
    sigma_v, sigma_a = 0.01, 0.001
    noisy, err = imu_dead_reckoning(pos, times, sigma_v, sigma_a, seed=0)
    assert noisy.shape == pos.shape
    assert err.shape == pos.shape


def test_imu_dead_reckoning_anchored():
    pos, times = _tiny_star()
    noisy, err = imu_dead_reckoning(pos, times, 0.01, 0.001, seed=0)
    # First position is anchored to truth
    assert np.allclose(err[0], [0.0, 0.0], atol=1e-9)


# ---------------------------------------------------------------------------
# navigation.py — PCRB
# ---------------------------------------------------------------------------

def test_pcrb_shape():
    field = _small_field()
    pos, times = _tiny_star()
    P_init, Q, dx = _pcrb_inputs(field)
    P_traj = pcrb_trajectory(pos, field, dx, sigma_meas=1.0, P_init=P_init, Q=Q)
    assert P_traj.shape == (len(pos), 2, 2)


def test_pcrb_first_equals_P_init():
    field = _small_field()
    pos, times = _tiny_star()
    P_init, Q, dx = _pcrb_inputs(field)
    P_traj = pcrb_trajectory(pos, field, dx, sigma_meas=1.0, P_init=P_init, Q=Q)
    assert np.allclose(P_traj[0], P_init)


def test_pcrb_improving():
    """Uncertainty should decrease along a star trajectory over a non-flat field."""
    field = _small_field()
    pos, times = _tiny_star()
    P_init, Q, dx = _pcrb_inputs(field)
    P_traj = pcrb_trajectory(pos, field, dx, sigma_meas=1.0, P_init=P_init, Q=Q)
    trace_init = float(np.trace(P_traj[0]))
    trace_final = float(np.trace(P_traj[-1]))
    assert trace_final < trace_init


def test_pcrb_flat_field_no_improvement():
    """On a zero field (no gradient) PCRB should not improve below P_init."""
    flat = np.zeros((64, 64))
    pos, times = _tiny_star()
    P_init = np.eye(2) * 500.0 ** 2
    Q = np.eye(2) * 1.0
    dx = 30.0
    P_traj = pcrb_trajectory(pos, flat, dx, sigma_meas=1.0, P_init=P_init, Q=Q)
    # Final trace ≥ initial trace (no information to reduce uncertainty)
    assert np.trace(P_traj[-1]) >= np.trace(P_traj[0]) - 1e-6


# ---------------------------------------------------------------------------
# navigation.py — navigation_improvement
# ---------------------------------------------------------------------------

_EXPECTED_IMPROVEMENT_KEYS = {
    "pos_uncertainty",
    "initial_uncertainty_m",
    "final_uncertainty_m",
    "improvement_ratio",
    "reduction_fraction",
    "cep_initial_m",
    "cep_final_m",
    "cep_improvement_ratio",
}


def test_navigation_improvement_keys():
    field = _small_field()
    pos, _ = _tiny_star()
    P_init, Q, dx = _pcrb_inputs(field)
    P_traj = pcrb_trajectory(pos, field, dx, sigma_meas=1.0, P_init=P_init, Q=Q)
    result = navigation_improvement(P_traj)
    assert _EXPECTED_IMPROVEMENT_KEYS == set(result.keys())


def test_navigation_improvement_ratio_ge_1():
    field = _small_field()
    pos, _ = _tiny_star()
    P_init, Q, dx = _pcrb_inputs(field)
    P_traj = pcrb_trajectory(pos, field, dx, sigma_meas=1.0, P_init=P_init, Q=Q)
    result = navigation_improvement(P_traj)
    assert result["improvement_ratio"] >= 1.0 - 1e-9


# ---------------------------------------------------------------------------
# filtering.py — particle_filter
# ---------------------------------------------------------------------------

_EXPECTED_PF_KEYS = {"P_trajectory", "mean_trajectory", "error_trajectory", "pos_uncertainty", "n_eff", "n_weight_resets"}


def test_particle_filter_output_keys():
    np.random.seed(0)
    field = _small_field()
    pos, times = _tiny_star()
    P_init, Q, dx = _pcrb_inputs(field)
    result = particle_filter(
        pos, times, field, dx,
        sigma_meas=1.0, P_init=P_init, Q=Q,
        n_particles=200, seed=0,
    )
    assert _EXPECTED_PF_KEYS == set(result.keys())


def test_particle_filter_output_shapes():
    np.random.seed(0)
    field = _small_field()
    pos, times = _tiny_star()
    N = len(pos)
    P_init, Q, dx = _pcrb_inputs(field)
    result = particle_filter(
        pos, times, field, dx,
        sigma_meas=1.0, P_init=P_init, Q=Q,
        n_particles=200, seed=0,
    )
    assert result["P_trajectory"].shape == (N, 2, 2)
    assert result["mean_trajectory"].shape == (N, 2)
    assert result["pos_uncertainty"].shape == (N,)
    assert result["n_eff"].shape == (N,)


def test_particle_filter_uncertainty_bounded():
    """PF position uncertainty should decrease over a non-flat field."""
    np.random.seed(1)
    field = _small_field()
    pos, times = _tiny_star()
    P_init, Q, dx = _pcrb_inputs(field)
    result = particle_filter(
        pos, times, field, dx,
        sigma_meas=1.0, P_init=P_init, Q=Q,
        n_particles=500, seed=1,
    )
    assert result["pos_uncertainty"][-1] < result["pos_uncertainty"][0]


# ---------------------------------------------------------------------------
# metrics.py — map_information_content
# ---------------------------------------------------------------------------

_EXPECTED_METRIC_KEYS = {
    "information_index",
    "gradient_rms",
    "correlation_length_px",
    "correlation_length_m",
    "localization_bound_px",
    "localization_bound_m",
    "spatial_diversity_index",
    "localization_index",
    "anisotropy_index",
    "major_axis_deg",
}


def test_map_info_content_keys():
    field = _small_field()
    result = map_information_content(field, dx=30.0, sigma_meas=1.0)
    assert _EXPECTED_METRIC_KEYS == set(result.keys())


def test_map_info_content_values_finite():
    field = _small_field()
    result = map_information_content(field, dx=30.0, sigma_meas=1.0)
    for key, val in result.items():
        if key not in ("localization_bound_px", "localization_bound_m"):
            assert math.isfinite(val), f"{key} = {val} is not finite"


def test_map_info_content_flat_field():
    flat = np.zeros((64, 64))
    result = map_information_content(flat, dx=30.0, sigma_meas=1.0)
    assert result["information_index"] == pytest.approx(0.0, abs=1e-9)
    assert result["localization_index"] == pytest.approx(0.0, abs=1e-9)
    assert result["gradient_rms"] == pytest.approx(0.0, abs=1e-9)


def test_map_info_content_nonzero_for_spectral_field():
    field = _small_field()
    result = map_information_content(field, dx=30.0, sigma_meas=1.0)
    assert result["information_index"] > 0.0
    assert result["gradient_rms"] > 0.0
    assert result["localization_index"] > 0.0


# ---------------------------------------------------------------------------
# trajectory.py — new patterns
# ---------------------------------------------------------------------------

def test_straight_trajectory_heading_north():
    pos, times = straight_trajectory(D=1000.0, speed=5.0, heading_deg=0.0, dt=1.0)
    # Heading north: east ≈ 0, north > 0
    assert np.allclose(pos[:, 0], 0.0, atol=1e-9)
    assert pos[-1, 1] == pytest.approx(1000.0, rel=0.01)


def test_straight_trajectory_heading_east():
    pos, times = straight_trajectory(D=500.0, speed=10.0, heading_deg=90.0, dt=1.0)
    # Heading east: north ≈ 0, east > 0
    assert np.allclose(pos[:, 1], 0.0, atol=1e-9)
    assert pos[-1, 0] == pytest.approx(500.0, rel=0.01)


def test_straight_trajectory_total_distance():
    D = 800.0
    pos, _ = straight_trajectory(D=D, speed=4.0, heading_deg=45.0, dt=1.0)
    dist = float(np.linalg.norm(pos[-1]))
    assert abs(dist - D) / D < 0.01


def test_lawnmower_bounding_box():
    W, H = 1000.0, 800.0
    pos, _ = lawnmower_trajectory(width=W, height=H, lane_spacing=100.0, speed=5.0)
    assert pos[:, 0].min() >= -W / 2 - 1.0
    assert pos[:, 0].max() <= W / 2 + 1.0
    assert pos[:, 1].min() >= -H / 2 - 1.0
    assert pos[:, 1].max() <= H / 2 + 1.0


def test_lawnmower_shape():
    pos, times = lawnmower_trajectory(1000.0, 500.0, 100.0, 5.0, dt=1.0)
    assert pos.shape[1] == 2
    assert len(times) == len(pos)


def test_spiral_max_radius():
    R_max = 800.0
    pos, _ = spiral_trajectory(R_max=R_max, n_turns=3, speed=5.0, dt=1.0)
    assert float(np.max(np.linalg.norm(pos, axis=1))) <= R_max * 1.05


def test_spiral_starts_at_origin():
    pos, _ = spiral_trajectory(800.0, 2, 5.0, dt=1.0)
    assert np.allclose(pos[0], [0.0, 0.0], atol=1e-6)


def test_random_walk_total_distance():
    D_total = 500.0
    pos, _ = random_walk_trajectory(D_total=D_total, step_scale=50.0, speed=5.0, dt=1.0, seed=7)
    diffs = np.diff(pos, axis=0)
    path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
    assert abs(path_len - D_total) / D_total < 0.02


def test_figure8_returns_to_origin():
    A, speed, dt = 300.0, 5.0, 1.0
    pos, _ = figure8_trajectory(A=A, speed=speed, dt=dt)
    # Last point should be close to (0, 0)
    assert float(np.linalg.norm(pos[-1])) < speed * dt * 3


def test_figure8_shape():
    pos, times = figure8_trajectory(A=500.0, speed=5.0, dt=1.0)
    assert pos.shape[1] == 2
    assert len(times) == len(pos)


# ---------------------------------------------------------------------------
# features.py
# ---------------------------------------------------------------------------

_EXPECTED_TRAJ_FEAT_KEYS = {
    "mean_speed_m_s", "total_distance_m", "trajectory_duration_s",
    "heading_variance_rad2", "heading_change_count",
    "measurement_density_per_km", "effective_dof",
}

_EXPECTED_INTERACTION_KEYS = {
    "gradient_rms_along_path", "gradient_parallel_mean",
    "gradient_perpendicular_mean", "gradient_alignment_variance",
    "cumulative_fim_trace", "localization_bound_along_path_m", "fraction_oob",
    "along_track_info", "cross_track_info", "fim_min_eig", "fim_condition_number",
}


def test_trajectory_features_star():
    pos, times = _tiny_star()
    result = trajectory_features(pos, times)
    assert _EXPECTED_TRAJ_FEAT_KEYS == set(result.keys())
    assert result["total_distance_m"] > 0.0
    assert result["mean_speed_m_s"] > 0.0


def test_trajectory_features_effective_dof():
    pos, times = _tiny_star()
    result = trajectory_features(pos, times, correlation_length_m=100.0)
    assert math.isfinite(result["effective_dof"])
    assert result["effective_dof"] > 0.0


def test_trajectory_map_features_keys():
    field = _small_field()
    pos, times = _tiny_star()
    result = trajectory_map_features(pos, times, field, dx=30.0, sigma_meas=1.0)
    assert _EXPECTED_INTERACTION_KEYS == set(result.keys())


def test_trajectory_map_features_finite():
    field = _small_field()
    pos, times = _tiny_star()
    result = trajectory_map_features(pos, times, field, dx=30.0, sigma_meas=1.0)
    for key, val in result.items():
        if key != "localization_bound_along_path_m":
            assert math.isfinite(val), f"{key} = {val}"


def test_cumulative_fim_positive():
    field = _small_field()
    pos, times = _tiny_star()
    result = trajectory_map_features(pos, times, field, dx=30.0, sigma_meas=1.0)
    assert result["cumulative_fim_trace"] > 0.0


def test_fraction_oob_zero_for_star_inside_field():
    """Star trajectory with D=500m at dx=30 stays inside a 64×64 field
    (half-width = 64*30/2 = 960 m > 500 m)."""
    field = _small_field()
    pos, times = _tiny_star(D=500.0)
    result = trajectory_map_features(pos, times, field, dx=30.0, sigma_meas=1.0)
    assert result["fraction_oob"] == pytest.approx(0.0, abs=1e-9)


def test_extract_all_features_count_and_dx():
    field = _small_field()
    pos, times = _tiny_star()
    result = extract_all_features(pos, times, field, dx=30.0, sigma_meas=1.0)
    assert len(result) >= 20
    assert result["dx_m"] == pytest.approx(30.0)


def test_extract_all_features_all_finite():
    field = _small_field()
    pos, times = _tiny_star()
    result = extract_all_features(pos, times, field, dx=30.0, sigma_meas=1.0)
    non_finite_allowed = {"localization_bound_along_path_m", "localization_bound_px",
                          "localization_bound_m", "effective_dof"}
    for key, val in result.items():
        if key not in non_finite_allowed:
            assert math.isfinite(val), f"{key} = {val}"


def test_all_trajectories_compatible_with_pcrb():
    """All 6 patterns can be passed to pcrb_trajectory on a 128×128 field."""
    np.random.seed(0)
    field = generate_field_spectral((128, 128), beta=2.0, correlation_length=8.0)
    dx = 30.0
    P_init = np.eye(2) * 500.0 ** 2
    Q = np.eye(2) * 1.0
    sigma_meas = 1.0

    patterns = [
        star_trajectory(D=400.0, speed=5.0, dt=10.0),
        straight_trajectory(D=800.0, speed=5.0, heading_deg=30.0, dt=10.0),
        lawnmower_trajectory(800.0, 600.0, 150.0, 5.0, dt=10.0),
        spiral_trajectory(500.0, 2, 5.0, dt=10.0),
        random_walk_trajectory(800.0, 80.0, 5.0, dt=10.0, seed=0),
        figure8_trajectory(300.0, 5.0, dt=10.0),
    ]
    for pos, times in patterns:
        P_traj = pcrb_trajectory(pos, field, dx, sigma_meas, P_init, Q)
        assert P_traj.shape == (len(pos), 2, 2)


# ---------------------------------------------------------------------------
# PF accuracy metrics (issue #11)
# ---------------------------------------------------------------------------

def _linear_gaussian_case():
    """Planar field h = a*x + b*y: the PCRB equals the Kalman MSE exactly."""
    n, dx = 401, 10.0
    c = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(c, c)
    field = 0.01 * X + 0.004 * Y            # field units; gradient constant
    t = np.arange(200.0)
    pos = np.stack([5.0 * t - 500.0, np.zeros_like(t)], axis=1)
    P0 = np.eye(2) * 30.0 ** 2
    Q = np.eye(2) * 0.5 ** 2
    return pos, t, field, dx, 0.5, P0, Q


def test_pf_error_trajectory_is_estimate_minus_truth():
    pos, t, field, dx, sm, P0, Q = _linear_gaussian_case()
    r = particle_filter(pos, t, field, dx, sm, P0, Q, n_particles=300, seed=1)
    np.testing.assert_allclose(r["error_trajectory"], r["mean_trajectory"] - pos)
    # Prior is no longer centred on truth.
    assert np.linalg.norm(r["error_trajectory"][0]) > 0.0


def test_pf_mse_not_below_pcrb_linear_gaussian():
    """Empirical MSE over MC runs must not beat the PCRB (within MC tolerance)."""
    from geo_fixability.filtering import run_pf_mc
    pos, t, field, dx, sm, P0, Q = _linear_gaussian_case()
    P_pcrb = pcrb_trajectory(pos, field, dx, sm, P0, Q)
    mc = run_pf_mc(pos, t, field, dx, sm, P0, Q, n_mc=60, n_particles=1000,
                   base_seed=7, convergence_radius_m=50.0)
    ratio = np.trace(mc["mse_trajectory"][-1]) / np.trace(P_pcrb[-1])
    assert ratio > 0.6, ratio      # chi-square MC noise with 60 runs
    assert ratio < 2.0, ratio      # PF should be near-efficient here
    assert 0.0 <= mc["convergence_rate"] <= 1.0
    assert np.isfinite(mc["nees_final_mean"])
    np.testing.assert_allclose(mc["mse_trajectory"][0], P0)


# ---------------------------------------------------------------------------
# 4-state INS error model (issue #43)
# ---------------------------------------------------------------------------

def test_ins4_unaided_pcrb_matches_calibrated_drift():
    """With no map information the 4-state bound must reproduce the calibrated drift."""
    from geo_fixability.trajectory import calibrate_sigma_a, ins_error_model
    rate, T = 0.1388, 3600.0
    sigma_a, Q2 = calibrate_sigma_a(rate, eval_time=T, n_mc=100)
    F, Q4 = ins_error_model(sigma_a, 1.0)
    field = np.zeros((64, 64))
    pos = np.zeros((int(T) + 1, 2))
    P0 = np.eye(2) * 1e-6
    P4 = pcrb_trajectory(pos, field, 10.0, 0.1, P0, Q4, F=F)
    P2 = pcrb_trajectory(pos, field, 10.0, 0.1, P0, Q2)
    drift4 = math.sqrt(np.trace(P4[-1]))
    drift2 = math.sqrt(np.trace(P2[-1]))
    assert abs(drift4 - rate * T) / (rate * T) < 0.1, drift4
    assert drift2 < 0.01 * rate * T   # the legacy fixed-Q model barely drifts


def test_ins4_pf_mse_near_pcrb_linear_gaussian():
    from geo_fixability.filtering import run_pf_mc
    from geo_fixability.trajectory import ins_error_model
    pos, t, field, dx, sm, P0, _ = _linear_gaussian_case()
    F, Q4 = ins_error_model(0.02, 1.0)
    P_pcrb = pcrb_trajectory(pos, field, dx, sm, P0, Q4, F=F)
    mc = run_pf_mc(pos, t, field, dx, sm, P0, Q4, n_mc=60, n_particles=2000,
                   base_seed=11, F=F)
    ratio = np.trace(mc["mse_trajectory"][-1]) / np.trace(P_pcrb[-1])
    assert 0.6 < ratio < 2.0, ratio


def test_sigma_a_closed_form_matches_calibration():
    from geo_fixability.trajectory import calibrate_sigma_a, sigma_a_for_drift
    for rate in (0.0278, 0.2778):
        s_mc, _ = calibrate_sigma_a(rate, eval_time=3600.0, n_mc=200)
        s_cf, _ = sigma_a_for_drift(rate, eval_time=3600.0)
        assert abs(s_mc - s_cf) / s_cf < 0.1


# ---------------------------------------------------------------------------
# 3DOF vehicle and trajectory families (issue #30)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["star", "lawnmower", "transect", "random_waypoints", "figure8", "dubins"])
def test_vehicle_families_length_and_turn_rate(family):
    from geo_fixability.vehicle import TrajectorySpec, generate
    spec = TrajectorySpec(family=family, speed=5.0, path_length=6000.0, omega_max_deg_s=6.0, seed=3)
    pos, hdg, t = generate(spec)
    assert len(pos) == len(hdg) == len(t) == 1201
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    assert np.all(steps <= 5.0 + 1e-6)
    assert abs(steps.sum() - 6000.0) / 6000.0 < 0.02
    dpsi = np.abs((np.diff(hdg) + np.pi) % (2 * np.pi) - np.pi)
    assert dpsi.max() <= math.radians(6.0) + 1e-9


def test_dubins_straight_case():
    from geo_fixability.vehicle import dubins_path
    word, segs = dubins_path((0, 0, 0), (100, 0, 0), rho=10.0)
    assert abs(sum(segs) * 10.0 - 100.0) < 1e-6


def test_star_with_fast_turns_matches_legacy_extent():
    from geo_fixability.vehicle import TrajectorySpec, generate
    pos, _, _ = generate(TrajectorySpec("star", speed=5.0, path_length=16000.0, omega_max_deg_s=90.0))
    r = np.linalg.norm(pos, axis=1)
    assert 950.0 < r.max() < 1010.0   # overshoot bounded by the turn radius


def test_interpolant_gradient_batch_matches_scalar():
    from geo_fixability.navigation import interpolant_gradient, interpolant_gradient_batch

    rng = np.random.default_rng(3)
    field = rng.standard_normal((40, 50))
    dx = 7.0
    px = rng.uniform(-24 * dx, 24 * dx, 200)
    py = rng.uniform(-19 * dx, 19 * dx, 200)
    gx, gy, oob = interpolant_gradient_batch(field, px, py, dx)
    assert not oob.any()
    ref = np.array([interpolant_gradient(field, a, b, dx) for a, b in zip(px, py)])
    np.testing.assert_allclose(gx, ref[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(gy, ref[:, 1], rtol=0, atol=1e-12)
    gx, gy, oob = interpolant_gradient_batch(field, np.array([1e6]), np.array([0.0]), dx)
    assert oob[0] and gx[0] == 0.0 and gy[0] == 0.0


def test_build_scenario_matches_run_scenario():
    from geo_fixability.pipeline import ScenarioParams, build_scenario, run_scenario

    p = ScenarioParams(sigma_init=50.0, speed=5.0, duration=300.0, ins_drift_rate=0.05, sigma_meas=0.1,
                       beta=2.0, correlation_length=300.0, dx=30.0, map_seed=7, noise_seed=8,
                       vehicle_model="3dof", trajectory_type="lawnmower")
    g = build_scenario(p)
    row = run_scenario(p)
    assert row["status"] == "ok"
    assert row["map_npix"] == g.map_npix and row["trajectory_type"] == g.trajectory_type
    assert g.field.shape == (g.map_npix, g.map_npix)
    assert abs(row["total_distance"] - np.linalg.norm(np.diff(g.positions, axis=0), axis=1).sum()) < 1e-6


def test_anisotropic_field_orientation_and_scale():
    from geo_fixability.metrics import map_base_metrics
    from geo_fixability.pipeline import _get_field

    iso = _get_field(5, 512, 2.0, 20.0)
    assert map_base_metrics(iso)["anisotropy_index"] < 0.1
    for angle in (0.0, 30.0, 120.0):
        f = _get_field(5, 512, 2.0, 20.0, 4.0, angle)
        b = map_base_metrics(f)
        assert abs(f.mean()) < 1e-9 and abs(f.std() - 1.0) < 1e-9
        assert b["anisotropy_index"] > 0.6
        assert min(abs(b["major_axis_deg"] - angle), 180 - abs(b["major_axis_deg"] - angle)) < 5.0


def test_path_geometry_features_simple_cases():
    from geo_fixability.features import path_geometry_features

    line = np.column_stack([np.linspace(0, 1000, 200), np.zeros(200)])
    g = path_geometry_features(line, 100.0)
    assert g["revisit_fraction"] == 0.0 and g["self_crossing_count"] == 0.0
    t = np.linspace(0, 4 * np.pi, 400)                     # two laps of a circle
    circle = 500 * np.column_stack([np.cos(t), np.sin(t)])
    g = path_geometry_features(circle, 100.0)
    assert 0.4 < g["revisit_fraction"] < 0.6
    t = np.linspace(0, 2 * np.pi, 400)                     # one figure-eight: one crossing
    eight = 500 * np.column_stack([np.sin(t), np.sin(t) * np.cos(t)])
    assert path_geometry_features(eight, 100.0)["self_crossing_count"] == 1.0


def test_fim_condition_number_straight_path_on_ridge_map():
    from geo_fixability.features import trajectory_map_features

    n, dx = 256, 10.0
    jj, _ = np.meshgrid(np.arange(n), np.arange(n))
    field = np.sin(2 * np.pi * jj / 40.0)                  # varies east only: gradient always east
    pos = np.column_stack([np.linspace(-500, 500, 100), np.linspace(-200, 200, 100)])
    f = trajectory_map_features(pos, np.arange(100.0), field, dx, 0.1)
    assert f["fim_condition_number"] >= 1e10 and f["fim_min_eig"] < 1e-9 * f["cumulative_fim_trace"]
    np.testing.assert_allclose(f["along_track_info"] + f["cross_track_info"],
                               f["cumulative_fim_trace"] * 99 / 100, rtol=0.05)


def test_v2_design_unchanged_by_anisotropy_support():
    from geo_fixability.design import _cell_seed

    assert _cell_seed(2.0, 300.0, 25.0, 1, 2027) == _cell_seed(2.0, 300.0, 25.0, 1, 2027, ())
    assert _cell_seed(2.0, 300.0, 25.0, 1, 2027) != _cell_seed(2.0, 300.0, 25.0, 1, 2027, (4.0, 30.0))
