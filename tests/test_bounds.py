"""Static map-matching bounds (#29)."""

import numpy as np
import pytest

from geo_fixability.bounds import static_bcrb, static_grid_mmse, ziv_zakai_bound
from geo_fixability.mapping import generate_field_spectral

DX = 20.0


def _plane(n=512, slope=1e-3):
    jj, _ = np.meshgrid(np.arange(n), np.arange(n))
    return slope * DX * (jj - n / 2.0)            # field = slope * east [m]


def test_zzb_equals_prior_without_information():
    flat = np.zeros((256, 256))
    pos = np.column_stack([np.linspace(-200, 200, 20), np.zeros(20)])
    z = ziv_zakai_bound(flat, DX, pos, 0.1, sigma_init=50.0, n_x=4000, n_h=96)
    np.testing.assert_allclose(z["var_axes"], 50.0 ** 2, rtol=0.05)


@pytest.mark.parametrize("sigma_meas", [0.05, 0.5])
def test_linear_gaussian_all_three_agree(sigma_meas):
    """On a plane the problem is linear-Gaussian along east: bounds and exact MMSE coincide."""
    slope, s0, n = 1e-3, 100.0, 25
    field = _plane(slope=slope)
    pos = np.column_stack([np.linspace(-300, 300, n), np.zeros(n)])
    post = 1.0 / (1.0 / s0 ** 2 + n * slope ** 2 / sigma_meas ** 2)
    b = static_bcrb(field, DX, pos, sigma_meas, s0, dim=1)
    z = ziv_zakai_bound(field, DX, pos, sigma_meas, s0, dim=1, n_x=2000, n_h=96)
    g = static_grid_mmse(field, DX, pos, sigma_meas, s0, spacing=np.sqrt(post) / 4, dim=1, n_trials=3000)
    np.testing.assert_allclose(b["var_axes"][0], post, rtol=1e-6)
    np.testing.assert_allclose(z["var_axes"][0], post, rtol=0.06)
    np.testing.assert_allclose(g["var_axes"][0], post, rtol=0.08)


def test_zzb_detects_ambiguity_on_periodic_map():
    """A periodic map has look-alike offsets: exact MMSE >> BCRB, and the ZZB sits between them."""
    n, period = 1024, 400.0
    jj, _ = np.meshgrid(np.arange(n), np.arange(n))
    field = np.sin(2 * np.pi * DX * jj / period)
    pos = np.column_stack([np.linspace(-100, 100, 12), np.zeros(12)])
    s0, sm = 600.0, 0.2
    b = static_bcrb(field, DX, pos, sm, s0, dim=1)
    z = ziv_zakai_bound(field, DX, pos, sm, s0, dim=1, n_x=1000, n_h=128)
    g = static_grid_mmse(field, DX, pos, sm, s0, spacing=2.0, dim=1, n_trials=1500)
    assert g["var_axes"][0] > 50 * b["var_axes"][0]
    assert z["var_axes"][0] > 10 * b["var_axes"][0]
    assert z["var_axes"][0] < 1.15 * g["var_axes"][0]          # still a lower bound (MC tolerance)


def test_two_dimensional_bound_ordering():
    np.random.seed(4)
    field = generate_field_spectral((512, 512), beta=2.5, correlation_length=15.0)
    t = np.linspace(0, 1, 30)
    pos = np.column_stack([600 * t - 300, 200 * np.sin(4 * t)])
    s0, sm = 150.0, 0.3
    b = static_bcrb(field, DX, pos, sm, s0)
    z = ziv_zakai_bound(field, DX, pos, sm, s0, n_x=400)
    g = static_grid_mmse(field, DX, pos, sm, s0, spacing=b["rms_m"] / 4, n_trials=300)
    assert z["cep_m"] < 1.2 * g["cep_m"]
    assert g["cep_m"] < 1.1774 * s0 * 1.05
    assert np.isfinite(b["cep_m"]) and b["cep_m"] > 0


def test_off_axis_test_offsets_never_loosen_the_bound():
    np.random.seed(4)
    field = generate_field_spectral((512, 512), beta=2.5, correlation_length=15.0)
    t = np.linspace(0, 1, 20)
    pos = np.column_stack([300 * t - 150, np.zeros(20)])
    a = ziv_zakai_bound(field, DX, pos, 0.3, 400.0, n_x=200, n_h=32)
    b = ziv_zakai_bound(field, DX, pos, 0.3, 400.0, n_x=200, n_h=32, n_perp=5)
    assert np.all(b["var_axes"] >= a["var_axes"] - 1e-9)


def test_grid_posterior_peaks_at_truth_for_long_path():
    from geo_fixability.bounds import static_grid_posterior

    rng = np.random.default_rng(3)
    field = rng.standard_normal((128, 128))
    pos = np.column_stack([np.linspace(-300, 300, 40), np.linspace(-200, 250, 40)])
    truth = np.array([40.0, -60.0])
    p = static_grid_posterior(field, 10.0, pos, 0.05, 100.0, spacing=2.0, truth=truth, seed=1)
    assert p["posterior"].sum() == pytest.approx(1.0)
    assert np.linalg.norm(p["mean"] - truth) < 3.0


def test_envelope_threshold_and_scaling_classes():
    import pandas as pd

    from geo_fixability.scripts.analyze_ambiguity import add_ratios, classify_scaling, fit_threshold

    rng = np.random.default_rng(0)
    n = 2000
    ratio = 10 ** rng.uniform(0, 3, n)                     # path / sigma0
    good = ratio >= 30
    df = pd.DataFrame({
        "status": "ok", "map_seed": rng.integers(0, 50, n), "sigma_init": 100.0,
        "correlation_length_m": 1000.0, "total_distance": 100.0 * ratio,
        "initial_cep_m": 100.0, "final_cep_m": 10.0,
        "pf_cep_empirical_final_m": np.where(good, 10.0, 500.0),
        "pf_convergence_rate": np.where(good, 1.0, 0.2),
    })
    fit = fit_threshold(add_ratios(df), target=0.95)
    assert fit["threshold"] == 30
    assert fit["holds_inside"] == 1.0 and fit["holds_outside"] == 0.0

    def run(seed, n_p, conv, err, rep):
        return {"noise_seed": seed, "pf_n_particles": n_p, "pf_convergence_rate": conv,
                "pf_radial_error_final_m": ";".join([str(err)] * 5), "pf_reported_sigma_final_m": rep,
                "final_cep_m": 10.0, "initial_cep_m": 100.0, "band": "[0.3, 1)", "sigma_init": 100.0,
                "sigma_meas": 0.1, "beta": 2.0, "dx": 10.0, "trajectory_type": "star",
                "correlation_length_m": 200.0, "total_distance": 1000.0}
    s = 10.0 * np.sqrt(2.0) / 1.1774                       # the PCRB's sqrt(trace P)
    runs = pd.DataFrame([
        run(1, 2000, 0.2, 900.0, 0.3 * s), run(1, 200000, 1.0, 10.0, s),           # needed particles
        run(2, 2000, 0.0, 300.0, 30 * s), run(2, 200000, 0.0, 300.0, 30 * s),      # honestly broad
        run(3, 2000, 0.0, 5000.0, 0.2 * s), run(3, 200000, 0.0, 5000.0, 0.2 * s),  # wrong mode
    ])
    klass = classify_scaling(runs).set_index("noise_seed")["klass"]
    assert klass.to_dict() == {1: "converged", 2: "broad", 3: "overconfident"}
