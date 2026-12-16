"""Classic suitability metrics and the closed-form bound approximation (#19, #20)."""

import numpy as np
import pytest

from geo_fixability.baselines import CEP_FACTOR, SUITABILITY_ORIENTATION, closed_form_cep, suitability_metrics, with_noise
from geo_fixability.mapping import generate_field_spectral
from geo_fixability.navigation import navigation_improvement, pcrb_trajectory
from geo_fixability.trajectory import ins_error_model


def test_suitability_white_noise_vs_smooth():
    rng = np.random.default_rng(0)
    white = rng.normal(size=(256, 256))
    np.random.seed(0)
    smooth = generate_field_spectral((256, 256), beta=3.5, correlation_length=40.0)
    w, s = suitability_metrics(white, 10.0), suitability_metrics(smooth, 10.0)
    assert set(w) == set(SUITABILITY_ORIENTATION)
    assert w["field_std"] == pytest.approx(1.0, abs=0.02)
    assert w["lag1_correlation"] == pytest.approx(0.0, abs=0.02)
    assert w["roughness"] == pytest.approx(2 / np.sqrt(np.pi), abs=0.02)   # E|N(0, 2)|
    assert s["lag1_correlation"] > 0.95
    assert s["roughness"] < 0.2 * w["roughness"]
    assert s["gradient_rms_m"] < w["gradient_rms_m"]


def test_suitability_scales_with_dx_and_amplitude():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(64, 64))
    a, b = suitability_metrics(f, 10.0), suitability_metrics(3.0 * f, 20.0)
    assert b["field_std"] == pytest.approx(3 * a["field_std"])
    assert b["roughness"] == pytest.approx(3 * a["roughness"])
    assert b["gradient_rms_m"] == pytest.approx(1.5 * a["gradient_rms_m"])
    for k in ("entropy", "lag1_correlation", "roughness_ratio"):        # scale-free
        assert b[k] == pytest.approx(a[k])
    assert with_noise(a, 0.5)["std_snr"] == pytest.approx(2 * a["field_std"])


def test_suitability_flat_field():
    m = suitability_metrics(np.full((32, 32), 4.0), 5.0)
    assert m["field_std"] == 0.0 and m["roughness"] == 0.0 and m["entropy"] == 1.0


def test_closed_form_limits():
    # No map information: the unaided INS growth.
    c = closed_form_cep(100.0, 1e12, 1000.0, 0.01)
    assert c["cep"] == pytest.approx(CEP_FACTOR * np.sqrt(100.0**2 + 0.01**2 * 1000.0**3 / 3))
    # No process noise: information accumulates as 1/sigma0^2 + T / (2 b^2).
    c = closed_form_cep(100.0, 20.0, 400.0, 0.0)
    assert c["cep"] == pytest.approx(CEP_FACTOR * np.sqrt(1 / (1 / 100.0**2 + 400.0 / (2 * 20.0**2))))
    # Monotone in each argument.
    base = closed_form_cep(100.0, 20.0, 400.0, 0.005)["cep"]
    assert closed_form_cep(100.0, 40.0, 400.0, 0.005)["cep"] > base
    assert closed_form_cep(100.0, 20.0, 400.0, 0.02)["cep"] > base
    assert closed_form_cep(10.0, 20.0, 400.0, 0.005)["cep"] <= base


@pytest.mark.parametrize("sigma_a", [0.002, 0.02])
def test_closed_form_tracks_pcrb_on_isotropic_map(sigma_a):
    """On a rough map with a long, turning path the approximation is within 2x of the bound."""
    dx, sigma_meas = 10.0, 0.05
    np.random.seed(5)
    field = generate_field_spectral((1024, 1024), beta=1.3, correlation_length=10.0)
    t = np.arange(0.0, 1500.0)
    pos = np.column_stack([3000 * np.sin(t / 150.0), 3000 * np.sin(t / 95.0 + 1.0)])
    F, Q = ins_error_model(sigma_a, 1.0)
    P = pcrb_trajectory(pos, field, dx, sigma_meas, np.eye(2) * 200.0**2, Q, F=F)
    cep_pcrb = navigation_improvement(P)["cep_final_m"]
    gy, gx = np.gradient(field)
    b = sigma_meas / (np.sqrt(np.mean(gx**2 + gy**2)) / dx)
    cep_cf = float(closed_form_cep(200.0, b, t[-1], sigma_a)["cep"])
    assert 0.5 < cep_cf / cep_pcrb < 2.0
