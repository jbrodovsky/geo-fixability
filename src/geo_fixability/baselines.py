"""
Non-ML baselines for fixability prediction.

* :func:`suitability_metrics` - the classic map statistics used to pick
  matching areas in terrain, gravity and geomagnetic matching navigation
  (standard deviation, roughness, slope statistics, information entropy,
  adjacent-sample correlation).
* :func:`closed_form_cep` - a zero-parameter physical approximation of the
  PCRB final CEP from the per-measurement bound and the INS noise density.

Both are evaluated against the learned surrogate as ordinal predictors.
"""

from __future__ import annotations

import math

import numpy as np

CEP_FACTOR = math.sqrt(2.0 * math.log(2.0))  # CEP / per-axis sigma, 2-D isotropic Gaussian

# Sign that makes "larger value = better fix (lower CEP)" for each metric, so
# they can be compared as rank predictors with one convention.
SUITABILITY_ORIENTATION: dict[str, int] = {
    "field_std": +1,
    "roughness": +1,
    "slope_std": +1,
    "gradient_rms_m": +1,
    "entropy": -1,
    "lag1_correlation": -1,
    "roughness_ratio": +1,
}


def suitability_metrics(field: np.ndarray, dx: float) -> dict[str, float]:
    """
    Classic matching-suitability statistics of a map.

    Parameters
    ----------
    field : ndarray, shape (ny, nx)
        Scalar field [field units]. Need not be normalized.
    dx : float
        Pixel size [m/pixel], > 0.

    Returns
    -------
    dict with keys:

    ``field_std`` : float
        Standard deviation of the field [field units]. Equal to 1 for the
        normalized synthetic maps, so it only carries information relative to
        the sensor noise (see :func:`with_noise`).
    ``roughness`` : float
        Mean absolute difference between adjacent samples, averaged over the
        two axes [field units]. Per pixel, as conventionally defined.
    ``slope_std`` : float
        Standard deviation of the gradient magnitude [field units/m].
    ``gradient_rms_m`` : float
        RMS gradient magnitude [field units/m].
    ``entropy`` : float in [0, 1]
        Normalized information entropy ``-sum(p log p) / log(N)`` with
        ``p = |h - mean| / sum|h - mean|``. Close to 1 for a featureless map
        and lower when a few samples carry most of the relief, so smaller is
        better for matching.
    ``lag1_correlation`` : float in [-1, 1]
        Correlation coefficient between adjacent samples, averaged over the
        two axes. Smaller means more distinct neighbouring samples.
    ``roughness_ratio`` : float
        ``roughness / field_std``: relief at the sample scale relative to the
        total relief [1/pixel].
    """
    f = np.asarray(field, dtype=float)
    dev = f - f.mean()
    std = float(dev.std())

    d_col = np.diff(f, axis=1)
    d_row = np.diff(f, axis=0)
    roughness = 0.5 * (float(np.mean(np.abs(d_col))) + float(np.mean(np.abs(d_row))))

    g_row, g_col = np.gradient(f)
    slope = np.hypot(g_row, g_col) / dx
    slope_std = float(slope.std())
    gradient_rms = float(np.sqrt(np.mean(slope ** 2)))

    a = np.abs(dev)
    total = float(a.sum())
    if total > 0.0:
        p = a[a > 0] / total
        entropy = float(-np.sum(p * np.log(p)) / math.log(f.size))
    else:
        entropy = 1.0

    if std > 0.0:
        r_col = float(np.mean(dev[:, :-1] * dev[:, 1:]) / std ** 2)
        r_row = float(np.mean(dev[:-1, :] * dev[1:, :]) / std ** 2)
        lag1 = 0.5 * (r_col + r_row)
        ratio = roughness / std
    else:
        lag1, ratio = 1.0, 0.0

    return {
        "field_std": std,
        "roughness": roughness,
        "slope_std": slope_std,
        "gradient_rms_m": gradient_rms,
        "entropy": entropy,
        "lag1_correlation": lag1,
        "roughness_ratio": ratio,
    }


def with_noise(metrics: dict[str, float], sigma_meas: float) -> dict[str, float]:
    """
    Signal-to-noise versions of the amplitude metrics.

    Parameters
    ----------
    metrics : dict
        Output of :func:`suitability_metrics`.
    sigma_meas : float
        Measurement noise standard deviation [field units], > 0.

    Returns
    -------
    dict with ``std_snr`` and ``roughness_snr`` [-] and ``slope_snr`` [1/m]
    (each metric divided by ``sigma_meas``). Larger is better.
    """
    return {
        "std_snr": metrics["field_std"] / sigma_meas,
        "roughness_snr": metrics["roughness"] / sigma_meas,
        "slope_snr": metrics["gradient_rms_m"] / sigma_meas,
    }


def closed_form_cep(
    sigma_init: np.ndarray | float,
    localization_bound_m: np.ndarray | float,
    duration: np.ndarray | float,
    sigma_a: np.ndarray | float,
    dt: np.ndarray | float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Zero-parameter approximation of the PCRB final CEP.

    Model, per axis, in continuous time. Scalar measurements arrive every
    ``dt`` with gradient ``g`` and noise ``sigma_meas``; for an isotropic map
    ``E[g g^T] = (g_rms^2 / 2) I``, so each axis gains position information at
    the rate ``r = 1 / (2 b^2 dt)`` [1/(m^2 s)], where
    ``b = sigma_meas / g_rms`` is the single-measurement bound. The INS error
    is a velocity error driven by white noise of density ``q = sigma_a^2``
    integrated into position.

    * Static term (no process noise): ``P_s = 1 / (1/sigma0^2 + r T)``.
    * Steady state of the position/velocity Kalman-Bucy filter with position
      measurements of density ``1/r``: ``P_ss = sqrt(2) q^(1/4) r^(-3/4)``.
    * Aided variance ``P_a = P_s + P_ss``; unaided variance
      ``P_u = sigma0^2 + q T^3 / 3``; the estimate is ``min(P_a, P_u)``.

    Parameters
    ----------
    sigma_init : float or ndarray
        Initial per-axis position standard deviation [m].
    localization_bound_m : float or ndarray
        ``b = sigma_meas / g_rms`` [m] (``map_information_content``).
    duration : float or ndarray
        Trajectory duration ``T`` [s].
    sigma_a : float or ndarray
        INS acceleration noise density [m/s^(3/2)].
    dt : float or ndarray
        Measurement interval [s].

    Returns
    -------
    dict of ndarrays [m]: ``cep`` (the estimate), ``cep_static``,
    ``cep_steady`` and ``cep_unaided`` (CEP of each term alone).

    Notes
    -----
    The approximation ignores how the path samples the map: it assumes the
    gradient directions seen along the path are isotropic, which needs a path
    much longer than the map correlation length.
    """
    s0 = np.asarray(sigma_init, dtype=float)
    b = np.asarray(localization_bound_m, dtype=float)
    T = np.asarray(duration, dtype=float)
    q = np.asarray(sigma_a, dtype=float) ** 2
    r = 1.0 / (2.0 * b ** 2 * np.asarray(dt, dtype=float))

    p_static = 1.0 / (1.0 / s0 ** 2 + r * T)
    p_steady = math.sqrt(2.0) * q ** 0.25 * r ** -0.75
    p_unaided = s0 ** 2 + q * T ** 3 / 3.0
    p = np.minimum(p_static + p_steady, p_unaided)
    return {
        "cep": CEP_FACTOR * np.sqrt(p),
        "cep_static": CEP_FACTOR * np.sqrt(p_static),
        "cep_steady": CEP_FACTOR * np.sqrt(p_steady),
        "cep_unaided": CEP_FACTOR * np.sqrt(p_unaided),
    }
