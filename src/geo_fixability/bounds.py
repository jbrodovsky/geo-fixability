"""
Ambiguity-aware bounds for the static map-matching problem (#29).

The problem: a vehicle follows a path whose *shape* is known (perfect dead
reckoning) but whose position is offset by an unknown ``x`` with prior
``N(0, sigma_init^2 I)``. It reads the map at ``N`` points,

    z_k = m(p_k + x) + v_k,     v_k ~ N(0, sigma_meas^2).

This is the particle-filter scenario of :mod:`geo_fixability.filtering` with
the INS drift removed. Three quantities are provided:

* :func:`static_bcrb` - Bayesian Cramér-Rao bound (local, gradient based);
* :func:`ziv_zakai_bound` - extended Ziv-Zakai bound (Bell et al., 1997), which
  accounts for confusing the true offset with a distant look-alike;
* :func:`static_grid_mmse` - the exact minimum mean-square error, by brute
  force on a grid of offsets, as the reference both bounds are judged against.

With ``dim=1`` the offset is along east only (north is known).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from geo_fixability.baselines import CEP_FACTOR
from geo_fixability.filtering import _interp_batch
from geo_fixability.navigation import interpolant_gradient


def _profiles(field: np.ndarray, dx: float, positions: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Map values along the path for each offset.

    Parameters
    ----------
    field : ndarray, shape (ny, nx)
    dx : float
        Pixel size [m/pixel].
    positions : ndarray, shape (N, 2)
        Path [m].
    offsets : ndarray, shape (M, 2)
        Path offsets [m].

    Returns
    -------
    values : ndarray, shape (M, N)
        Map values [field units]; 0 where out of bounds.
    inside : ndarray of bool, shape (M,)
        True where the whole offset path lies inside the map.
    """
    px = (positions[None, :, 0] + offsets[:, None, 0]).ravel()
    py = (positions[None, :, 1] + offsets[:, None, 1]).ravel()
    vals, oob = _interp_batch(field, px, py, dx)
    shape = (len(offsets), len(positions))
    return vals.reshape(shape), ~oob.reshape(shape).any(axis=1)


def _log_prior_ratio(x: np.ndarray, delta: np.ndarray, sigma_init: float) -> np.ndarray:
    """``ln p(x) - ln p(x + delta)`` for the ``N(0, sigma_init^2 I)`` prior."""
    return (np.sum((x + delta) ** 2, axis=1) - np.sum(x ** 2, axis=1)) / (2.0 * sigma_init ** 2)


def _pmin(d: np.ndarray, log_ratio: np.ndarray) -> np.ndarray:
    """
    Minimum error probability of the binary test between two offsets.

    Parameters
    ----------
    d : ndarray
        Distance between the two noise-free measurement vectors, in units of
        ``sigma_meas``.
    log_ratio : ndarray
        ``ln(pi_0 / pi_1)`` of the two hypotheses' prior probabilities.
    """
    pi0 = 1.0 / (1.0 + np.exp(-log_ratio))
    pi1 = 1.0 - pi0
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(d > 0, log_ratio / d, 0.0)
        p = pi0 * ndtr(-(d / 2.0 + shift)) + pi1 * ndtr(-(d / 2.0 - shift))
    return np.where(d > 0, p, np.minimum(pi0, pi1))


def ziv_zakai_bound(
    field: np.ndarray,
    dx: float,
    positions: np.ndarray,
    sigma_meas: float,
    sigma_init: float,
    dim: int = 2,
    n_h: int = 64,
    n_x: int = 256,
    n_perp: int = 1,
    perp_max_factor: float = 3.0,
    h_min_factor: float = 1e-4,
    h_max_factor: float = 6.0,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """
    Extended Ziv-Zakai bound on the offset mean-square error.

    For a unit direction ``a`` the bound is (Bell, Steinberg, Ephraim and
    Van Trees, 1997, with the test offset taken along ``a``)

        a' R a >= 1/2 * int_0^inf h V{ int [p(x) + p(x + h a)] Pmin(x, x + h a) dx } dh,

    where ``Pmin`` is the minimum error probability of deciding between
    offsets ``x`` and ``x + h a`` and ``V`` is valley filling. ``Pmin`` is
    exact for Gaussian noise and depends on the map only through the distance
    between the two map profiles along the path. The inner integral is a Monte
    Carlo average with common random numbers across ``h``.

    An offset that takes the path outside the map is treated as perfectly
    distinguishable (a filter that reads the map knows where its edge is).

    Parameters
    ----------
    field : ndarray, shape (ny, nx)
        Map, origin at the centre [field units].
    dx : float
        Pixel size [m/pixel].
    positions : ndarray, shape (N, 2)
        Path at zero offset [m].
    sigma_meas : float
        Measurement noise std [field units].
    sigma_init : float
        Prior std of the offset per axis [m].
    dim : {1, 2}
        2: unknown east and north offset. 1: unknown east offset only.
    n_h : int
        Test separations ``h``, log-spaced from ``h_min_factor * sigma_init``
        to ``h_max_factor * sigma_init``.
    n_x : int
        Monte Carlo samples of the offset per separation.
    n_perp : int
        2-D only. Number of test offsets ``delta = h a + t a_perp`` tried per
        separation, ``t`` evenly spaced over ``+-perp_max_factor * sigma_init``
        (odd, so ``t = 0`` is included); the largest inner integral is kept.
        The bound holds for any ``delta`` with ``a' delta = h``, and a
        look-alike position need not lie along ``a``, so ``n_perp > 1``
        tightens the bound. 1 keeps the test offset along ``a``. Taking the
        maximum of Monte Carlo estimates biases the result up slightly.
    seed : int
        Seed of the Monte Carlo samples.

    Returns
    -------
    dict
        ``var_axes`` (ndarray, shape (dim,)): bound on the error variance per
        axis [m^2]; ``rms_m``: sqrt of their sum; ``cep_m``: CEP of an
        isotropic Gaussian with the mean per-axis variance (2-D only, else
        NaN); ``h_m`` and ``integrand`` (shape (dim, n_h)) for inspection.
    """
    if dim not in (1, 2):
        raise ValueError("dim must be 1 or 2")
    rng = np.random.default_rng(seed)
    z = np.zeros((n_x, 2))
    z[:, :dim] = rng.standard_normal((n_x, dim)) * sigma_init
    flip = rng.random(n_x) < 0.5
    h = np.geomspace(h_min_factor * sigma_init, h_max_factor * sigma_init, n_h)
    integrand = np.empty((dim, n_h))
    if dim == 1 or n_perp <= 1:
        perp = np.array([0.0])
    else:
        perp = np.linspace(-perp_max_factor * sigma_init, perp_max_factor * sigma_init, n_perp | 1)
    for a in range(dim):
        for i, hi in enumerate(h):
            best = 0.0
            for t in perp:
                delta = np.zeros(2)
                delta[a] = hi
                delta[1 - a] = t
                # x ~ 1/2 [p(x) + p(x + delta)]: draw z ~ p, use z or z - delta.
                x = np.where(flip[:, None], z - delta, z)
                m0, in0 = _profiles(field, dx, positions, x)
                m1, in1 = _profiles(field, dx, positions, x + delta)
                d = np.sqrt(np.sum((m0 - m1) ** 2, axis=1)) / sigma_meas
                pm = _pmin(d, _log_prior_ratio(x, delta, sigma_init))
                pm[~(in0 & in1)] = 0.0
                best = max(best, 2.0 * float(pm.mean()))
            integrand[a, i] = best
    filled = np.maximum.accumulate(integrand[:, ::-1], axis=1)[:, ::-1]      # valley filling
    # The integrand tends to 1 as h -> 0 (no test can separate identical offsets).
    hh = np.concatenate([[0.0], h])
    ff = np.concatenate([np.maximum(filled[:, :1], 1.0), filled], axis=1)
    var = 0.5 * np.trapezoid(hh * ff, hh, axis=1)
    return {
        "var_axes": var,
        "rms_m": float(np.sqrt(var.sum())),
        "cep_m": float(CEP_FACTOR * np.sqrt(var.mean())) if dim == 2 else float("nan"),
        "h_m": h,
        "integrand": filled,
    }


def static_bcrb(
    field: np.ndarray,
    dx: float,
    positions: np.ndarray,
    sigma_meas: float,
    sigma_init: float,
    dim: int = 2,
    n_x: int = 64,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """
    Bayesian Cramér-Rao bound on the offset: ``(I / sigma_init^2 + E_x[J(x)])^-1``.

    ``J(x)`` is the Fisher information of the path at offset ``x``, from the
    exact gradient of the interpolated map, averaged over ``n_x`` prior draws.
    Offsets that leave the map are skipped.

    Returns
    -------
    dict
        ``var_axes``, ``rms_m``, ``cep_m`` as in :func:`ziv_zakai_bound`.
    """
    rng = np.random.default_rng(seed)
    J = np.zeros((2, 2))
    used = 0
    for _ in range(n_x):
        x = np.zeros(2)
        x[:dim] = rng.standard_normal(dim) * sigma_init
        try:
            g = np.array([interpolant_gradient(field, px + x[0], py + x[1], dx) for px, py in positions])
        except ValueError:
            continue
        J += g.T @ g / sigma_meas ** 2
        used += 1
    if used == 0:
        raise ValueError("No prior draw keeps the path inside the map.")
    P = np.linalg.inv(np.eye(dim) / sigma_init ** 2 + J[:dim, :dim] / used)
    var = np.diag(P)
    return {
        "var_axes": var,
        "rms_m": float(np.sqrt(var.sum())),
        "cep_m": float(CEP_FACTOR * np.sqrt(var.mean())) if dim == 2 else float("nan"),
    }


def static_grid_mmse(
    field: np.ndarray,
    dx: float,
    positions: np.ndarray,
    sigma_meas: float,
    sigma_init: float,
    spacing: float,
    dim: int = 2,
    n_trials: int = 100,
    half_width_factor: float = 5.0,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """
    Exact minimum mean-square error of the offset, by a grid over offsets.

    Each trial draws a true offset from the prior and a noise realisation,
    evaluates the posterior on a regular grid of offsets and takes its mean
    (the MMSE estimate). The grid must resolve the posterior:
    ``spacing`` well under the local bound's standard deviation.

    Parameters
    ----------
    spacing : float
        Grid spacing [m].
    n_trials : int
        Monte Carlo trials.
    half_width_factor : float
        Grid half-width in units of ``sigma_init``.

    Returns
    -------
    dict
        ``errors`` (ndarray, shape (n_trials, dim)) [m]; ``var_axes``;
        ``rms_m``; ``cep_m`` (2-D) from the mean-square error;
        ``median_radial_m``; ``posterior_rms_m`` (mean reported posterior
        std, the estimator's own uncertainty); ``n_grid`` per axis.
    """
    rng = np.random.default_rng(seed)
    half = half_width_factor * sigma_init
    n = int(np.ceil(half / spacing))
    axis = np.arange(-n, n + 1) * spacing
    if dim == 2:
        gx, gy = np.meshgrid(axis, axis)
        offsets = np.column_stack([gx.ravel(), gy.ravel()])
    else:
        offsets = np.column_stack([axis, np.zeros_like(axis)])
    log_prior = -np.sum(offsets ** 2, axis=1) / (2.0 * sigma_init ** 2)

    N = len(positions)
    truth = np.zeros((n_trials, 2))
    truth[:, :dim] = rng.standard_normal((n_trials, dim)) * sigma_init
    m_true, inside_true = _profiles(field, dx, positions, truth)
    zs = m_true + rng.standard_normal((n_trials, N)) * sigma_meas
    # Map value at every grid offset for each path point, shape (N, n_offsets).
    grid_vals = np.empty((N, len(offsets)), dtype=np.float32)
    inside = np.ones(len(offsets), dtype=bool)
    for k in range(N):
        vals, oob = _interp_batch(field, positions[k, 0] + offsets[:, 0], positions[k, 1] + offsets[:, 1], dx)
        inside &= ~oob
        grid_vals[k] = vals
    est = np.empty((n_trials, 2))
    spread = np.empty(n_trials)
    r2 = np.sum(offsets ** 2, axis=1)
    for i in range(n_trials):                      # one trial at a time keeps memory at one grid
        logp = log_prior - np.sum((zs[i][:, None] - grid_vals) ** 2, axis=0, dtype=np.float64) / (2.0 * sigma_meas ** 2)
        logp[~inside] = -np.inf
        w = np.exp(logp - logp.max())
        w /= w.sum()
        est[i] = w @ offsets
        spread[i] = np.sqrt(max(float(w @ r2 - est[i] @ est[i]), 0.0))
    err = (est - truth)[inside_true][:, :dim]
    var = np.mean(err ** 2, axis=0)
    return {
        "errors": err,
        "var_axes": var,
        "rms_m": float(np.sqrt(var.sum())),
        "cep_m": float(CEP_FACTOR * np.sqrt(var.mean())) if dim == 2 else float("nan"),
        "median_radial_m": float(np.median(np.linalg.norm(err, axis=1))),
        "posterior_rms_m": float(np.mean(spread[inside_true])),
        "n_grid": len(axis),
    }


def static_grid_posterior(
    field: np.ndarray,
    dx: float,
    positions: np.ndarray,
    sigma_meas: float,
    sigma_init: float,
    spacing: float,
    truth: np.ndarray | None = None,
    half_width_factor: float = 4.0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    Exact posterior of the 2-D offset for one noise realisation, on a grid.

    Parameters
    ----------
    spacing : float
        Grid spacing [m].
    truth : ndarray, shape (2,), optional
        True offset [m]. Drawn from the prior when omitted.
    half_width_factor : float
        Grid half-width in units of ``sigma_init``.

    Returns
    -------
    dict
        ``axis`` (ndarray, shape (n,)) offsets along each axis [m];
        ``posterior`` (ndarray, shape (n, n), rows north, columns east)
        normalised to sum to one; ``truth`` (2,) [m]; ``mean`` (2,) the MMSE
        estimate [m].
    """
    rng = np.random.default_rng(seed)
    n = int(np.ceil(half_width_factor * sigma_init / spacing))
    axis = np.arange(-n, n + 1) * spacing
    gx, gy = np.meshgrid(axis, axis)
    offsets = np.column_stack([gx.ravel(), gy.ravel()])
    if truth is None:
        truth = rng.standard_normal(2) * sigma_init
    m_true, _ = _profiles(field, dx, positions, np.asarray(truth, dtype=float)[None, :])
    z = m_true[0] + rng.standard_normal(len(positions)) * sigma_meas
    logp = -np.sum(offsets ** 2, axis=1) / (2.0 * sigma_init ** 2)
    for k in range(len(positions)):
        vals, oob = _interp_batch(field, positions[k, 0] + offsets[:, 0], positions[k, 1] + offsets[:, 1], dx)
        logp -= (z[k] - vals) ** 2 / (2.0 * sigma_meas ** 2)
        logp[oob] = -np.inf
    w = np.exp(logp - logp.max())
    w /= w.sum()
    return {"axis": axis, "posterior": w.reshape(gx.shape), "truth": np.asarray(truth, dtype=float),
            "mean": w @ offsets}
