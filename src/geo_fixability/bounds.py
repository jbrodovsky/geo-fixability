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
from geo_fixability.navigation import interpolant_gradient_batch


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
    info: np.ndarray | None = None,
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
    info : ndarray, shape (2, 2), optional
        2-D only. A Fisher information matrix of the offset (e.g. the
        Bayesian information of :func:`static_bcrb`). When given, the test
        offset ``delta = h J^-1 a / (a' J^-1 a)`` is also tried at every
        separation: the direction a local (Gaussian) posterior confuses
        with ``a``, for which the bound tends to ``[J^-1]_aa`` at high SNR.
        Without it, when the path's information is strongly correlated
        between east and north, offsets along ``a`` alone give roughly
        ``1 / J_aa`` (the bound with the other coordinate known), which can
        be far below the local bound.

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
    slope = np.zeros(2)          # perpendicular component per unit h of the information-optimal offset
    if info is not None and dim == 2:
        Jinv = np.linalg.pinv(np.asarray(info, dtype=float))
        for a in range(2):
            if Jinv[a, a] > 0:
                slope[a] = Jinv[1 - a, a] / Jinv[a, a]
    for a in range(dim):
        for i, hi in enumerate(h):
            best = 0.0
            cands = perp if info is None or dim == 1 else np.unique(np.append(perp, slope[a] * hi))
            for t in cands:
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
        ``var_axes``, ``rms_m``, ``cep_m`` as in :func:`ziv_zakai_bound`;
        ``info`` (shape (dim, dim)), the Bayesian information matrix [m^-2].
    """
    rng = np.random.default_rng(seed)
    J = np.zeros((2, 2))
    used = 0
    for _ in range(n_x):
        x = np.zeros(2)
        x[:dim] = rng.standard_normal(dim) * sigma_init
        gx, gy, oob = interpolant_gradient_batch(field, positions[:, 0] + x[0], positions[:, 1] + x[1], dx)
        if oob.any():
            continue
        g = np.column_stack([gx, gy])
        J += g.T @ g / sigma_meas ** 2
        used += 1
    if used == 0:
        raise ValueError("No prior draw keeps the path inside the map.")
    info = np.eye(dim) / sigma_init ** 2 + J[:dim, :dim] / used
    P = np.linalg.inv(info)
    var = np.diag(P)
    return {
        "var_axes": var,
        "rms_m": float(np.sqrt(var.sum())),
        "cep_m": float(CEP_FACTOR * np.sqrt(var.mean())) if dim == 2 else float("nan"),
        "info": info,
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


# ---------------------------------------------------------------------------
# Weiss-Weinstein bound for the dynamic problem (INS drift + map aiding)
# ---------------------------------------------------------------------------


def _smoother_final_crosscov(
    field: np.ndarray, dx: float, positions: np.ndarray, sigma_meas: float, sigma_init: float,
    F: np.ndarray, Q: np.ndarray, sigma_v0: float,
) -> np.ndarray:
    """
    Cross-covariance ``Cov(x_k, p_K | z_1..z_K)`` of the linearised smoother.

    Kalman filter along the true path (exact interpolant gradient, as in
    :func:`geo_fixability.navigation.pcrb_trajectory`) and RTS smoother gains,
    for the 4-state model ``x = [p, b]``.

    Returns
    -------
    ndarray, shape (N, 4, 2)
        ``C[k] = Cov(x_k, p_K)`` [m^2, m^2/s].
    """
    N = len(positions)
    gx, gy, oob = interpolant_gradient_batch(field, positions[:, 0], positions[:, 1], dx)
    gx[oob], gy[oob] = 0.0, 0.0
    R = sigma_meas ** 2
    P = np.zeros((4, 4))
    P[:2, :2] = sigma_init ** 2 * np.eye(2)
    P[2:, 2:] = sigma_v0 ** 2 * np.eye(2)
    P_filt = np.empty((N, 4, 4))
    P_pred = np.empty((N, 4, 4))
    P_filt[0] = P_pred[0] = P
    for k in range(1, N):
        Pp = F @ P @ F.T + Q
        H = np.array([gx[k], gy[k], 0.0, 0.0])
        PH = Pp @ H
        S = H @ PH + R
        P = Pp - np.outer(PH, PH) / S
        P = 0.5 * (P + P.T)
        P_pred[k], P_filt[k] = Pp, P
    C = np.empty((N, 4, 2))
    C[-1] = P_filt[-1][:, :2]
    for k in range(N - 2, -1, -1):
        G = P_filt[k] @ F.T @ np.linalg.pinv(P_pred[k + 1], hermitian=True)   # pinv: singular when sigma_a = 0
        C[k] = G @ C[k + 1]
    return C


def sequential_wwb(
    field: np.ndarray,
    dx: float,
    positions: np.ndarray,
    sigma_meas: float,
    sigma_init: float,
    sigma_a: float,
    dt: float = 1.0,
    sigma_v0: float = 0.0,
    scales: tuple[float, ...] = (0.01, 0.3, 1.0, 3.0, 10.0),
    static_scales: tuple[float, ...] = (1.0, 3.0, 10.0),
    static_offsets: np.ndarray | None = None,
    n_peaks: int = 6,
    n_mc: int = 128,
    eig_floor: float = 1e-9,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """
    Weiss-Weinstein bound on the final position error with INS drift and map aiding.

    The model is the particle filter's: position error ``e_k`` and INS
    velocity error ``b_k`` follow the 4-state model of
    :func:`geo_fixability.trajectory.ins_error_model`
    (``b_k = b_{k-1} + w_k``, ``e_k = e_{k-1} - b_k dt``), with
    ``e_0 ~ N(0, sigma_init^2 I)``, ``b_0 ~ N(0, sigma_v0^2 I)`` and
    ``w_k ~ N(0, sigma_a^2 dt I)``, and the map is read at the true path plus
    the error, ``z_k = m(p_k + e_k) + v_k``. The bound is taken in the space
    of the independent driving variables ``xi = (e_0, b_0, w_1..w_K)``, whose
    prior is diagonal; ``e_K`` is linear in ``xi``, so the bound on ``xi``
    with test points ``h_i`` gives one on ``e_K`` with ``A h_i`` (Weiss and
    Weinstein 1985; Van Trees and Bell 2007).

    With ``s = 1/2`` for every test point,

        B = T J^-1 T',   T = [A h_1 ... A h_r],
        J_ij = 2 [eta(h_i - h_j) - eta(h_i + h_j)] / (eta(h_i) eta(h_j)),
        eta(d) = exp(-d' L d / 8) E_xi[ exp(-||m(p + e(xi) + e(d)/2) - m(p + e(xi) - e(d)/2)||^2 / (8 sigma_meas^2)) ],

    with ``L`` the prior precision of ``xi`` and ``e(.)`` the (linear)
    position-error path of a driving sequence. ``eta`` is exact for the
    Gaussian prior and noise; only its expectation over the prior is a Monte
    Carlo average (common random numbers across test points). A path offset
    that leaves the map counts as perfectly distinguishable.

    Test points, for each final-position axis ``a`` and scale ``c`` (in units
    of the linearised smoother's final std along ``a``):

    * ``smoother``: ``h = c u_a`` with ``u_a = Cov(xi, p_K) [Cov(p_K)]^-1 a``
      from the Kalman smoother along the true path, the shift a local
      (Gaussian) posterior confuses with a final offset ``a``. At small
      ``c`` the bound approaches the local bound; at large ``c`` it sees
      look-alike paths.
    * ``static``: a constant offset of the whole path (``h`` shifts ``e_0``
      only), in units of ``sigma_init``: the ambiguity of the static problem.
    * ``peaks``: constant offsets at the ``n_peaks`` best look-alikes found by
      :func:`ambiguity_peaks`, plus any ``static_offsets`` given. The WWB is
      only as good as its test points: on an ambiguous map, offsets that miss
      the look-alikes leave it at the local bound (a periodic test map:
      8.5 m with axis offsets only, 399 m with peaks, exact MMSE 423 m).

    Adding test points can only raise the bound, so both families are kept.
    The Monte Carlo ``J`` is symmetrised, normalised by its diagonal and its
    eigenvalues floored at ``eig_floor`` times the largest, which can only
    lower the bound.

    Parameters
    ----------
    field : ndarray, shape (ny, nx)
        Map, origin at the centre [field units].
    dx : float
        Pixel size [m/pixel].
    positions : ndarray, shape (N, 2)
        True path [m], one map reading per point after the first.
    sigma_meas : float
        Measurement noise std [field units].
    sigma_init : float
        Initial position error std per axis [m], > 0.
    sigma_a : float
        INS velocity-error random-walk density [m/s^(3/2)]; 0 gives the static problem.
    dt : float
        Time step [s].
    sigma_v0 : float
        Initial velocity-error std [m/s].
    scales, static_scales : tuple of float
        Test-point scales for the two families (see above). Empty disables a family.
    static_offsets : ndarray, shape (M, 2), optional
        Extra constant path offsets to use as test points [m].
    n_peaks : int
        Look-alike offsets to search for and add (0 disables the search).
    n_mc : int
        Prior samples for the expectations.
    seed : int
        Seed of the prior samples.

    Returns
    -------
    dict
        ``cov`` (2, 2) bound on the final position error covariance [m^2];
        ``rms_m`` = sqrt(trace); ``cep_m`` (CEP of the mean per-axis variance,
        same convention as the PCRB CEP); ``local_cov`` (2, 2) the linearised
        smoother's final covariance [m^2]; ``n_test_points`` (used, after
        dropping perfectly distinguishable ones).
    """
    from geo_fixability.trajectory import ins_error_model

    N = len(positions)
    K = N - 1
    use_w = sigma_a > 0
    use_b0 = sigma_v0 > 0
    F, Q = ins_error_model(sigma_a, dt)
    C = _smoother_final_crosscov(field, dx, positions, sigma_meas, sigma_init, F, Q, sigma_v0)
    P_K = C[-1][:2, :2]
    P_K_inv = np.linalg.inv(P_K)

    # A test point is a triple (de0 (2,), db0 (2,), dw (K, 2)); its position-error path is linear in it.
    def path_of(de0: np.ndarray, db0: np.ndarray, dw: np.ndarray) -> np.ndarray:
        b = db0[None, :] + np.cumsum(dw, axis=0)                     # b_1..b_K
        e = de0[None, :] - dt * np.cumsum(b, axis=0)                 # e_1..e_K
        return np.vstack([de0[None, :], e])                          # (N, 2)

    def prior_prec(de0, db0, dw, de0b, db0b, dwb) -> float:          # bilinear form h' L g
        v = de0 @ de0b / sigma_init ** 2
        if use_b0:
            v += db0 @ db0b / sigma_v0 ** 2
        if use_w:
            v += np.sum(dw * dwb) / (sigma_a ** 2 * dt)
        return float(v)

    tests: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    finals: list[np.ndarray] = []
    for a in range(2):
        unit = np.zeros(2)
        unit[a] = 1.0
        s_a = float(np.sqrt(P_K[a, a]))
        Cu = C @ (P_K_inv @ unit)                                    # (N, 4): Cov(x_k, p_K) P_K^-1 a
        de0 = Cu[0, :2]
        db0 = Cu[0, 2:] if use_b0 else np.zeros(2)
        dw = np.diff(Cu[:, 2:], axis=0) if use_w else np.zeros((K, 2))
        if not use_b0:
            dw = dw.copy()
            dw[0] += Cu[0, 2:]           # b_0 is fixed at 0: fold its smoothed shift into w_1
        for c in scales:
            tests.append((c * s_a * de0, c * s_a * db0, c * s_a * dw))
        for c in static_scales:
            tests.append((c * sigma_init * unit, np.zeros(2), np.zeros((K, 2))))
    offs = [] if static_offsets is None else [np.asarray(o, dtype=float) for o in np.atleast_2d(static_offsets)]
    if n_peaks:
        offs += list(ambiguity_peaks(field, dx, positions, sigma_meas, sigma_init, sigma_a, dt, sigma_v0,
                                     n_peaks=n_peaks, seed=seed + 1))
    for o in offs:
        tests.append((o, np.zeros(2), np.zeros((K, 2))))
    paths = [path_of(*t) for t in tests]
    finals = np.array([p[-1] for p in paths]).T                       # (2, r)
    r = len(tests)
    gram = np.array([[prior_prec(*tests[i], *tests[j]) for j in range(r)] for i in range(r)])

    rng = np.random.default_rng(seed)
    e0 = rng.standard_normal((n_mc, 2)) * sigma_init
    b = (rng.standard_normal((n_mc, 2)) * sigma_v0)[:, None, :] + np.cumsum(
        rng.standard_normal((n_mc, K, 2)) * sigma_a * np.sqrt(dt), axis=1)
    err = np.concatenate([e0[:, None, :], e0[:, None, :] - dt * np.cumsum(b, axis=1)], axis=1)   # (n_mc, N, 2)
    base = positions[None, :, :] + err

    def profile(shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = base + shift[None, :, :]
        v, oob = _interp_batch(field, q[..., 0].ravel(), q[..., 1].ravel(), dx)
        return v.reshape(n_mc, N), oob.reshape(n_mc, N).any(axis=1)

    def log_eta(path: np.ndarray, quad: float) -> float:
        if quad <= 0.0 and not np.any(path):
            return 0.0
        m1, o1 = profile(0.5 * path)
        m0, o0 = profile(-0.5 * path)
        bh = np.exp(-np.sum((m1 - m0) ** 2, axis=1) / (8.0 * sigma_meas ** 2))
        bh[o0 | o1] = 0.0
        mean = bh.mean()
        return float(-quad / 8.0 + np.log(mean)) if mean > 0 else -np.inf

    # A test point with eta(h) < e^-50 is all but perfectly distinguishable: its
    # J_ii exceeds ~e^100 and its contribution to the bound is negligible, so
    # it is dropped (a subset of test points still gives a valid bound).
    log_eta_h = np.array([log_eta(paths[i], gram[i, i]) for i in range(r)])
    keep = np.flatnonzero(log_eta_h > -50.0)
    if len(keep) == 0:
        raise ValueError("Every test point is perfectly distinguishable; use smaller scales.")
    finals = finals[:, keep]
    J = np.empty((len(keep), len(keep)))
    for a_, i in enumerate(keep):
        for b_ in range(a_, len(keep)):
            j = keep[b_]
            qm = gram[i, i] + gram[j, j] - 2 * gram[i, j]
            qp = gram[i, i] + gram[j, j] + 2 * gram[i, j]
            norm = log_eta_h[i] + log_eta_h[j]
            em = np.exp(log_eta(paths[i] - paths[j], qm) - norm)
            ep = np.exp(log_eta(paths[i] + paths[j], qp) - norm)
            J[a_, b_] = J[b_, a_] = 2.0 * (em - ep)
    # Normalise by the diagonal before flooring, so the floor is relative per direction.
    d = 1.0 / np.sqrt(np.diag(J))
    Jn = 0.5 * (J + J.T) * d[:, None] * d[None, :]
    w, V = np.linalg.eigh(Jn)
    w = np.maximum(w, eig_floor * w.max())
    Tn = finals * d[None, :]
    cov = Tn @ (V / w) @ V.T @ Tn.T
    return {
        "cov": cov,
        "rms_m": float(np.sqrt(np.trace(cov))),
        "cep_m": float(CEP_FACTOR * np.sqrt(np.trace(cov) / 2.0)),
        "local_cov": P_K,
        "n_test_points": len(keep),
    }


def ambiguity_peaks(
    field: np.ndarray,
    dx: float,
    positions: np.ndarray,
    sigma_meas: float,
    sigma_init: float,
    sigma_a: float = 0.0,
    dt: float = 1.0,
    sigma_v0: float = 0.0,
    n_peaks: int = 6,
    radius_factor: float = 5.0,
    seed: int = 0,
) -> np.ndarray:
    """
    Static path offsets most easily confused with the truth (look-alikes).

    Score of an offset ``delta`` (constant over the path), the log of the
    noise-free Bhattacharyya term of :func:`sequential_wwb` for that test point:

        S(delta) = -|delta|^2 / (8 sigma_init^2) - D(delta) / (8 sigma_meas^2),
        D(delta) = sum_k (m(p_k + delta) - m(p_k))^2.

    ``D`` at every whole-pixel offset is two cross-correlations of the map
    with the path (FFT, path snapped to pixels); the best local maxima outside
    the main lobe (``|delta|`` over 3 local standard deviations) within
    ``radius_factor * sigma_init`` are then refined with the exact bilinear
    map. Offsets come in +- pairs with the same score; one of each is kept.

    Returns
    -------
    ndarray, shape (n, 2)
        Offsets [m], best first; ``n <= n_peaks``.
    """
    from scipy.ndimage import maximum_filter
    from scipy.optimize import minimize

    ny, nx = field.shape
    col = np.clip(np.rint(nx / 2.0 + positions[:, 0] / dx).astype(int), 0, nx - 1)
    row = np.clip(np.rint(ny / 2.0 - positions[:, 1] / dx).astype(int), 0, ny - 1)
    m_k, _ = _interp_batch(field, positions[:, 0], positions[:, 1], dx)
    cnt = np.zeros_like(field, dtype=float)
    val = np.zeros_like(field, dtype=float)
    np.add.at(cnt, (row, col), 1.0)
    np.add.at(val, (row, col), m_k)
    shape = (2 * ny, 2 * nx)

    def xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:      # sum_x a(x) b(x + d), d = (dr, dc)
        out = np.fft.irfft2(np.conj(np.fft.rfft2(a, shape)) * np.fft.rfft2(b, shape), shape)
        return np.fft.fftshift(out)                               # zero shift at (ny, nx)

    D = xcorr(cnt, field ** 2) - 2.0 * xcorr(val, field) + np.sum(m_k ** 2)
    R = int(np.ceil(radius_factor * sigma_init / dx)) + 1          # crop to the search radius
    rr, rc = min(R, ny - 1), min(R, nx - 1)
    D = D[ny - rr: ny + rr + 1, nx - rc: nx + rc + 1]
    dr, dc = np.meshgrid(np.arange(-rr, rr + 1), np.arange(-rc, rc + 1), indexing="ij")
    de, dn = dc * dx, -dr * dx
    S = -(de ** 2 + dn ** 2) / (8.0 * sigma_init ** 2) - np.maximum(D, 0.0) / (8.0 * sigma_meas ** 2)

    gx, gy, _ = interpolant_gradient_batch(field, positions[:, 0], positions[:, 1], dx)
    J0 = np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]]) / sigma_meas ** 2 + np.eye(2) / sigma_init ** 2
    s_loc = float(np.sqrt(np.linalg.eigvalsh(np.linalg.inv(J0)).max()))
    r = np.hypot(de, dn)
    ok = (r <= radius_factor * sigma_init) & (r > max(3.0 * s_loc, 1.5 * dx))
    peaks = ok & (S == maximum_filter(S, size=3))
    idx = np.flatnonzero(peaks.ravel())
    idx = idx[np.argsort(-S.ravel()[idx])]

    def neg_score(d: np.ndarray) -> float:
        m1, inside = _profiles(field, dx, positions, d[None, :])
        if not inside[0]:
            return np.inf
        return float(d @ d / (8.0 * sigma_init ** 2) + np.sum((m1[0] - m_k) ** 2) / (8.0 * sigma_meas ** 2))

    chosen: list[np.ndarray] = []
    for i in idx[: 4 * n_peaks]:
        d0 = np.array([de.ravel()[i], dn.ravel()[i]], dtype=float)
        res = minimize(neg_score, d0, method="Nelder-Mead",
                       options={"xatol": 0.01 * dx, "fatol": 1e-6, "initial_simplex": d0 + np.array([[0, 0], [dx, 0], [0, dx]])})
        d = res.x if np.isfinite(res.fun) else d0
        if np.hypot(*d) <= 3.0 * s_loc:
            continue
        if any(np.hypot(*(d - c)) < dx or np.hypot(*(d + c)) < dx for c in chosen):
            continue
        chosen.append(d)
        if len(chosen) == n_peaks:
            break
    return np.array(chosen).reshape(-1, 2)
