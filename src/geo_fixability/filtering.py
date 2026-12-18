"""
Bootstrap Particle Filter (SIR) for geophysical map-aided navigation.

Provides:
- particle_filter: Sequential Importance Resampling over a 2D position state
- run_pf_mc: Monte Carlo aggregation of multiple particle filter runs
"""

import warnings

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _interp_batch(
    field: np.ndarray,
    px_arr: np.ndarray,
    py_arr: np.ndarray,
    dx: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bilinear interpolation of a scalar field at multiple positions.

    Parameters
    ----------
    field : ndarray, shape (ny, nx)
        Scalar field (zero-mean, unit-variance). Physical origin at array centre.
    px_arr : ndarray, shape (M,)
        East positions [m]. Positive east.
    py_arr : ndarray, shape (M,)
        North positions [m]. Positive north.
    dx : float
        Pixel size [m/pixel].

    Returns
    -------
    vals : ndarray, shape (M,)
        Interpolated field values. 0.0 for out-of-bounds positions.
    oob_mask : ndarray of bool, shape (M,)
        True where the position lies outside the field boundary.

    Notes
    -----
    Coordinate mapping matches ``navigation.interpolate_field``:
    ``col_f = nx/2 + px/dx``, ``row_f = ny/2 - py/dx``.
    Rows increase downward; y (north) increases upward, hence the negation.
    """
    ny, nx = field.shape
    col_f = nx / 2.0 + px_arr / dx      # (M,)
    row_f = ny / 2.0 - py_arr / dx      # (M,)

    oob_mask = (col_f < 0) | (col_f > nx - 1) | (row_f < 0) | (row_f > ny - 1)

    # Clamp into valid range so integer indices are safe (OOB values zeroed later)
    col_c = np.clip(col_f, 0.0, nx - 1.0 - 1e-9)
    row_c = np.clip(row_f, 0.0, ny - 1.0 - 1e-9)

    c0 = np.floor(col_c).astype(np.intp)   # (M,)
    r0 = np.floor(row_c).astype(np.intp)   # (M,)
    dc = col_c - c0                          # fractional column offset
    dr = row_c - r0                          # fractional row offset

    w00 = (1.0 - dr) * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w10 = dr * (1.0 - dc)
    w11 = dr * dc

    vals = (
        w00 * field[r0,     c0    ]
      + w01 * field[r0,     c0 + 1]
      + w10 * field[r0 + 1, c0    ]
      + w11 * field[r0 + 1, c0 + 1]
    )
    vals[oob_mask] = 0.0
    return vals, oob_mask


def _systematic_resample(
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Systematic resampling.

    Parameters
    ----------
    weights : ndarray, shape (N,)
        Normalised particle weights (must sum to 1).
    rng : numpy.random.Generator

    Returns
    -------
    indices : ndarray of int, shape (N,)
        Particle indices to keep (with replacement).
    """
    n = len(weights)
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0                          # guard against floating-point rounding
    u0 = rng.uniform(0.0, 1.0 / n)
    positions = u0 + np.arange(n) / n
    return np.searchsorted(cumsum, positions)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def particle_filter(
    positions_true: np.ndarray,
    times: np.ndarray,
    field: np.ndarray,
    dx: float,
    sigma_meas: float,
    P_init: np.ndarray,
    Q: np.ndarray,
    n_particles: int = 1000,
    seed: int | np.random.SeedSequence | None = None,
    resample_threshold: float = 0.5,
    roughening: float = 0.0,
    F: np.ndarray | None = None,
    sigma_v0: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    Bootstrap Particle Filter (SIR) for 2D geophysical map-aided navigation.

    State: 2D position x = [p_x, p_y] [m].
    Process: x_k = x_{k-1} + u_k + w_k,  w_k ~ N(0, Q), where u_k is the
    INS-measured displacement (random-walk INS error, matches the PCRB).
    Earlier versions omitted u_k, so a moving vehicle was tracked with a
    stationary motion model.
    Measurement: z_k = h(x_k) + v_k,  v_k ~ N(0, sigma_meas²).

    Parameters
    ----------
    positions_true : ndarray, shape (N, 2)
        Ground-truth trajectory [m], columns [east, north].
    times : ndarray, shape (N,)
        Time stamps [s].
    field : ndarray, shape (ny, nx)
        Geophysical scalar field (zero-mean, unit-variance). Origin at centre.
    dx : float
        Field pixel size [m/pixel].
    sigma_meas : float
        Measurement noise standard deviation [field units].
    P_init : ndarray, shape (2, 2)
        Initial position covariance [m²].
    Q : ndarray, shape (2, 2) or (4, 4)
        Per-step process noise. (2, 2): legacy fixed-Q position random walk
        (assumed diagonal). (4, 4): 4-state INS error model from
        :func:`geo_fixability.trajectory.ins_error_model`; requires ``F``.
        In the 4-state model each particle carries [p, b] (b = INS velocity
        error); each run simulates one INS error realisation b_true and the
        INS-reported displacement u_k = (true step) + b_true_k * dt.
    F : ndarray, shape (4, 4), optional
        State transition for the 4-state model (only dt is read from it).
    sigma_v0 : float
        Initial INS velocity-error std [m/s] (4-state model). Default 0.
    n_particles : int
        Number of particles. Default 1000.
    seed : int or None
        Random seed for reproducibility. Default None.
    resample_threshold : float
        Resample when N_eff < resample_threshold * n_particles. Default 0.5.
    roughening : float
        Roughening (jitter) applied after resampling, as a multiple of the
        current weighted particle standard deviation per axis. 0 disables it
        (default, model-matched bootstrap filter). Values of ~0.01-0.1 guard
        against sample impoverishment when Q is tiny.

    Returns
    -------
    dict with keys:

    ``P_trajectory`` : ndarray, shape (N, 2, 2)
        Weighted sample covariance at each step [m²].
    ``mean_trajectory`` : ndarray, shape (N, 2)
        Weighted particle mean (the estimate) at each step [m].
    ``error_trajectory`` : ndarray, shape (N, 2)
        Estimation error ``mean_trajectory - positions_true`` [m].
    ``pos_uncertainty`` : ndarray, shape (N,)
        Positional uncertainty sqrt(trace(P_k)) at each step [m].
    ``n_eff`` : ndarray, shape (N,)
        Effective particle count 1/sum(w²) at each step.
    ``n_weight_resets`` : int
        Steps at which every particle had zero weight (all outside the map or
        numerically impossible) and the weights were reset to uniform. Any
        non-zero value means the filter lost track during the run.

    Notes
    -----
    Measurements are simulated as z_k = h(x_true[k]) + N(0, sigma_meas²),
    so each call to this function produces an independent noise realisation.

    The initial estimate is drawn as ``x0_hat ~ N(x_true[0], P_init)`` and the
    particles are drawn from ``N(x0_hat, P_init)``. Centering the prior on
    the true position (as earlier versions did) gives the filter information
    it would not have and biases the error low.

    ``P_trajectory`` is the filter's *reported* uncertainty (particle spread).
    It is NOT a measure of achieved accuracy: a degenerate filter can report
    a spread far below the PCRB while its actual error is large. Compare the
    PCRB against the mean-squared *error* over Monte Carlo runs instead
    (see :func:`run_pf_mc`). Only that quantity is bounded below by the PCRB.
    """
    rng = np.random.default_rng(seed)
    n_steps = len(positions_true)
    m = n_particles
    r_var = sigma_meas ** 2
    four_state = Q.shape == (4, 4)
    if four_state:
        if F is None:
            raise ValueError("4-state Q requires F (see trajectory.ins_error_model).")
        dt = -float(F[0, 2])
        b_std = float(np.sqrt(Q[2, 2]))        # per-step velocity-error increment std
        noise_std = None
    else:
        noise_std = np.sqrt(np.diag(Q))      # (2,) per-axis process noise std

    # --- Initial estimate x0_hat ~ N(x_true[0], P_init); particles ~ N(x0_hat, P_init) ---
    L = np.linalg.cholesky(P_init)
    x0_hat = positions_true[0] + L @ rng.standard_normal(2)
    particles = x0_hat + rng.standard_normal((m, 2)) @ L.T   # (M, 2)
    if four_state:
        b_true = sigma_v0 * rng.standard_normal(2)           # this run's INS velocity error
        b0_hat = np.zeros(2)
        bias = b0_hat + sigma_v0 * rng.standard_normal((m, 2))
    log_w = np.full(m, -np.log(float(m)))   # uniform log-weights

    # --- Allocate output arrays ---
    P_traj = np.empty((n_steps, 2, 2))
    mean_traj = np.empty((n_steps, 2))
    pos_unc = np.empty(n_steps)
    n_eff_arr = np.empty(n_steps)

    # Step 0: record prior (no measurement update yet)
    P_traj[0] = P_init.copy()
    mean_traj[0] = x0_hat
    pos_unc[0] = np.sqrt(float(np.trace(P_init)))
    n_eff_arr[0] = float(m)
    n_resets = 0

    # --- Main filter loop ---
    for k in range(1, n_steps):
        # (a) Predict with the INS-measured displacement. The INS reports the
        #     true displacement corrupted by one realisation of its error
        #     increment w_k ~ N(0, Q) (the same random-walk error model the
        #     PCRB assumes); particles add their own process noise on top.
        step = positions_true[k] - positions_true[k - 1]
        if four_state:
            b_true = b_true + rng.standard_normal(2) * b_std
            u_k = step + b_true * dt
            bias += rng.standard_normal((m, 2)) * b_std
            particles += u_k - bias * dt
        else:
            u_k = step + rng.standard_normal(2) * noise_std
            particles += u_k + rng.standard_normal((m, 2)) * noise_std

        # (b) Simulate scalar measurement at the true position
        h_true, _ = _interp_batch(
            field,
            np.array([positions_true[k, 0]]),
            np.array([positions_true[k, 1]]),
            dx,
        )
        z_k = float(h_true[0]) + rng.standard_normal() * sigma_meas

        # (c) Log-likelihood update for all particles
        h_p, oob = _interp_batch(field, particles[:, 0], particles[:, 1], dx)
        log_w += -0.5 * (z_k - h_p) ** 2 / r_var
        log_w[oob] = -np.inf

        # (d) Normalise using log-sum-exp for numerical stability
        finite = np.isfinite(log_w)
        if not finite.any():
            warnings.warn(
                f"All particle weights are zero at step {k}; resetting to uniform.",
                RuntimeWarning,
                stacklevel=2,
            )
            log_w[:] = -np.log(float(m))
            finite = np.ones(m, dtype=bool)
            n_resets += 1

        log_w[finite] -= log_w[finite].max()
        log_w[~finite] = -np.inf
        w = np.where(finite, np.exp(log_w), 0.0)
        w /= w.sum()

        # (e) Weighted mean and covariance
        mu = (w[:, None] * particles).sum(axis=0)         # (2,)
        diff = particles - mu                              # (M, 2)
        P_k = (
            w[:, None, None] * diff[:, :, None] * diff[:, None, :]
        ).sum(axis=0)                                      # (2, 2)
        P_k = (P_k + P_k.T) * 0.5                        # enforce symmetry

        n_eff_k = 1.0 / float(np.sum(w ** 2))

        P_traj[k] = P_k
        mean_traj[k] = mu
        pos_unc[k] = np.sqrt(max(float(np.trace(P_k)), 0.0))
        n_eff_arr[k] = n_eff_k

        # (f) Systematic resampling when effective count drops too low
        if n_eff_k < resample_threshold * m:
            indices = _systematic_resample(w, rng)
            particles = particles[indices]
            if four_state:
                bias = bias[indices]
            log_w[:] = -np.log(float(m))
            if roughening > 0.0:
                spread = np.sqrt(np.maximum(np.diag(P_k), 0.0))
                particles += rng.standard_normal((m, 2)) * (roughening * spread)
                if four_state:
                    b_spread = bias.std(axis=0)
                    bias += rng.standard_normal((m, 2)) * (roughening * b_spread)

    return {
        "P_trajectory": P_traj,
        "mean_trajectory": mean_traj,
        "error_trajectory": mean_traj - positions_true,
        "pos_uncertainty": pos_unc,
        "n_eff": n_eff_arr,
        "n_weight_resets": n_resets,
    }


def run_pf_mc(
    positions_true: np.ndarray,
    times: np.ndarray,
    field: np.ndarray,
    dx: float,
    sigma_meas: float,
    P_init: np.ndarray,
    Q: np.ndarray,
    n_mc: int = 10,
    n_particles: int = 1000,
    base_seed: int = 0,
    resample_threshold: float = 0.5,
    roughening: float = 0.0,
    convergence_radius_m: float | None = None,
    F: np.ndarray | None = None,
    sigma_v0: float = 0.0,
) -> dict[str, np.ndarray | float | int]:
    """
    Run the Bootstrap Particle Filter multiple times and aggregate statistics.

    Run ``i`` draws from the ``i``-th child stream of
    ``numpy.random.SeedSequence(base_seed)``, so runs are reproducible and
    statistically independent of each other and of any other ``base_seed``.
    (Seeding run ``i`` with ``base_seed + i`` would make scenarios whose base
    seeds differ by one share all but one of their noise streams.)

    Parameters
    ----------
    positions_true : ndarray, shape (N, 2)
    times : ndarray, shape (N,)
    field : ndarray, shape (ny, nx)
    dx : float
    sigma_meas : float
    P_init : ndarray, shape (2, 2)
    Q : ndarray, shape (2, 2)
    n_mc : int
        Number of independent filter runs. Default 10.
    n_particles : int
        Particles per run. Default 1000.
    base_seed : int
        Root seed; run ``i`` uses its ``i``-th spawned child. Default 0.
    resample_threshold : float
    roughening : float
        See :func:`particle_filter`.
    convergence_radius_m : float or None
        A run counts as converged when its final radial error is below this
        radius [m]. If None, convergence is not evaluated (NaN).

    Returns
    -------
    dict with keys:

    ``mse_trajectory`` : ndarray, shape (N, 2, 2)
        Empirical mean-squared-error matrix ``E[e e^T]`` across MC runs [m²].
        Step 0 is set to ``P_init`` (the known prior MSE). This is the quantity
        bounded below by the PCRB; use it for accuracy metrics.
    ``radial_error_final`` : ndarray, shape (n_mc,)
        Final radial error ``||e_N||`` of each run [m].
    ``rmse_final_m`` : float
        Root-mean-square 2-D error at the final step [m].
    ``cep_empirical_final_m`` : float
        Median final radial error across runs [m] (empirical CEP).
    ``nees_final_mean`` : float
        Mean normalized estimation error squared at the final step, divided by
        the state dimension (2). ~1 for a consistent filter; >>1 means the
        reported spread is overconfident.
    ``reported_sigma_final_m`` : float
        Mean over runs of the filter's own final ``sqrt(trace(P))`` [m].
    ``convergence_rate`` : float
        Fraction of runs with final radial error below
        ``convergence_radius_m`` (NaN if no radius given).
    ``pos_uncertainty_mean`` : ndarray, shape (N,)
        Mean positional uncertainty across MC runs [m].
    ``pos_uncertainty_std`` : ndarray, shape (N,)
        Std of positional uncertainty across MC runs [m].
    ``P_trajectory_mean`` : ndarray, shape (N, 2, 2)
        Mean *reported* covariance (particle spread) across MC runs [m²].
        Diagnostic only; not an accuracy measure.
    ``n_eff_mean`` : float
        Mean effective particle count over all steps and runs.
    ``n_eff_min`` : float
        Minimum effective particle count (worst-case degeneracy indicator).
    ``weight_reset_run_fraction`` : float
        Fraction of runs in which the weights collapsed and were reset at
        least once (see :func:`particle_filter`).
    ``n_mc`` : int
    ``n_particles`` : int
    """
    streams = np.random.SeedSequence(int(base_seed)).spawn(n_mc)
    runs = [
        particle_filter(
            positions_true, times, field, dx,
            sigma_meas, P_init, Q,
            n_particles=n_particles,
            seed=streams[i],
            resample_threshold=resample_threshold,
            roughening=roughening,
            F=F,
            sigma_v0=sigma_v0,
        )
        for i in range(n_mc)
    ]

    all_err = np.stack([r["error_trajectory"] for r in runs])       # (n_mc, N, 2)
    mse_traj = np.einsum("rni,rnj->nij", all_err, all_err) / n_mc     # (N, 2, 2)
    mse_traj[0] = P_init
    radial_final = np.linalg.norm(all_err[:, -1, :], axis=1)        # (n_mc,)

    nees = []
    for r, e in zip(runs, all_err[:, -1, :]):
        P_f = r["P_trajectory"][-1]
        try:
            nees.append(float(e @ np.linalg.solve(P_f, e)) / 2.0)
        except np.linalg.LinAlgError:
            nees.append(float("inf"))
    nees_mean = float(np.mean(nees))

    if convergence_radius_m is None:
        conv_rate = float("nan")
    else:
        conv_rate = float(np.mean(radial_final < convergence_radius_m))

    all_pos_unc = np.stack([r["pos_uncertainty"] for r in runs])   # (n_mc, N)
    all_n_eff   = np.stack([r["n_eff"]           for r in runs])   # (n_mc, N)
    all_P_traj  = np.stack([r["P_trajectory"]    for r in runs])   # (n_mc, N, 2, 2)

    return {
        "mse_trajectory":        mse_traj,
        "radial_error_final":    radial_final,
        "rmse_final_m":          float(np.sqrt(np.mean(radial_final ** 2))),
        "cep_empirical_final_m": float(np.median(radial_final)),
        "nees_final_mean":       nees_mean,
        "reported_sigma_final_m": float(np.mean([np.sqrt(max(np.trace(r["P_trajectory"][-1]), 0.0)) for r in runs])),
        "convergence_rate":      conv_rate,
        "pos_uncertainty_mean": all_pos_unc.mean(axis=0),
        "pos_uncertainty_std":  all_pos_unc.std(axis=0),
        "P_trajectory_mean":    all_P_traj.mean(axis=0),
        "n_eff_mean":           float(all_n_eff.mean()),
        "n_eff_min":            float(all_n_eff.min()),
        "weight_reset_run_fraction": float(np.mean([r["n_weight_resets"] > 0 for r in runs])),
        "n_mc":                 n_mc,
        "n_particles":          n_particles,
    }
