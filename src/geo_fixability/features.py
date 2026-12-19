"""
Feature extraction for geophysical navigation fixability prediction.

Provides:
- trajectory_features: kinematic features from a position/time sequence
- trajectory_map_features: trajectory-map interaction features
- path_geometry_features: revisits and self-crossings
- extract_all_features: convenience wrapper combining all feature groups
"""

import math

import numpy as np

from geo_fixability.metrics import map_information_content
from geo_fixability.navigation import compute_field_gradients


def trajectory_features(
    positions: np.ndarray,
    times: np.ndarray,
    correlation_length_m: float | None = None,
) -> dict[str, float]:
    """
    Compute kinematic features from a trajectory.

    Parameters
    ----------
    positions : ndarray, shape (N, 2)
        Positions [m]. Column 0 = east, column 1 = north.
    times : ndarray, shape (N,)
        Time stamps [s].
    correlation_length_m : float or None
        Spatial correlation length [m] of the map; used to compute
        ``effective_dof``. If None, ``effective_dof`` is nan.

    Returns
    -------
    dict with keys:

    ``mean_speed_m_s`` : float
        Mean step speed [m/s].
    ``total_distance_m`` : float
        Cumulative path length [m].
    ``trajectory_duration_s`` : float
        Total elapsed time [s].
    ``heading_variance_rad2`` : float
        Circular variance of per-step headings [rad²].
    ``heading_change_count`` : int
        Number of steps where |Δheading| > π/8.
    ``measurement_density_per_km`` : float
        Samples per km of path length.
    ``effective_dof`` : float
        total_distance_m / correlation_length_m; nan if correlation_length_m
        is None.
    """
    dpos = np.diff(positions, axis=0)            # (N-1, 2)
    dt = np.diff(times)                          # (N-1,)

    step_dist = np.linalg.norm(dpos, axis=1)     # (N-1,)
    total_distance = float(step_dist.sum())
    duration = float(times[-1] - times[0])
    mean_dt = float(dt.mean()) if len(dt) > 0 else 1.0
    mean_speed = total_distance / duration if duration > 0 else 0.0

    # Heading at each step: arctan2(Δeast, Δnorth)
    headings = np.arctan2(dpos[:, 0], dpos[:, 1])   # (N-1,)

    # Circular variance: 1 - |mean of unit vectors|
    circ_var = float(1.0 - abs(np.mean(np.exp(1j * headings))))

    # Heading changes > π/8
    dhead = np.diff(headings)
    dhead = (dhead + math.pi) % (2 * math.pi) - math.pi  # wrap to (-π, π]
    heading_change_count = int(np.sum(np.abs(dhead) > math.pi / 8))

    meas_density = len(positions) / (total_distance / 1000.0) if total_distance > 0 else 0.0

    effective_dof = (
        total_distance / correlation_length_m
        if correlation_length_m is not None and correlation_length_m > 0
        else float("nan")
    )

    return {
        "mean_speed_m_s": mean_speed,
        "total_distance_m": total_distance,
        "trajectory_duration_s": duration,
        "heading_variance_rad2": circ_var,
        "heading_change_count": float(heading_change_count),
        "measurement_density_per_km": meas_density,
        "effective_dof": effective_dof,
    }


def trajectory_map_features(
    positions: np.ndarray,
    times: np.ndarray,
    field: np.ndarray,
    dx: float,
    sigma_meas: float,
    gradients: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float]:
    """
    Compute trajectory-map interaction features.

    Parameters
    ----------
    positions : ndarray, shape (N, 2)
        Positions [m]. Column 0 = east, column 1 = north.
    times : ndarray, shape (N,)
        Time stamps [s].
    field : ndarray, shape (ny, nx)
        Geophysical scalar field (zero-mean, unit-variance).
    dx : float
        Pixel size [m/pixel].
    sigma_meas : float
        Measurement noise standard deviation [field units].
    gradients : tuple of ndarray, optional
        Precomputed ``(gx, gy)`` for this field and ``dx`` [field_units/m].

    Returns
    -------
    dict with keys:

    ``gradient_rms_along_path`` : float
        RMS gradient magnitude at each step [field_units/m].
    ``gradient_parallel_mean`` : float
        Mean |along-track gradient component| [field_units/m].
    ``gradient_perpendicular_mean`` : float
        Mean |cross-track gradient component| [field_units/m].
    ``gradient_alignment_variance`` : float
        Circular variance of angle between heading and gradient [rad²].
    ``cumulative_fim_trace`` : float
        Total Fisher information Σ ||∇h||² / σ² along the trajectory [m^-2].
    ``along_track_info``, ``cross_track_info`` : float
        Σ (∇h·t)² / σ² and Σ (∇h·n)² / σ² over the steps, with ``t`` the
        unit heading and ``n`` its normal [m^-2] (#31). They split the FIM
        trace by direction relative to the path.
    ``fim_min_eig`` : float
        Smallest eigenvalue of the cumulative 2x2 Fisher information
        Σ ∇h ∇h' / σ² [m^-2]: the information in the worst-observed direction.
    ``fim_condition_number`` : float
        Ratio of its largest to smallest eigenvalue (capped at 1e12): 1 when
        the path observes both axes equally, large on a straight path over a
        map whose gradient keeps one direction.
    ``localization_bound_along_path_m`` : float
        sigma_meas / gradient_rms_along_path [m]; inf if flat.
    ``fraction_oob`` : float
        Fraction of steps whose position falls outside the field boundary.
    """
    from geo_fixability.filtering import _interp_batch

    gx, gy = gradients if gradients is not None else compute_field_gradients(field, dx)
    N = len(positions)
    grad_xs, oob = _interp_batch(gx, positions[:, 0], positions[:, 1], dx)
    grad_ys, _ = _interp_batch(gy, positions[:, 0], positions[:, 1], dx)
    grad_mags = np.hypot(grad_xs, grad_ys)
    fraction_oob = float(oob.sum()) / N

    # Per-step headings from consecutive positions; gradient at the start of each step.
    dpos = np.diff(positions, axis=0)
    step_dist = np.linalg.norm(dpos, axis=1)
    nonzero = step_dist > 0
    heading_east = np.where(nonzero, dpos[:, 0] / np.where(nonzero, step_dist, 1.0), 0.0)
    heading_north = np.where(nonzero, dpos[:, 1] / np.where(nonzero, step_dist, 1.0), 0.0)
    gx_step, gy_step = grad_xs[:-1], grad_ys[:-1]
    par = gx_step * heading_east + gy_step * heading_north
    perp = gx_step * heading_north - gy_step * heading_east

    grad_angle = np.arctan2(gy_step, gx_step)
    heading_angle = np.arctan2(dpos[:, 0], dpos[:, 1])
    align_var = float(1.0 - abs(np.mean(np.exp(1j * (grad_angle - heading_angle)))))

    grad_rms = float(np.sqrt(np.mean(grad_mags ** 2)))
    fim_total = float(np.sum(grad_mags ** 2) / sigma_meas ** 2)
    loc_bound = sigma_meas / grad_rms if grad_rms > 0 else float("inf")
    J = np.array([[grad_xs @ grad_xs, grad_xs @ grad_ys], [grad_xs @ grad_ys, grad_ys @ grad_ys]]) / sigma_meas ** 2
    eig = np.linalg.eigvalsh(J)
    cond = float(min(eig[1] / eig[0], 1e12)) if eig[0] > 0 else 1e12

    return {
        "gradient_rms_along_path": grad_rms,
        "gradient_parallel_mean": float(np.mean(np.abs(par))),
        "gradient_perpendicular_mean": float(np.mean(np.abs(perp))),
        "gradient_alignment_variance": align_var,
        "cumulative_fim_trace": fim_total,
        "along_track_info": float(np.sum(par ** 2) / sigma_meas ** 2),
        "cross_track_info": float(np.sum(perp ** 2) / sigma_meas ** 2),
        "fim_min_eig": float(max(eig[0], 0.0)),
        "fim_condition_number": cond,
        "localization_bound_along_path_m": loc_bound,
        "fraction_oob": fraction_oob,
    }


def path_geometry_features(positions: np.ndarray, correlation_length_m: float | None) -> dict[str, float]:
    """
    Self-overlap of a path (#31).

    Parameters
    ----------
    positions : ndarray, shape (N, 2)
        Positions [m].
    correlation_length_m : float or None
        Map correlation length [m]; sets the revisit cell size.

    Returns
    -------
    dict with keys:

    ``revisit_fraction`` : float
        Fraction of samples falling in a square cell of side lambda/2 that the
        path already visited earlier (not counting the cell it is leaving):
        repeated looks at the same terrain, which add measurements but little
        new geometry. NaN without a correlation length.
    ``self_crossing_count`` : float
        Number of proper crossings between non-adjacent segments of the path,
        on the path resampled to at most 400 points.
    """
    out = {"revisit_fraction": float("nan"), "self_crossing_count": float("nan")}
    if correlation_length_m and correlation_length_m > 0:
        cells = np.floor(positions / (0.5 * correlation_length_m)).astype(np.int64)
        key = cells[:, 0] * 2_000_003 + cells[:, 1]
        change = np.concatenate([[True], key[1:] != key[:-1]])     # entering a cell
        entries = key[change]
        _, first = np.unique(entries, return_index=True)
        revisit_entries = np.ones(len(entries), dtype=bool)
        revisit_entries[first] = False
        # Every sample inherits the revisit flag of the cell entry it belongs to.
        entry_id = np.cumsum(change) - 1
        out["revisit_fraction"] = float(revisit_entries[entry_id].mean())
    idx = np.unique(np.linspace(0, len(positions) - 1, min(len(positions), 400)).round().astype(int))
    p = positions[idx]
    a, b = p[:-1], p[1:]
    if len(a) >= 3:
        d = b - a

        def cross(u, v):
            return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

        ab = a[None, :, :] - a[:, None, :]                    # a_j - a_i
        den = cross(d[:, None, :], d[None, :, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = cross(ab, d[None, :, :]) / den
            u = cross(ab, d[:, None, :]) / den
        hit = (den != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1)
        i, j = np.triu_indices(len(a), k=2)
        out["self_crossing_count"] = float(hit[i, j].sum())
    return out


def patch_heterogeneity(field: np.ndarray, n_subdivisions: int = 4) -> float:
    """
    Measure spatial heterogeneity of a terrain patch.

    Partitions the patch into ``n_subdivisions × n_subdivisions`` non-overlapping
    sub-windows and returns the coefficient of variation (std/mean) of the
    per-sub-window gradient RMS.  High values indicate patchy terrain where
    some sub-regions are feature-rich and others flat — a known failure mode
    for the global-feature regression model.

    Parameters
    ----------
    field : ndarray, shape (ny, nx)
        Normalised terrain patch (zero-mean, unit-variance).
    n_subdivisions : int
        Grid dimension for sub-windows. Default 4 (→ 16 sub-windows).

    Returns
    -------
    float
        Coefficient of variation of sub-window gradient RMS.  Returns 0.0
        if all sub-windows have zero gradient (flat field).
    """
    ny, nx = field.shape
    h = ny // n_subdivisions
    w = nx // n_subdivisions
    if h < 4 or w < 4:
        return 0.0

    sub_grms = np.empty(n_subdivisions * n_subdivisions)
    k = 0
    for i in range(n_subdivisions):
        for j in range(n_subdivisions):
            sub = field[i * h:(i + 1) * h, j * w:(j + 1) * w]
            gy_sub, gx_sub = np.gradient(sub)
            sub_grms[k] = float(np.sqrt(np.mean(gx_sub ** 2 + gy_sub ** 2)))
            k += 1

    mean_grms = sub_grms.mean()
    if mean_grms < 1e-12:
        return 0.0
    return float(sub_grms.std() / mean_grms)


def extract_all_features(
    positions: np.ndarray,
    times: np.ndarray,
    field: np.ndarray,
    dx: float,
    sigma_meas: float,
    gradients: tuple[np.ndarray, np.ndarray] | None = None,
    map_base: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Extract the full feature vector for one (trajectory, map) scenario.

    Combines map information content, trajectory kinematics, and
    trajectory-map interaction features into a single flat dict.

    Parameters
    ----------
    positions : ndarray, shape (N, 2)
        Positions [m]. Column 0 = east, column 1 = north.
    times : ndarray, shape (N,)
        Time stamps [s].
    field : ndarray, shape (ny, nx)
        Geophysical scalar field (zero-mean, unit-variance).
    dx : float
        Pixel size [m/pixel].
    sigma_meas : float
        Measurement noise standard deviation [field units].
    gradients : tuple of ndarray, optional
        Precomputed ``(gx, gy)`` for this field and ``dx`` [field_units/m].
    map_base : dict, optional
        Precomputed :func:`geo_fixability.metrics.map_base_metrics` output.
        Pass both when many paths share one map (see
        :func:`geo_fixability.mapcache.prepare_map`).

    Returns
    -------
    dict
        Merged feature dict (~22 keys). Interaction features override
        map/trajectory features on key conflicts.  Includes ``dx_m = dx``
        as an explicit predictor.
    """
    map_info = map_information_content(field, dx=dx, sigma_meas=sigma_meas, base=map_base)
    traj_feats = trajectory_features(
        positions, times,
        correlation_length_m=map_info.get("correlation_length_m"),
    )
    interaction = trajectory_map_features(positions, times, field, dx, sigma_meas, gradients=gradients)
    geometry = path_geometry_features(positions, map_info.get("correlation_length_m"))

    result: dict[str, float] = {}
    result.update(map_info)
    result.update(traj_feats)
    result.update(interaction)
    result.update(geometry)
    result["dx_m"] = float(dx)
    return result
