"""
Build model input rows by feature name for prediction on new terrain.

A trained model records its input columns (``model_meta.json``). Prediction
code describes a scenario once (:class:`Scenario`) and calls
:func:`feature_row`, which assembles the values in the model's own order. This
works for the legacy 9-feature models, for the sweep-v2 "full" models, which
add trajectory-map interaction features, INS drift rate, duration and one-hot
trajectory family, and for the "final" models (the default since #53), which
are "full" without the spectral indices I, D and L.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geo_fixability.features import path_geometry_features, trajectory_features, trajectory_map_features

__all__ = [
    "TRAJ_SHAPE_PREFIX",
    "DEFAULT_INS_DRIFT_RATE",
    "Scenario",
    "scenario_trajectory",
    "needs_trajectory",
    "feature_row",
]

# Prefix of one-hot trajectory-family columns (from the trajectory_type column)
TRAJ_SHAPE_PREFIX = "traj_is_"

# 300 m/hr in m/s: near the log-midpoint of the sweep-v2 range (50 m/hr .. 2 km/hr)
DEFAULT_INS_DRIFT_RATE = 300.0 / 3600.0

# Features that require flying the trajectory over the field
_PATH_FEATURES = {
    "cumulative_fim_trace",
    "gradient_rms_along_path",
    "gradient_perpendicular_mean",
    "gradient_parallel_mean",
    "along_track_info",
    "cross_track_info",
    "fim_min_eig",
    "fim_condition_number",
}
# Path-shape features (no map values needed, only the map correlation length)
_SHAPE_FEATURES = {"revisit_fraction", "self_crossing_count", "heading_variance_rad2"}


@dataclass(frozen=True)
class Scenario:
    """
    One prediction scenario.

    Parameters
    ----------
    speed : float
        Vehicle speed [m/s], > 0.
    duration : float
        Trajectory duration [s], > 0. Path length is ``speed * duration``.
    sigma_init : float
        Initial position uncertainty, 1-sigma per axis [m], > 0.
    ins_drift_rate : float
        INS position drift rate [m/s] (sweep v2: 0.0139 .. 0.556).
    trajectory_type : str
        Trajectory family flown by the 3DOF vehicle: ``star``, ``lawnmower``,
        ``transect``, ``random_waypoints``, ``figure8`` or ``dubins``.
    heading_deg : float
        Initial heading [deg].
    turn_rate_max_deg_s : float
        Vehicle turn-rate limit [deg/s] (sweep v2 used 10).
    dt : float
        Time step [s].
    seed : int
        Seed for families with random waypoints.
    """

    speed: float
    duration: float
    sigma_init: float
    ins_drift_rate: float = DEFAULT_INS_DRIFT_RATE
    trajectory_type: str = "star"
    heading_deg: float = 0.0
    turn_rate_max_deg_s: float = 10.0
    dt: float = 1.0
    seed: int = 0

    @property
    def total_distance(self) -> float:
        """Path length [m]."""
        return self.speed * self.duration


def scenario_trajectory(sc: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """
    Fly the scenario with the 3DOF vehicle, as sweep v2 does.

    Returns
    -------
    positions : ndarray, shape (N, 2)
        Positions [m], origin-centred (east, north).
    times : ndarray, shape (N,)
        Time stamps [s].
    """
    from geo_fixability.vehicle import TrajectorySpec, generate

    pos, _hdg, t = generate(TrajectorySpec(
        family=sc.trajectory_type, speed=sc.speed, path_length=sc.total_distance,
        omega_max_deg_s=sc.turn_rate_max_deg_s, dt=sc.dt,
        heading_deg=sc.heading_deg, seed=sc.seed,
    ))
    return pos, t


def needs_trajectory(feature_names: list[str]) -> bool:
    """True if any feature requires flying the trajectory over the field."""
    return any(f in _PATH_FEATURES for f in feature_names)


def feature_row(
    feature_names: list[str],
    map_metrics: dict[str, float],
    sc: Scenario,
    *,
    dx: float,
    field: np.ndarray | None = None,
    sigma_meas: float | None = None,
    positions: np.ndarray | None = None,
    times: np.ndarray | None = None,
) -> np.ndarray:
    """
    Assemble one model input row in the order of ``feature_names``.

    Parameters
    ----------
    feature_names : list[str]
        The model's input columns, from ``model_meta.json``.
    map_metrics : dict
        Output of ``map_information_content`` for the terrain.
    sc : Scenario
        Trajectory and navigation settings.
    dx : float
        Map pixel size [m].
    field : ndarray, optional
        Normalised terrain (zero-mean, unit-variance), origin at its centre.
        Required for path features such as ``cumulative_fim_trace``.
    sigma_meas : float, optional
        Measurement noise [field units]. Required for path features.
    positions, times : ndarray, optional
        Precomputed trajectory; flown from ``sc`` if omitted.

    Returns
    -------
    ndarray, shape (len(feature_names),)

    Raises
    ------
    KeyError
        If a feature name is unknown, so a model/feature mismatch fails loudly.
    ValueError
        If the model was trained on one-hot families that exclude
        ``sc.trajectory_type``, or path features are needed without a field.
    """
    shape_cols = [f for f in feature_names if f.startswith(TRAJ_SHAPE_PREFIX)]
    if shape_cols and TRAJ_SHAPE_PREFIX + sc.trajectory_type not in shape_cols:
        known = [c.removeprefix(TRAJ_SHAPE_PREFIX) for c in shape_cols]
        raise ValueError(
            f"Model was trained on trajectory families {known}; got {sc.trajectory_type!r}"
        )

    values: dict[str, float] = {
        "speed_m_s": sc.speed,
        "total_distance_m": sc.total_distance,
        "sigma_init_m": sc.sigma_init,
        "duration_s": sc.duration,
        "ins_drift_rate": sc.ins_drift_rate,
        "dx_m": dx,
    }
    lam = map_metrics.get("correlation_length_m", float("nan"))
    values["effective_dof"] = sc.total_distance / lam if lam and lam > 0 else float("nan")

    if needs_trajectory(feature_names):
        if field is None or sigma_meas is None:
            raise ValueError("field and sigma_meas are required for path features")
        if positions is None or times is None:
            positions, times = scenario_trajectory(sc)
        values.update(trajectory_map_features(positions, times, field, dx, sigma_meas))
    if any(f in _SHAPE_FEATURES for f in feature_names):
        if positions is None or times is None:
            positions, times = scenario_trajectory(sc)
        values.update(path_geometry_features(positions, lam))
        values["heading_variance_rad2"] = trajectory_features(positions, times)["heading_variance_rad2"]

    row = np.empty(len(feature_names))
    for i, name in enumerate(feature_names):
        if name.startswith(TRAJ_SHAPE_PREFIX):
            row[i] = float(name == TRAJ_SHAPE_PREFIX + sc.trajectory_type)
        elif name in values:
            row[i] = values[name]
        elif name in map_metrics:
            row[i] = map_metrics[name]
        else:
            raise KeyError(f"Don't know how to compute model feature {name!r}")
    return row
