"""
Per-map precomputation shared by every path evaluated on one map.

Map gradients and the whole-map spectral statistics depend only on the map,
so screening many candidate paths on one map should pay for them once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geo_fixability.metrics import map_base_metrics, map_information_content
from geo_fixability.navigation import compute_field_gradients


@dataclass(frozen=True)
class PreparedMap:
    """
    A map with its one-off derived quantities.

    Attributes
    ----------
    field : ndarray, shape (ny, nx)
        Scalar field (zero-mean, unit-variance).
    dx : float
        Pixel size [m/pixel].
    gradients : tuple of ndarray
        ``(gx, gy)`` east and north gradients [field_units/m].
    base : dict
        Output of :func:`geo_fixability.metrics.map_base_metrics`.
    """

    field: np.ndarray
    dx: float
    gradients: tuple[np.ndarray, np.ndarray]
    base: dict[str, float]

    def metrics(self, sigma_meas: float) -> dict[str, float]:
        """Map information metrics for a measurement noise level [field units]."""
        return map_information_content(None, dx=self.dx, sigma_meas=sigma_meas, base=self.base)


def prepare_map(field: np.ndarray, dx: float) -> PreparedMap:
    """
    Compute gradients and map-level statistics once for a map.

    Parameters
    ----------
    field : ndarray, shape (ny, nx)
        Scalar field (zero-mean, unit-variance).
    dx : float
        Pixel size [m/pixel], > 0.

    Returns
    -------
    PreparedMap
        Pass ``.gradients`` to :func:`geo_fixability.navigation.pcrb_trajectory`
        and ``.gradients`` / ``.base`` to
        :func:`geo_fixability.features.extract_all_features`.
    """
    return PreparedMap(
        field=field,
        dx=float(dx),
        gradients=compute_field_gradients(field, dx),
        base=map_base_metrics(field),
    )
