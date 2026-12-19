"""
Space-filling scenario designs for sweeps and PF campaigns (issue #14).

Why not a full factorial: the legacy 573,440-scenario grid spent most of its
budget on combinations that were degenerate (map size capped, correlation
length clamped) and, because the star arm was set by map size, did not fly the
requested speed x duration at all. This module builds a scrambled Sobol design
over the continuous scenario parameters and a discrete set of map cells, then
rejects infeasible combinations up front instead of silently altering them.

Design rules
------------
* **Maps.** A map cell is ``(beta, correlation_length, dx)``. Each cell has
  ``realizations`` independent maps with deterministic ``map_seed`` values, and
  every map in a cell has the same fixed size (``map_npix_fixed``). Scenarios
  on the same map are therefore paired (same terrain, different trajectory /
  sensor / INS), and map-seed holdouts (#16) are meaningful.
* **Trajectory.** The star arm is ``D = speed * duration / 16`` so the flown
  path matches the request (``star_from_duration=True``).
* **Feasibility.** A scenario is rejected if its star (span ``2 D``) does not
  fit inside the cell map with a margin, or if the cell map would need more
  than ``max_map_npix`` pixels, or if ``lambda_c / dx`` is under 2 pixels or
  over ``npix / 10`` (not resolvable).
* **Trajectory family.** With ``trajectory_families`` set, the family is a
  random permutation of an equal allocation, drawn from its own generator, so
  it is balanced and independent of every other input (#62).
  ``family_draw: legacy_sobol`` restores the earlier draw, which confounded
  family with the first continuous key, and exists only to regenerate runs
  made before the fix.
* **Seeds.** ``map_seed`` depends only on (cell, realization); ``noise_seed``
  is unique per scenario. Both are recorded in every output row.
* **Anisotropy (#32).** ``anisotropy_ratio`` and ``anisotropy_angle_deg`` may
  be given as ``discrete`` keys; they become part of the map cell and its
  seed. Feasibility uses the major-axis correlation length
  ``lambda * sqrt(r)`` for map size and the minor ``lambda / sqrt(r)`` for
  resolution. Without them the design and its seeds are unchanged.

Config section
--------------
::

    design:
      type: sobol
      n: 20000                 # scenarios requested before rejection (power of 2 not required)
      seed: 2027
      realizations: 4
      max_map_npix: 2048
      margin: 1.25             # map side >= margin * star span (2 D)
      continuous:              # [low, high, scale]
        sigma_init:     [10, 2000, log]
        speed:          [1, 30, log]
        duration:       [300, 3600, log]
        ins_drift_rate: [0.0139, 0.556, log]     # 50 m/hr .. 2 km/hr
        sigma_meas:     [0.005, 1.0, log]
      discrete:
        beta:               [0.7, 1.3, 2.0, 2.7, 3.5]
        correlation_length: [100, 300, 1000, 2500, 4500]
        dx:                 [5, 10, 25, 50, 100, 250]
    fixed:
      dt: 1.0
      trajectory_type: star
"""

from __future__ import annotations

import math
import zlib
from dataclasses import fields

import numpy as np

from geo_fixability.pipeline import ScenarioParams, _round_up_to_multiple

_N_ARMS = 8
_ANISO_KEYS = ("anisotropy_ratio", "anisotropy_angle_deg")


def _cell_seed(beta: float, lam: float, dx: float, r: int, base: int, extra: tuple = ()) -> int:
    key = f"{base}|{beta:.6g}|{lam:.6g}|{dx:.6g}|{r}"
    if extra:                                   # anisotropic cells (#32); isotropic seeds unchanged
        key += "|" + "|".join(f"{v:.6g}" for v in extra)
    key = key.encode()
    return zlib.crc32(key) & 0x7FFFFFFF


def _scale(u: np.ndarray, lo: float, hi: float, kind: str) -> np.ndarray:
    if kind == "log":
        return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    if kind == "lin":
        return lo + u * (hi - lo)
    raise ValueError(f"unknown scale {kind!r}")


def _subset_mask(subset: dict | None, vals: dict[str, np.ndarray], ok: np.ndarray) -> np.ndarray:
    """
    Rows of the full Sobol design to keep.

    ``subset = {"n": 4096, "extra": [{"column": "sigma_meas", "min": 0.3, "n": 600}]}``
    keeps Sobol indices below ``n`` (a balanced prefix when ``n`` is a power
    of two) and, for each ``extra`` entry, the first ``n`` feasible later
    indices whose ``column`` lies in ``[min, max]``. ``None`` keeps everything.
    """
    n_total = len(ok)
    if not subset:
        return np.ones(n_total, dtype=bool)
    n_prefix = int(subset.get("n", n_total))
    keep = np.arange(n_total) < n_prefix
    for extra in subset.get("extra", []) or []:
        v = vals[extra["column"]]
        cand = ok & ~keep & (v >= float(extra.get("min", -np.inf))) & (v <= float(extra.get("max", np.inf)))
        keep[np.where(cand)[0][: int(extra["n"])]] = True
    return keep


def sobol_design(design: dict, fixed: dict | None = None) -> tuple[list[ScenarioParams], dict]:
    """
    Build a feasible Sobol scenario list.

    Returns
    -------
    scenarios : list[ScenarioParams]
    report : dict
        Counts requested / accepted / rejected by reason, map cells and sizes.
    """
    from scipy.stats import qmc

    fixed = dict(fixed or {})
    cont: dict = design["continuous"]
    disc: dict = design["discrete"]
    n = int(design["n"])
    seed = int(design.get("seed", 0))
    R = int(design.get("realizations", 4))
    cap = int(design.get("max_map_npix", 2048))
    margin = float(design.get("margin", 1.25))

    cont_keys = list(cont)
    disc_keys = list(disc)
    dim = len(cont_keys) + len(disc_keys) + 1  # +1 for realization
    u = qmc.Sobol(d=dim, scramble=True, seed=seed).random(n)

    vals: dict[str, np.ndarray] = {}
    for j, k in enumerate(cont_keys):
        lo, hi, kind = cont[k]
        vals[k] = _scale(u[:, j], float(lo), float(hi), str(kind))
    off = len(cont_keys)
    for j, k in enumerate(disc_keys):
        choices = np.asarray(disc[k], dtype=float)
        vals[k] = choices[np.minimum((u[:, off + j] * len(choices)).astype(int), len(choices) - 1)]
    real = np.minimum((u[:, -1] * R).astype(int), R - 1)

    families = design.get("trajectory_families")
    vehicle_3dof = bool(families)
    if vehicle_3dof:
        from geo_fixability.vehicle import span_m

        family_draw = str(design.get("family_draw", "permutation"))
        if family_draw == "permutation":
            # Balanced and independent of every Sobol dimension (#62): a random
            # permutation of an equal allocation, from its own generator.
            fam_idx = np.random.default_rng([seed, 1]).permutation(np.arange(n) % len(families))
        elif family_draw == "legacy_sobol":
            # Pre-#62 behaviour, kept only to regenerate old runs. Dimension 0 of
            # a second scrambled Sobol sequence is strongly dependent on dimension
            # 0 of the main one, so family is confounded with the first
            # continuous key (sigma_init in sweep v2).
            fam_idx = np.minimum((qmc.Sobol(d=2, scramble=True, seed=seed + 1).random(n) * [len(families), 1])[:, 0].astype(int), len(families) - 1)
        else:
            raise ValueError(f"unknown family_draw {family_draw!r}")
        fam = np.asarray(families, dtype=object)[fam_idx]
        omega = float(design.get("turn_rate_max_deg_s", fixed.get("turn_rate_max_deg_s", 10.0)))
        span = np.array([span_m(f, v * T, v, omega) for f, v, T in zip(fam, vals["speed"], vals["duration"])])
    else:
        fam = None
        span = 2.0 * vals["speed"] * vals["duration"] / (2 * _N_ARMS)  # 2 D
    # Anisotropic maps (#32): major-axis correlation length lambda*sqrt(r),
    # minor lambda/sqrt(r). Anisotropy is part of the map cell (and its seed).
    map_keys = ["beta", "correlation_length", "dx"] + [k for k in _ANISO_KEYS if k in disc]
    stretch = np.sqrt(vals["anisotropy_ratio"]) if "anisotropy_ratio" in disc else np.ones(n)
    lam_major, lam_minor = vals["correlation_length"] * stretch, vals["correlation_length"] / stretch
    need_m = np.maximum(margin * span, 10.0 * lam_major)

    def cell_of(i: int) -> tuple:
        return tuple(float(vals[k][i]) for k in map_keys)

    # One fixed map size per cell: big enough for the largest *feasible* need in the cell.
    cell_idx: dict[tuple, list[int]] = {}
    for i in range(n):
        cell_idx.setdefault(cell_of(i), []).append(i)
    cells = sorted(cell_idx)
    cell_npix: dict[tuple, int] = {}
    reasons = {"map_too_large": 0, "lambda_unresolved": 0, "lambda_too_large": 0}
    ok = np.ones(n, dtype=bool)
    for i in range(n):
        npix_need = _round_up_to_multiple(math.ceil(need_m[i] / vals["dx"][i]), 64)
        if lam_minor[i] / vals["dx"][i] < 2.0:
            ok[i] = False
            reasons["lambda_unresolved"] += 1
        elif npix_need > cap:
            ok[i] = False
            reasons["map_too_large"] += 1
    for c in cells:
        m = np.array(cell_idx[c])
        m = m[ok[m]]
        if not len(m):
            continue
        cell_npix[c] = min(cap, _round_up_to_multiple(math.ceil(need_m[m].max() / c[2]), 64))
    for i in np.where(ok)[0]:
        if lam_major[i] / vals["dx"][i] > cell_npix[cell_of(i)] / 10.0:
            ok[i] = False
            reasons["lambda_too_large"] += 1

    valid = {f.name for f in fields(ScenarioParams)}
    base = {k: v for k, v in fixed.items() if k in valid}
    base.setdefault("trajectory_type", "star")
    base["star_from_duration"] = True
    if vehicle_3dof:
        base["vehicle_model"] = "3dof"
        heading_rng = np.random.default_rng(seed + 2)
    # Optional subset (PF campaigns): keep a prefix of the Sobol sequence plus
    # extra points from named regions. Map sizes and seeds above were fixed
    # from the full design, so every kept scenario is identical to its row in
    # the full sweep and the two can be joined on ``noise_seed``.
    keep = _subset_mask(design.get("subset"), vals, ok)
    headings = heading_rng.uniform(0.0, 360.0, int(ok.sum())) if vehicle_3dof else None
    heading_of = dict(zip(np.where(ok)[0].tolist(), headings)) if vehicle_3dof else {}

    scenarios: list[ScenarioParams] = []
    for i in np.where(ok & keep)[0]:
        c = cell_of(int(i))
        kw = dict(base)
        kw.update({k: float(vals[k][i]) for k in cont_keys + disc_keys})
        r = int(real[i])
        if vehicle_3dof:
            kw["trajectory_type"] = str(fam[i])
            kw["heading_deg"] = float(heading_of[int(i)])
        kw.update(
            realization=r,
            map_seed=_cell_seed(*c[:3], r, seed, c[3:]),
            noise_seed=seed * 1_000_003 + int(i),
            pf_seed=seed * 1_000_003 + int(i),
            seed=seed * 1_000_003 + int(i),
            map_npix_fixed=cell_npix[c],
            max_map_npix=cap,
        )
        scenarios.append(ScenarioParams(**kw))

    # Sort by map so workers can reuse maps; stable within a map.
    scenarios.sort(key=lambda p: (p.map_seed, p.map_npix_fixed, p.noise_seed))

    acc = len(scenarios)
    lam = np.array([p.correlation_length for p in scenarios])
    D = np.array([p.speed * p.duration / 16.0 for p in scenarios])
    s0 = np.array([p.sigma_init for p in scenarios])
    report = {
        "trajectory_families": (
            {f: int(sum(p.trajectory_type == f for p in scenarios)) for f in families} if vehicle_3dof else None
        ),
        "requested": n,
        "feasible": int(ok.sum()),
        "accepted": acc,
        "rejected": reasons,
        "n_map_cells": len(cell_npix),
        "n_maps": len({p.map_seed for p in scenarios}),
        "map_npix_quantiles": dict(zip(
            ["min", "median", "max"],
            [int(x) for x in np.quantile(list(cell_npix.values()), [0, 0.5, 1])],
        )) if cell_npix else {},
        "path_over_lambda_quantiles": dict(zip(
            ["p01", "p50", "p99"], [float(x) for x in np.quantile(16 * D / lam, [0.01, 0.5, 0.99])],
        )) if acc else {},
        "arm_over_lambda_quantiles": dict(zip(
            ["p01", "p50", "p99"], [float(x) for x in np.quantile(D / lam, [0.01, 0.5, 0.99])],
        )) if acc else {},
        "sigma0_over_lambda_quantiles": dict(zip(
            ["p01", "p50", "p99"], [float(x) for x in np.quantile(s0 / lam, [0.01, 0.5, 0.99])],
        )) if acc else {},
    }
    return scenarios, report
