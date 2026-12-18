"""
Ziv-Zakai bound prototype on the static map-matching problem (#29).

For 1-D and 2-D offsets on synthetic maps, sweeps the prior size, the
measurement noise and the path length across the ambiguity threshold and
compares, case by case:

* the local bound (Bayesian Cramér-Rao);
* the extended Ziv-Zakai bound;
* the exact minimum mean-square error from a grid of offsets (the reference);
* a bootstrap particle filter on the same problem.

Usage::

    uv run zzb-prototype --outdir data/analysis_m3/zzb
"""

from __future__ import annotations

import argparse
import itertools
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from geo_fixability.bounds import static_bcrb, static_grid_mmse, ziv_zakai_bound
from geo_fixability.filtering import particle_filter
from geo_fixability.mapping import generate_field_spectral

LAMBDA_M = 1000.0      # map correlation length [m]
DX = 25.0              # pixel size [m]
NPIX = 2048            # 51.2 km map
N_MEAS = 50            # measurements along the path
MAX_GRID = 1401        # grid points per axis for the exact reference (2-D)

_FIELDS: dict[tuple[float, int], np.ndarray] = {}


def _field(beta: float, seed: int) -> np.ndarray:
    if (beta, seed) not in _FIELDS:
        np.random.seed(seed)
        _FIELDS[(beta, seed)] = generate_field_spectral((NPIX, NPIX), beta=beta, correlation_length=LAMBDA_M / DX)
    return _FIELDS[(beta, seed)]


def path(length_m: float, n: int = N_MEAS) -> np.ndarray:
    """An L-shaped path (east leg, then north leg) of total length ``length_m`` [m], centred on the origin."""
    s = np.linspace(0.0, length_m, n)
    half = length_m / 2.0
    pos = np.column_stack([np.minimum(s, half), np.maximum(s - half, 0.0)])
    return pos - pos.mean(axis=0)


def _pf_errors(field: np.ndarray, pos: np.ndarray, sigma_meas: float, sigma_init: float, dim: int,
               n_trials: int, n_particles: int, seed: int) -> np.ndarray:
    """Final errors of the bootstrap PF, each trial at a different true offset drawn from the prior."""
    rng = np.random.default_rng(seed)
    P0 = np.diag([sigma_init ** 2, sigma_init ** 2 if dim == 2 else 1e-6])
    Q = np.eye(2) * 1e-6
    errs = []
    for i in range(n_trials):
        off = np.zeros(2)
        off[:dim] = rng.standard_normal(dim) * sigma_init
        try:
            r = particle_filter(pos + off, np.arange(len(pos), dtype=float), field, DX, sigma_meas, P0, Q,
                                n_particles=n_particles, seed=seed * 100_003 + i, roughening=0.05)
        except Exception:                                   # path left the map
            continue
        errs.append(r["error_trajectory"][-1][:dim])
    return np.array(errs)


def run_case(case: dict) -> dict:
    t0 = time.perf_counter()
    field = _field(case["beta"], case["map_seed"])
    dim, sm = case["dim"], case["sigma_meas"]
    s0 = case["s0_over_lambda"] * LAMBDA_M
    pos = path(case["path_over_lambda"] * LAMBDA_M)
    seed = case["case_id"]
    b = static_bcrb(field, DX, pos, sm, s0, dim=dim, seed=seed)
    z = ziv_zakai_bound(field, DX, pos, sm, s0, dim=dim, n_x=case["zzb_samples"], seed=seed)
    t_zzb = time.perf_counter() - t0
    # 2-D: also let the look-alike offset lie off the axis being bounded.
    zp = ziv_zakai_bound(field, DX, pos, sm, s0, dim=dim, n_x=case["zzb_samples"], n_perp=case["zzb_perp"],
                         seed=seed) if dim == 2 else z
    per_axis = b["rms_m"] / np.sqrt(dim)
    max_grid = MAX_GRID if dim == 2 else 200_001
    spacing = max(per_axis / 3.0, 2 * 5.0 * s0 / (max_grid - 1))
    g = static_grid_mmse(field, DX, pos, sm, s0, spacing=spacing, dim=dim, n_trials=case["n_trials"], seed=seed)
    e = _pf_errors(field, pos, sm, s0, dim, case["pf_trials"], case["n_particles"], seed)
    return {
        **case, "sigma_init_m": s0,
        "prior_rms_m": s0 * np.sqrt(dim),
        "bcrb_rms_m": b["rms_m"], "zzb_rms_m": z["rms_m"], "zzb_perp_rms_m": zp["rms_m"],
        "mmse_rms_m": g["rms_m"],
        "mmse_median_radial_m": g["median_radial_m"], "mmse_posterior_rms_m": g["posterior_rms_m"],
        "pf_rms_m": float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))) if len(e) else np.nan,
        "pf_median_radial_m": float(np.median(np.linalg.norm(e, axis=1))) if len(e) else np.nan,
        "grid_spacing_m": spacing, "grid_resolved": bool(spacing <= per_axis / 2.0), "n_grid": g["n_grid"],
        "zzb_seconds": t_zzb, "runtime_s": time.perf_counter() - t0,
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per dimension and prior size: how far each bound sits from the exact MMSE."""
    d = df[df["grid_resolved"]].copy()
    for name in ("bcrb", "zzb", "zzb_perp", "pf"):
        d[f"{name}_over_mmse"] = d[f"{name}_rms_m"] / d["mmse_rms_m"]
    d["ambiguous"] = d["mmse_rms_m"] > 1.5 * d["bcrb_rms_m"]
    return d.groupby(["dim", "s0_over_lambda"]).agg(
        n=("zzb_over_mmse", "size"),
        frac_ambiguous=("ambiguous", "mean"),
        bcrb_over_mmse_median=("bcrb_over_mmse", "median"),
        bcrb_over_mmse_min=("bcrb_over_mmse", "min"),
        zzb_over_mmse_median=("zzb_over_mmse", "median"),
        zzb_over_mmse_min=("zzb_over_mmse", "min"),
        zzb_over_mmse_max=("zzb_over_mmse", "max"),
        zzb_perp_over_mmse_median=("zzb_perp_over_mmse", "median"),
        zzb_perp_over_mmse_max=("zzb_perp_over_mmse", "max"),
        pf_over_mmse_median=("pf_over_mmse", "median"),
    ).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="data/analysis_m3/zzb")
    ap.add_argument("--n-trials", type=int, default=200, help="Trials of the exact grid reference.")
    ap.add_argument("--pf-trials", type=int, default=100)
    ap.add_argument("--n-particles", type=int, default=10_000)
    ap.add_argument("--zzb-samples", type=int, default=256)
    ap.add_argument("--zzb-perp", type=int, default=9, help="Off-axis test offsets per separation (2-D).")
    ap.add_argument("--workers", type=int, default=8, help="Each 2-D case holds a grid of up to ~0.4 GB.")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    grid = {
        "dim": [1, 2], "beta": [2.0, 3.0], "map_seed": [11, 12],
        "path_over_lambda": [0.5, 2.0, 8.0], "sigma_meas": [0.1, 0.3, 1.0],
        "s0_over_lambda": [0.03, 0.1, 0.3, 1.0, 3.0],
    }
    if args.quick:
        grid |= {"beta": [2.0], "map_seed": [11], "path_over_lambda": [2.0], "sigma_meas": [0.3]}
    cases = [dict(zip(grid, v)) | {"case_id": i, "n_trials": args.n_trials, "pf_trials": args.pf_trials,
                                   "n_particles": args.n_particles, "zzb_samples": args.zzb_samples,
                                   "zzb_perp": args.zzb_perp}
             for i, v in enumerate(itertools.product(*grid.values()))]
    cases.sort(key=lambda c: (c["beta"], c["map_seed"]))            # workers reuse maps
    print(f"{len(cases)} cases")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(run_case, cases, chunksize=4))
    print(f"done in {time.time() - t0:.0f} s")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("case_id")
    df.to_csv(out / "zzb_cases.csv", index=False)
    summ = summarize(df)
    summ.to_csv(out / "zzb_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"{int((~df.grid_resolved).sum())} cases excluded (reference grid too coarse)")
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
