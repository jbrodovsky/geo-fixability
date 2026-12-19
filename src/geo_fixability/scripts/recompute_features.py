"""
Recompute path features for an existing sweep without rerunning the bounds (#31).

Every scenario's map and true path are rebuilt from the design seeds
(:func:`geo_fixability.pipeline.build_scenario`) and the feature extractor is
run again, so feature columns added after a sweep ran (geometry and
directional-information features, measured map anisotropy) can be joined to
it on ``noise_seed``. Before anything is written the stored
``cumulative_fim_trace`` and ``gradient_rms`` are compared with the recomputed
ones; a mismatch beyond ``--tol`` aborts, since it would mean the rebuilt
scenarios are not the ones in the sweep.

Usage::

    uv run recompute-features --sweep runs/<run>/merged.csv.gz --config configs/sweep_v2_traj.yaml \\
        --out runs/<run>/features_v3.csv.gz
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from geo_fixability.features import extract_all_features
from geo_fixability.pipeline import GEOMETRY_COLUMNS, build_scenario, load_sweep_config

CHECK = ("cumulative_fim_trace", "gradient_rms")
NEW = (*GEOMETRY_COLUMNS, "anisotropy_index", "major_axis_deg")


def _one_map(jobs: list[dict]) -> list[dict]:
    rows = []
    for params in jobs:
        g = build_scenario(params)
        f = extract_all_features(g.positions, g.times, g.field, params["dx"], params["sigma_meas"],
                                 gradients=g.prepared.gradients, map_base=g.prepared.base)
        rows.append({"noise_seed": params["noise_seed"], **{k: float(f[k]) for k in (*CHECK, *NEW)}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", required=True, help="Merged sweep output with noise_seed.")
    ap.add_argument("--config", required=True, help="The sweep's config (rebuilds the scenarios).")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-9, help="Max relative mismatch on the check columns.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    sweep = pd.read_csv(args.sweep, low_memory=False)
    sweep = sweep[sweep.status == "ok"]
    scenarios, _ = load_sweep_config(args.config)
    by_seed = {p.noise_seed: asdict(p) for p in scenarios}
    seeds = sweep.noise_seed.tolist()[: args.limit]
    per_map: dict[int, list[dict]] = {}
    for s in seeds:
        per_map.setdefault(by_seed[s]["map_seed"], []).append(by_seed[s])
    batches = sorted(per_map.values(), key=len, reverse=True)
    print(f"{len(seeds)} scenarios on {len(batches)} maps")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [r for batch in ex.map(_one_map, batches, chunksize=1) for r in batch]
    print(f"done in {time.time() - t0:.0f} s")
    new = pd.DataFrame(rows)
    m = sweep[["noise_seed", *CHECK]].merge(new, on="noise_seed", suffixes=("_stored", ""))
    for c in CHECK:
        rel = np.abs(m[c] / m[f"{c}_stored"] - 1)
        print(f"  {c}: max relative mismatch {rel.max():.2e}")
        if not rel.max() <= args.tol:
            raise SystemExit(f"{c} does not reproduce the stored sweep (max rel {rel.max():.2e}); not writing.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    new[["noise_seed", *NEW]].to_csv(args.out, index=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
