"""
Runtime benchmark of every pipeline stage (issue #15).

Reports best-of-k wall time per stage across map sizes, trajectory lengths and
particle counts, plus the map-wide screening case (many start points on one
map), and writes a CSV and a markdown table.

Usage
-----
    uv run benchmark-runtime --outdir data/analysis/runtime
    uv run benchmark-runtime --quick
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from geo_fixability.features import extract_all_features
from geo_fixability.filtering import particle_filter
from geo_fixability.mapping import generate_field_spectral
from geo_fixability.mapcache import prepare_map
from geo_fixability.metrics import map_information_content
from geo_fixability.navigation import compute_field_gradients, pcrb_trajectory
from geo_fixability.trajectory import ins_error_model, sigma_a_for_drift
from geo_fixability.vehicle import TrajectorySpec, generate


def _best(f, k: int) -> float:
    best = float("inf")
    for _ in range(k):
        t0 = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t0)
    return best


def _peak_rss_mb() -> float:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="data/analysis/runtime")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    npixes = [512, 2048] if args.quick else [512, 1024, 2048, 4096]
    steps_list = [600, 3600] if args.quick else [600, 1800, 3600]
    particles = [500, 2000] if args.quick else [500, 2000, 5000]
    k = args.repeats
    dx, speed, sm = 25.0, 5.0, 0.1
    sigma_a, Q2 = sigma_a_for_drift(0.1388)
    F, Q4 = ins_error_model(sigma_a, 1.0)
    P0 = np.eye(2) * 250.0 ** 2

    rows = []

    def rec(stage, seconds, **kw):
        rows.append({"stage": stage, "seconds": seconds, **kw})
        print(f"{stage:28s} {kw}  {seconds * 1e3:9.2f} ms")

    for npix in npixes:
        np.random.seed(0)
        t_gen = _best(lambda: generate_field_spectral((npix, npix), beta=2.0, correlation_length=1000.0 / dx), 1)
        field = generate_field_spectral((npix, npix), beta=2.0, correlation_length=1000.0 / dx)
        rec("map_generation", t_gen, npix=npix)
        rec("gradients", _best(lambda: compute_field_gradients(field, dx), k), npix=npix)
        rec("map_metrics", _best(lambda: map_information_content(field, dx, sm), k), npix=npix)
        extent = npix * dx
        for steps in steps_list:
            pos, _, t = generate(TrajectorySpec("star", speed=speed, path_length=speed * steps))
            if np.abs(pos).max() > 0.45 * extent:
                continue
            rec("trajectory_3dof", _best(lambda: generate(TrajectorySpec("star", speed=speed, path_length=speed * steps)), k), npix=npix, steps=steps)
            rec("features_all", _best(lambda: extract_all_features(pos, t, field, dx, sm), k), npix=npix, steps=steps)
            rec("pcrb_fixed_q", _best(lambda: pcrb_trajectory(pos, field, dx, sm, P0, Q2), k), npix=npix, steps=steps)
            rec("pcrb_ins4", _best(lambda: pcrb_trajectory(pos, field, dx, sm, P0, Q4, F=F), k), npix=npix, steps=steps)
            for m in particles:
                rec("pf_one_trial_ins4", _best(lambda: particle_filter(pos, t, field, dx, sm, P0, Q4, n_particles=m, seed=1, F=F), 1),
                    npix=npix, steps=steps, particles=m)

    # Surrogate inference (model of the same size as the paper's XGBoost)
    try:
        from xgboost import XGBRegressor

        rng = np.random.default_rng(0)
        X = rng.normal(size=(5000, 12))
        y = X[:, 0] + 0.1 * rng.normal(size=5000)
        mdl = XGBRegressor(n_estimators=500, max_depth=6).fit(X, y)
        rec("xgb_predict_1row", _best(lambda: mdl.predict(X[:1]), k * 5))
        rec("xgb_predict_10k_rows_per_row", _best(lambda: mdl.predict(np.repeat(X, 2, axis=0)), k) / 10000)
    except Exception as exc:  # pragma: no cover
        print("xgboost benchmark skipped:", exc)

    # Map-wide screening: PCRB for a grid of start points on one 2048 map
    npix = 2048
    np.random.seed(0)
    field = generate_field_spectral((npix, npix), beta=2.0, correlation_length=1000.0 / dx)
    pos0, _, t0 = generate(TrajectorySpec("transect", speed=speed, path_length=speed * 600))
    starts = np.stack(np.meshgrid(np.linspace(-15000, 15000, 10), np.linspace(-15000, 15000, 10)), -1).reshape(-1, 2)
    tg = _best(lambda: [pcrb_trajectory(pos0 + s, field, dx, sm, P0, Q4, F=F) for s in starts], 1)
    rec("screen_pcrb_per_start", tg / len(starts), npix=npix, steps=601, n_starts=len(starts))
    tf = _best(lambda: [extract_all_features(pos0 + s, t0, field, dx, sm) for s in starts[:10]], 1)
    rec("screen_features_per_start", tf / 10, npix=npix, steps=601)

    # Same screen with the per-map work done once (#58): one-off setup cost
    # reported separately from the per-path cost.
    rec("screen_map_setup_once", _best(lambda: prepare_map(field, dx), k), npix=npix)
    pm = prepare_map(field, dx)
    tg = _best(lambda: [pcrb_trajectory(pos0 + s, field, dx, sm, P0, Q4, F=F, gradients=pm.gradients) for s in starts], 1)
    rec("screen_pcrb_per_start_cached", tg / len(starts), npix=npix, steps=601, n_starts=len(starts))
    tf = _best(lambda: [extract_all_features(pos0 + s, t0, field, dx, sm, gradients=pm.gradients, map_base=pm.base)
                        for s in starts], 1)
    rec("screen_features_per_start_cached", tf / len(starts), npix=npix, steps=601, n_starts=len(starts))

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out / "runtime_benchmark.csv", index=False)
    meta = {
        "host": platform.node(), "machine": platform.machine(), "processor": platform.processor(),
        "cpus": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__,
        "peak_rss_mb": _peak_rss_mb(), "single_threaded_per_stage": True,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "runtime_meta.json").write_text(json.dumps(meta, indent=2))
    with (out / "runtime_benchmark.md").open("w") as fh:
        fh.write(f"Hardware: {meta}\n\n")
        d = df.assign(ms=(df.seconds * 1e3).round(3)).drop(columns="seconds").fillna("")
        fh.write("| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n")
        for _, r in d.iterrows():
            fh.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
