"""
Particle-count scaling on scenarios the campaign filter did not converge on (#28).

Separates two reasons a particle filter misses the bound when the prior is
wide compared with the map correlation length:

* **filter failure**: too few particles to keep one near the truth, so the
  error keeps falling as particles are added;
* **true ambiguity**: the posterior itself is multimodal, so the error does
  not improve however many particles are used.

Scenarios are drawn from a merged campaign file, a fixed number per
``sigma_init / lambda`` band, among those whose campaign convergence rate was
below ``--max-convergence``, and rerun at each particle count.

Usage::

    uv run pf-scaling --csv data/analysis_pf/campaign_rebased.csv.gz \\
        --config configs/pf_campaign_v2.yaml --outdir data/analysis_m3/pf_scaling
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from geo_fixability.pipeline import load_sweep_config, run_scenario
from geo_fixability.trajectory import sigma_a_for_drift

BANDS = [0.03, 0.1, 0.3, 1.0, 3.0]
DEFAULT_PARTICLES = [2_000, 10_000, 50_000, 200_000]


def band_labels(edges: list[float] = BANDS) -> list[str]:
    """Labels of the ``sigma_init / lambda`` bands ``[e_i, e_{i+1})`` and the open last band."""
    return [f"[{a:g}, {b:g})" for a, b in zip(edges[:-1], edges[1:])] + [f"[{edges[-1]:g}, inf)"]


def select_scenarios(rows: pd.DataFrame, per_band: int, max_convergence: float, max_steps: int,
                     seed: int = 0) -> pd.DataFrame:
    """
    Pick non-converged campaign scenarios, ``per_band`` from each prior-size band.

    Parameters
    ----------
    rows : DataFrame
        Merged campaign rows.
    per_band : int
        Scenarios per ``sigma_init / lambda`` band.
    max_convergence : float
        Keep scenarios whose campaign ``pf_convergence_rate`` is below this.
    max_steps : int
        Keep scenarios with at most this many time steps (bounds the cost).
    seed : int
        Seed of the random choice within a band.

    Returns
    -------
    DataFrame
        Selected rows with ``s0_over_lambda`` and ``band`` columns.
    """
    d = rows.copy()
    d["s0_over_lambda"] = d["sigma_init"] / d["correlation_length_m"]
    d = d[(d["s0_over_lambda"] >= BANDS[0]) & (d["pf_convergence_rate"] < max_convergence)
          & (d["duration"] / d["dt"] <= max_steps)]
    labels = band_labels()
    d["band"] = [labels[i - 1] for i in np.digitize(d["s0_over_lambda"], BANDS)]
    rng = np.random.default_rng(seed)
    picked = [g.loc[rng.choice(g.index.to_numpy(), min(per_band, len(g)), replace=False)]
              for _, g in d.sort_values("noise_seed").groupby("band", sort=False)]
    return pd.concat(picked).sort_values("noise_seed")


def _run(job: tuple[dict, int, int, int]) -> dict:
    params, m, n_mc, seed_offset = job
    sigma_a, Q = sigma_a_for_drift(params["ins_drift_rate"], eval_time=3600.0, dt=params["dt"])
    t0 = time.perf_counter()
    res = run_scenario({**params, "run_pf": True, "n_particles": m, "n_particles_large": None, "n_pf_mc": n_mc,
                        "pf_seed": int(params["noise_seed"]) + seed_offset}, sigma_a=sigma_a, Q=Q)
    res["runtime_s"] = time.perf_counter() - t0
    return res


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per band and particle count: convergence, error against the bound, consistency."""
    d = df[df["status"] == "ok"].copy()
    d["ratio"] = d["pf_final_cep_m"] / d["final_cep_m"]
    d["median_ratio"] = d["pf_cep_empirical_final_m"] / d["final_cep_m"]
    return d.groupby(["band", "pf_n_particles"], sort=False).agg(
        n=("ratio", "size"),
        mean_convergence=("pf_convergence_rate", "mean"),
        frac_converged_90=("pf_convergence_rate", lambda x: float((x >= 0.9).mean())),
        median_pf_over_pcrb=("ratio", "median"),
        median_pf_median_error_over_pcrb=("median_ratio", "median"),
        median_nees=("pf_nees_final", "median"),
        frac_nees_below_3=("pf_nees_final", lambda x: float((x < 3).mean())),
        cpu_hours=("runtime_s", lambda x: float(x.sum() / 3600.0)),
    ).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="Merged PF campaign rows.")
    ap.add_argument("--config", required=True, help="Campaign config (to rebuild the scenarios).")
    ap.add_argument("--outdir", default="data/analysis_m3/pf_scaling")
    ap.add_argument("--per-band", type=int, default=12)
    ap.add_argument("--max-convergence", type=float, default=0.9)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--particles", type=int, nargs="+", default=DEFAULT_PARTICLES)
    ap.add_argument("--n-mc", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=555_000_001, help="Added to noise_seed so trials are fresh.")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    chosen = select_scenarios(pd.read_csv(args.csv, low_memory=False), args.per_band, args.max_convergence,
                              args.max_steps)
    scenarios, _ = load_sweep_config(args.config)
    by_seed = {p.noise_seed: p for p in scenarios}
    band = dict(zip(chosen["noise_seed"], chosen["band"]))
    jobs = [(asdict(by_seed[s]), m, args.n_mc, args.seed_offset) for s in chosen["noise_seed"] for m in args.particles]
    jobs.sort(key=lambda j: -j[1] * j[0]["duration"])           # longest first
    print(f"{len(chosen)} scenarios x {len(args.particles)} particle counts x {args.n_mc} trials = {len(jobs)} jobs")
    print(chosen.groupby("band", sort=False).size().to_string())
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_run, jobs, chunksize=1))
    print(f"done in {time.time() - t0:.0f} s")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["band"] = df["noise_seed"].map(band)
    df["campaign_convergence_rate"] = df["noise_seed"].map(dict(zip(chosen["noise_seed"], chosen["pf_convergence_rate"])))
    df.to_csv(out / "pf_scaling_runs.csv.gz", index=False)
    summ = summarize(df)
    summ.to_csv(out / "pf_scaling_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
