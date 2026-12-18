"""
Particle-count and roughening study for the PF campaign (#25).

Runs a stratified sample of campaign scenarios under several filter settings
and reports how PF error, consistency (NEES) and convergence change.

Usage::

    uv run pf-tuning --config configs/pf_campaign_v2.yaml --outdir data/pf_tuning
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from geo_fixability.pipeline import load_sweep_config, run_scenario
from geo_fixability.trajectory import sigma_a_for_drift

# (n_particles, roughening). Particle sweep at the default roughening, then a
# roughening sweep at the default particle count.
DEFAULT_GRID = [(500, 0.05), (1000, 0.05), (2000, 0.05), (5000, 0.05), (10000, 0.05),
                (2000, 0.0), (2000, 0.02), (2000, 0.1)]


def _run(args: tuple[dict, int, float, int]) -> dict:
    pd_, m, rough, n_mc = args
    sigma_a, Q = sigma_a_for_drift(pd_["ins_drift_rate"], eval_time=3600.0, dt=pd_["dt"])
    t0 = time.perf_counter()
    res = run_scenario({**pd_, "run_pf": True, "n_particles": m, "pf_roughening": rough, "n_pf_mc": n_mc},
                       sigma_a=sigma_a, Q=Q)
    res["runtime_s"] = time.perf_counter() - t0
    return res


def stratified_sample(scenarios: list, per_stratum: int, seed: int = 0) -> list:
    """Equal numbers from each tercile cell of (sigma_init, sigma_meas, path length / correlation length)."""
    s0 = np.array([p.sigma_init for p in scenarios])
    sm = np.array([p.sigma_meas for p in scenarios])
    pl = np.array([p.speed * p.duration / p.correlation_length for p in scenarios])
    cell = sum(np.digitize(v, np.quantile(v, [1 / 3, 2 / 3])) * 3 ** i for i, v in enumerate((s0, sm, pl)))
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for c in np.unique(cell):
        ix = np.where(cell == c)[0]
        picked += rng.choice(ix, min(per_stratum, len(ix)), replace=False).tolist()
    return [scenarios[i] for i in sorted(picked)]


def summarize(df: pd.DataFrame, ref: tuple[int, float]) -> pd.DataFrame:
    """Per-setting summary, with error relative to the reference setting on the same scenarios."""
    df = df[df.status == "ok"].copy()
    df["ratio"] = df.pf_final_cep_m / df.final_cep_m
    key = ["pf_n_particles", "pf_roughening"]
    refdf = df[(df.pf_n_particles == ref[0]) & (df.pf_roughening == ref[1])].set_index("noise_seed")
    rows = []
    for (m, r), g in df.groupby(key):
        g = g.set_index("noise_seed")
        common = g.index.intersection(refdf.index)
        rel = g.loc[common, "pf_final_cep_m"] / refdf.loc[common, "pf_final_cep_m"]
        steps = g.duration / g.dt
        rows.append({
            "n_particles": int(m), "roughening": float(r), "n_scenarios": len(g),
            "median_pf_over_pcrb": float(g.ratio.median()),
            "p90_pf_over_pcrb": float(g.ratio.quantile(0.9)),
            "frac_within_1.5x_of_pcrb": float((g.ratio < 1.5).mean()),
            "mean_convergence_rate": float(g.pf_convergence_rate.mean()),
            "median_nees": float(g.pf_nees_final.median()),
            "frac_nees_below_3": float((g.pf_nees_final < 3).mean()),
            "median_cep_vs_reference": float(rel.median()),
            "p90_cep_vs_reference": float(rel.quantile(0.9)),
            "ms_per_trial_per_1000_steps": float((g.runtime_s / g.pf_n_mc.astype(float) / steps * 1e6).median()),
        })
    return pd.DataFrame(rows).sort_values(["roughening", "n_particles"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", default="data/pf_tuning")
    ap.add_argument("--per-stratum", type=int, default=3, help="Scenarios per tercile cell (27 cells).")
    ap.add_argument("--n-mc", type=int, default=20)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    scenarios, _ = load_sweep_config(args.config)
    sample = stratified_sample(scenarios, args.per_stratum)
    jobs = [(asdict(replace(p)), m, r, args.n_mc) for p in sample for m, r in DEFAULT_GRID]
    # Longest jobs first so the pool stays balanced.
    jobs.sort(key=lambda j: -j[1] * j[0]["duration"])
    print(f"{len(sample)} scenarios x {len(DEFAULT_GRID)} settings x {args.n_mc} trials = {len(jobs)} jobs")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_run, jobs, chunksize=1))
    print(f"done in {time.time() - t0:.0f} s")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "pf_tuning_runs.csv.gz", index=False)
    summ = summarize(df, ref=(max(m for m, _ in DEFAULT_GRID), 0.05))
    summ.to_csv(out / "pf_tuning_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.round(3).to_string(index=False))

    # By initial-uncertainty regime, at the reference roughening.
    d = df[(df.status == "ok") & (df.pf_roughening == 0.05)].copy()
    d["ratio"] = d.pf_final_cep_m / d.final_cep_m
    d["s0_over_lambda"] = pd.cut(d.sigma_init / d.correlation_length_m, [0, 0.03, 0.3, 1, np.inf])
    by = d.groupby(["s0_over_lambda", "pf_n_particles"], observed=True).agg(
        n=("ratio", "size"), median_pf_over_pcrb=("ratio", "median"),
        convergence=("pf_convergence_rate", "mean"), median_nees=("pf_nees_final", "median")).reset_index()
    by.to_csv(out / "pf_tuning_by_sigma0.csv", index=False)
    print(by.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
