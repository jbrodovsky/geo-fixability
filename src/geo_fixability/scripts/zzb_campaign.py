"""
Static Ziv-Zakai bound on the particle-filter campaign scenarios (#29).

For every campaign scenario the map and the true path are rebuilt from the
seeds (:func:`geo_fixability.pipeline.build_scenario`) and the static offset
problem of :mod:`geo_fixability.bounds` is solved on them: the path shape is
taken as known (INS drift ignored) and only the initial offset, with prior
N(0, sigma0^2 I), is estimated from the map readings along the path. Two
numbers per scenario:

* the Bayesian CRB (local, gradient based);
* the extended Ziv-Zakai bound (accounts for look-alike offsets), with
  off-axis test offsets including the information-optimal direction
  ``J^-1 a`` from the BCRB (needed on straight-ish paths, whose east and
  north information is strongly correlated). Where ZZB/BCRB exceeds ``--refine-above`` the bound
  is recomputed with ``--n-x-refine`` Monte Carlo samples, since the inner
  integral is noisy exactly where the posterior is multimodal.

ZZB/BCRB > 1 says the local bound is optimistic because of ambiguity. The
analysis (``analyze-ambiguity --zzb``) tests it as a predictor of PF
convergence against the operating envelope (path length / sigma0).

Usage::

    uv run zzb-campaign --campaign data/analysis_pf/campaign_rebased.csv.gz \\
        --config configs/pf_campaign_v2.yaml --outdir data/analysis_m3/zzb_campaign
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from geo_fixability.bounds import static_bcrb, ziv_zakai_bound
from geo_fixability.pipeline import build_scenario, load_sweep_config
from geo_fixability.scripts._batchrun import (
    add_shard_args,
    collect_rows,
    run_shard,
    shard_spec,
)


def _one(job: tuple[dict, dict]) -> dict:
    params, opt = job
    t0 = time.perf_counter()
    g = build_scenario(params)
    s0, sm, dx = params["sigma_init"], params["sigma_meas"], params["dx"]
    row = {"noise_seed": params["noise_seed"], "n_steps": len(g.positions)}
    try:
        b = static_bcrb(g.field, dx, g.positions, sm, s0, dim=2, n_x=opt["n_x_bcrb"], seed=0)
    except ValueError:                       # every prior draw leaves the map
        return {**row, "status": "bcrb_oob", "runtime_s": time.perf_counter() - t0}
    z = ziv_zakai_bound(g.field, dx, g.positions, sm, s0, dim=2, n_x=opt["n_x"], n_perp=opt["n_perp"], seed=0,
                        info=b["info"])
    n_x = opt["n_x"]
    if z["rms_m"] > opt["refine_above"] * b["rms_m"]:
        z = ziv_zakai_bound(g.field, dx, g.positions, sm, s0, dim=2, n_x=opt["n_x_refine"], n_perp=opt["n_perp"],
                            seed=1, info=b["info"])
        n_x = opt["n_x_refine"]
    return {**row, "status": "ok", "bcrb_rms_m": b["rms_m"], "bcrb_cep_m": b["cep_m"], "zzb_rms_m": z["rms_m"],
            "zzb_cep_m": z["cep_m"], "zzb_over_bcrb": z["rms_m"] / b["rms_m"], "zzb_n_x": n_x,
            "runtime_s": time.perf_counter() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="data/analysis_pf/campaign_rebased.csv.gz")
    ap.add_argument("--config", default="configs/pf_campaign_v2.yaml")
    ap.add_argument("--outdir", default="data/analysis_m3/zzb_campaign")
    ap.add_argument("--n-x", type=int, default=256, help="ZZB Monte Carlo samples (first pass).")
    ap.add_argument("--n-x-refine", type=int, default=1024, help="Samples where ZZB/BCRB > --refine-above.")
    ap.add_argument("--refine-above", type=float, default=1.5)
    ap.add_argument("--n-perp", type=int, default=3, help="Off-axis test offsets per separation (odd).")
    ap.add_argument("--n-x-bcrb", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N scenarios (timing runs).")
    ap.add_argument("--workers", type=int, default=None)
    add_shard_args(ap)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    camp = pd.read_csv(args.campaign, low_memory=False)
    camp = camp[camp.status == "ok"]
    scenarios, _ = load_sweep_config(args.config)
    by_seed = {p.noise_seed: p for p in scenarios}
    seeds = camp.noise_seed.tolist()[: args.limit]
    opt = {"n_x": args.n_x, "n_x_refine": args.n_x_refine, "refine_above": args.refine_above,
           "n_perp": args.n_perp, "n_x_bcrb": args.n_x_bcrb}
    jobs = [(asdict(by_seed[s]), opt) for s in seeds]
    jobs.sort(key=lambda j: -j[0]["duration"])             # longest first
    print(f"{len(jobs)} scenarios")
    shard = shard_spec(args)
    if not args.collect_only:
        run_shard(_one, jobs, lambda j: j[0]["noise_seed"], out, shard, args.workers)
        if shard[1] > 1:
            return                      # assemble later with --collect-only
    res = pd.DataFrame(collect_rows(out))
    res.to_csv(out / "zzb_campaign.csv", index=False)
    print(f"{len(res)} of {len(jobs)} scenarios; status: {res.status.value_counts().to_dict()}")
    print(res[["runtime_s", "zzb_over_bcrb"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
