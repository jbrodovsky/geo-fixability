"""
Sequential Weiss-Weinstein bound on a stratified subset of the PF campaign (#29).

For each chosen scenario the map and true path are rebuilt from the seeds and
:func:`geo_fixability.bounds.sequential_wwb` is evaluated with the campaign's
INS model (drift included). The result is compared with the PCRB (local
bound) and the particle filter's error:

* validity: the WWB should not exceed the PF's MSE-based CEP (beyond Monte
  Carlo noise);
* tightness: WWB / PF where the PCRB fails (low path length / sigma0);
* screening: does WWB / PCRB flag non-converged scenarios better than
  path length / sigma0?

Usage::

    uv run wwb-campaign --campaign data/analysis_pf/campaign_rebased.csv.gz \\
        --config configs/pf_campaign_v2.yaml --outdir data/analysis_m3/wwb_campaign
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from geo_fixability.bounds import sequential_wwb
from geo_fixability.pipeline import build_scenario, load_sweep_config
from geo_fixability.scripts._batchrun import (
    add_shard_args,
    collect_rows,
    run_shard,
    shard_spec,
)
from geo_fixability.trajectory import sigma_a_for_drift

BANDS = [0, 1, 3, 10, 30, 100, 300, 1000, np.inf]


def _one(job: tuple[dict, dict]) -> dict:
    params, opt = job
    t0 = time.perf_counter()
    g = build_scenario(params)
    sigma_a, _ = sigma_a_for_drift(params["ins_drift_rate"], eval_time=3600.0, dt=params["dt"])
    row = {"noise_seed": params["noise_seed"], "n_steps": len(g.positions)}
    try:
        w = sequential_wwb(g.field, params["dx"], g.positions, params["sigma_meas"], params["sigma_init"], sigma_a,
                           dt=params["dt"], sigma_v0=params["sigma_v0"], n_mc=opt["n_mc"], n_peaks=opt["n_peaks"],
                           seed=0)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {**row, "status": f"error: {exc}", "runtime_s": time.perf_counter() - t0}
    lc = w["local_cov"]
    return {**row, "status": "ok", "wwb_cep_m": w["cep_m"], "wwb_rms_m": w["rms_m"],
            "local_cep_m": float(np.sqrt(2 * np.log(2)) * np.sqrt(np.trace(lc) / 2)),
            "wwb_n_test_points": w["n_test_points"], "runtime_s": time.perf_counter() - t0}


def select(camp: pd.DataFrame, per_band: int, seed: int) -> pd.DataFrame:
    d = camp[camp.status == "ok"].copy()
    d["path_over_s0"] = d.total_distance / d.sigma_init
    d["band"] = pd.cut(d.path_over_s0, BANDS).astype(str)
    parts = [g.sample(min(per_band, len(g)), random_state=seed) for _, g in d.groupby("band")]
    return pd.concat(parts).reset_index(drop=True)


def summarize(d: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score

    d = d[d.status == "ok"].copy()
    d["wwb_over_pcrb"] = d.wwb_cep_m / d.final_cep_m
    d["pf_over_pcrb"] = d.pf_final_cep_m / d.final_cep_m
    d["wwb_over_pf"] = d.wwb_cep_m / d.pf_final_cep_m
    d["local_over_pcrb"] = d.local_cep_m / d.final_cep_m
    by = d.groupby(pd.cut(d.path_over_s0, BANDS), observed=True)
    table = pd.DataFrame({
        "n": by.size(), "mean_convergence": by.pf_convergence_rate.mean(),
        "median_pf_over_pcrb": by.pf_over_pcrb.median(), "median_wwb_over_pcrb": by.wwb_over_pcrb.median(),
        "median_wwb_over_pf": by.wwb_over_pf.median(), "frac_wwb_above_1.5_pcrb": by.wwb_over_pcrb.apply(lambda x: (x > 1.5).mean()),
        "frac_wwb_above_1.1_pf": by.wwb_over_pf.apply(lambda x: (x > 1.1).mean()),
    }).reset_index()
    table["path_over_s0"] = table.path_over_s0.astype(str)
    bad = (d.pf_convergence_rate < 0.9).astype(int)
    out = {
        "n": len(d),
        "local_vs_stored_pcrb_max_rel_diff": float(np.max(np.abs(d.local_over_pcrb - 1))),
        "frac_wwb_above_1.1_pf": float((d.wwb_over_pf > 1.1).mean()),
        "median_runtime_s": float(d.runtime_s.median()),
        "auc_nonconverged": {
            "wwb/pcrb": float(roc_auc_score(bad, np.log(d.wwb_over_pcrb))),
            "-log(path/sigma0)": float(roc_auc_score(bad, -np.log(d.path_over_s0))),
        },
        "by_band": table.to_dict(orient="records"),
    }
    amb = d.pf_over_pcrb > 1.5
    if amb.any():
        out["where_pf_over_1.5_pcrb"] = {"n": int(amb.sum()),
                                         "median_wwb_over_pf": float(d.loc[amb, "wwb_over_pf"].median()),
                                         "median_pcrb_over_pf": float((1 / d.loc[amb, "pf_over_pcrb"]).median())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="data/analysis_pf/campaign_rebased.csv.gz")
    ap.add_argument("--config", default="configs/pf_campaign_v2.yaml")
    ap.add_argument("--outdir", default="data/analysis_m3/wwb_campaign")
    ap.add_argument("--per-band", type=int, default=40)
    ap.add_argument("--n-mc", type=int, default=128)
    ap.add_argument("--n-peaks", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    add_shard_args(ap)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    camp = pd.read_csv(args.campaign, low_memory=False)
    chosen = select(camp, args.per_band, args.seed)
    scenarios, _ = load_sweep_config(args.config)
    by_seed = {p.noise_seed: p for p in scenarios}
    opt = {"n_mc": args.n_mc, "n_peaks": args.n_peaks}
    jobs = sorted(((asdict(by_seed[s]), opt) for s in chosen.noise_seed), key=lambda j: -j[0]["duration"])
    print(f"{len(jobs)} scenarios:\n{chosen.band.value_counts().sort_index().to_string()}")
    shard = shard_spec(args)
    if not args.collect_only:
        run_shard(_one, jobs, lambda j: j[0]["noise_seed"], out, shard, args.workers)
        if shard[1] > 1:
            return                      # assemble later with --collect-only
    rows = collect_rows(out)
    print(f"{len(rows)} of {len(jobs)} scenarios done")
    keep = ["noise_seed", "map_seed", "sigma_init", "sigma_meas", "total_distance", "correlation_length_m",
            "trajectory_type", "final_cep_m", "pf_final_cep_m", "pf_convergence_rate", "path_over_s0", "band"]
    res = chosen[keep].merge(pd.DataFrame(rows), on="noise_seed")
    res.to_csv(out / "wwb_campaign.csv", index=False)
    summary = summarize(res)
    (out / "wwb_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
