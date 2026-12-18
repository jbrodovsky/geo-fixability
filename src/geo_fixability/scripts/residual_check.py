"""
Why does the PF beat the PCRB in a few fully converged scenarios? (#27)

After the bound switched to the exact interpolant gradient, the PF CEP is
still below 0.8x the PCRB in about 1.5 % of fully converged campaign
scenarios. The hypothesis: the bound linearises the map at the true path, so
it only sees the local slope, while the filter weighs the full likelihood and
can use map structure away from the path. Where the map changes faster over
the bound's own error scale than its local slope predicts, the true
likelihood is sharper than the bound assumes and a filter can do better.

For each fully converged scenario, with the map and path rebuilt from the
seeds (INS drift ignored: a common offset of the whole path), this computes

``nonlocal_ratio_c``
    Median over 32 directions of D(delta) / (delta' J delta), with
    |delta| = c * sigma_PCRB (per-axis bound at the end of the path),
    D(delta) = sum_k (h(p_k + delta) - h(p_k))^2 / sigma_meas^2 the exact
    information distance between the true and the shifted path, and J the
    along-path Fisher information the bound uses. Equals 1 where the map
    is linear over the error scale; > 1 where the likelihood is sharper
    than the bound assumes.
``neighbourhood_info_ratio``
    trace of the Fisher information averaged over offsets delta ~
    N(0, sigma_PCRB^2 I), divided by its value on the true path.

The same quantities over the last quarter of the path (``_tail``), which
dominates the final error once INS drift has decorrelated the start, are
also reported.

Usage::

    uv run residual-check --campaign data/analysis_pf/campaign_rebased.csv.gz \\
        --config configs/pf_campaign_v2.yaml --outdir data/analysis_pf/residual
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from geo_fixability.baselines import CEP_FACTOR
from geo_fixability.filtering import _interp_batch
from geo_fixability.navigation import interpolant_gradient_batch
from geo_fixability.pipeline import build_scenario, load_sweep_config

SCALES = (1.0, 2.0, 3.0)
N_DIR = 32
N_NB = 64


def _info_measures(field: np.ndarray, dx: float, pos: np.ndarray, sigma_meas: float, sigma: float,
                   rng: np.random.Generator) -> dict[str, float]:
    gx, gy, _ = interpolant_gradient_batch(field, pos[:, 0], pos[:, 1], dx)
    J = np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]]) / sigma_meas**2
    h0, _ = _interp_batch(field, pos[:, 0], pos[:, 1], dx)
    out: dict[str, float] = {"trace_J": float(np.trace(J))}
    ang = np.linspace(0.0, 2 * np.pi, N_DIR, endpoint=False)
    u = np.stack([np.cos(ang), np.sin(ang)], axis=1)                 # (N_DIR, 2)
    for c in SCALES:
        ratios = np.empty(N_DIR)
        for i, d in enumerate(c * sigma * u):
            h1, _ = _interp_batch(field, pos[:, 0] + d[0], pos[:, 1] + d[1], dx)
            D = np.sum((h1 - h0) ** 2) / sigma_meas**2
            q = float(d @ J @ d)
            ratios[i] = D / q if q > 0 else np.inf
        out[f"nonlocal_ratio_{c:g}"] = float(np.median(ratios))
    tr = np.empty(N_NB)
    for i, d in enumerate(rng.normal(0.0, sigma, size=(N_NB, 2))):
        ax, ay, _ = interpolant_gradient_batch(field, pos[:, 0] + d[0], pos[:, 1] + d[1], dx)
        tr[i] = (ax @ ax + ay @ ay) / sigma_meas**2
    out["neighbourhood_info_ratio"] = float(tr.mean() / out["trace_J"]) if out["trace_J"] > 0 else np.inf
    return out


def _one(job: tuple[dict, float]) -> dict:
    params, sigma = job
    g = build_scenario(params)
    rng = np.random.default_rng(int(params["noise_seed"]))
    full = _info_measures(g.field, params["dx"], g.positions, params["sigma_meas"], sigma, rng)
    tail = _info_measures(g.field, params["dx"], g.positions[-max(len(g.positions) // 4, 2):],
                          params["sigma_meas"], sigma, rng)
    return {"noise_seed": params["noise_seed"], "sigma_pcrb_m": sigma, "pixel_m": params["dx"],
            **full, **{f"{k}_tail": v for k, v in tail.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="data/analysis_pf/campaign_rebased.csv.gz",
                    help="Campaign rows with the current bound (analyze-pf --bound-from writes this).")
    ap.add_argument("--config", default="configs/pf_campaign_v2.yaml")
    ap.add_argument("--outdir", default="data/analysis_pf/residual")
    ap.add_argument("--threshold", type=float, default=0.8, help="PF/PCRB below this is a residual scenario.")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.campaign, low_memory=False)
    df = df[(df.status == "ok") & (df.pf_convergence_rate >= 1.0)].copy()
    df["pf_over_pcrb"] = df.pf_final_cep_m / df.final_cep_m
    scenarios, _ = load_sweep_config(args.config)
    by_seed = {p.noise_seed: p for p in scenarios}
    jobs = [(asdict(by_seed[s]), float(cep / CEP_FACTOR)) for s, cep in zip(df.noise_seed, df.final_cep_m)]
    print(f"{len(jobs)} fully converged scenarios; {np.mean(df.pf_over_pcrb < args.threshold):.1%} below {args.threshold}x")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=4))
    res = df[["noise_seed", "pf_over_pcrb", "sigma_init", "correlation_length_m", "dx", "beta", "trajectory_type",
              "effective_dof"]].merge(pd.DataFrame(rows), on="noise_seed")
    res["residual"] = res.pf_over_pcrb < args.threshold
    res["sigma_over_pixel"] = res.sigma_pcrb_m / res.pixel_m
    res.to_csv(out / "residual_measures.csv", index=False)

    measures = [f"nonlocal_ratio_{c:g}" for c in SCALES] + ["neighbourhood_info_ratio"]
    measures += [m + "_tail" for m in measures]
    summary = {"n_converged": len(res), "n_residual": int(res.residual.sum()), "threshold": args.threshold, "measures": {}}
    for m in measures:
        r, c = res.loc[res.residual, m], res.loc[~res.residual, m]
        ok = np.isfinite(res[m])
        summary["measures"][m] = {
            "median_residual": float(r.median()), "median_rest": float(c.median()),
            "mannwhitney_p": float(mannwhitneyu(r[np.isfinite(r)], c[np.isfinite(c)]).pvalue),
            "spearman_vs_pf_over_pcrb": float(spearmanr(res.loc[ok, m], res.loc[ok, "pf_over_pcrb"]).statistic),
        }
    # Does the measure explain the residual? Share below threshold by quintile of the strongest measure.
    key = "nonlocal_ratio_1"
    res["q"] = pd.qcut(res[key].rank(method="first"), 5, labels=False)
    summary["frac_residual_by_quintile_" + key] = res.groupby("q").residual.mean().round(4).tolist()
    summary["median_pf_over_pcrb_by_quintile_" + key] = res.groupby("q").pf_over_pcrb.median().round(4).tolist()
    (out / "residual_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, m in zip(ax, ["nonlocal_ratio_1", "nonlocal_ratio_1_tail"]):
        a.scatter(res[m], res.pf_over_pcrb, s=4, c=np.where(res.residual, "C3", "C0"), alpha=0.6)
        a.set_xscale("log"); a.set_yscale("log")
        a.axhline(args.threshold, color="k", lw=0.8, ls="--")
        a.set_xlabel(f"{m}: D(delta) / delta'J delta at |delta| = sigma_PCRB")
        a.set_ylabel("PF CEP / PCRB CEP")
    fig.tight_layout()
    fig.savefig(out / "residual_nonlocal.png", dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
