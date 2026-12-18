"""
M4 analysis: heading-dependent fixability on anisotropic maps, geometry
features and transfer from isotropic training data (#31, #32).

Usage::

    uv run analyze-m4 --v3 runs/<v3-run>/merged.csv.gz \\
        --v2 runs/<v2-run>/merged.csv.gz --v2-features runs/<v2-run>/features_v3.csv.gz \\
        --outdir data/analysis_m4

Outputs (``--outdir``):

``heading_effect.csv`` / ``heading_effect.png``
    Straight paths (``transect``) on v3 maps: residual of log10 PCRB CEP after
    a model of everything except direction, against the angle between the
    path and the map's major axis, by anisotropy ratio. Ratio 1 is the control.
``geometry_ablation.csv``
    Held-out-map and held-out-family skill of the final feature set with and
    without the geometry / anisotropy features, plus drop-one rows, on v2
    (backfilled) + v3.
``transfer.csv``
    Models trained on isotropic v2 only, tested on v3 by anisotropy ratio.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geo_fixability.evaluation import category_holdouts, cross_validate, grouped_kfold, summarize
from geo_fixability.ml import build_xgb_pipeline
from geo_fixability.scripts.analyze_results import (
    ANISOTROPY_FEATURES, GEOMETRY_FEATURES, TARGET, _load_data, _select_features,
)

GROUP = "map_seed"
ANGLE_EDGES = [0, 15, 30, 45, 60, 75, 90]


def _load(path: str, features: str | None = None) -> pd.DataFrame:
    df = _load_data(path)
    if features:
        extra = pd.read_csv(features)
        df = df.drop(columns=[c for c in extra.columns if c != "noise_seed" and c in df.columns])
        df = df.merge(extra, on="noise_seed", how="left", validate="one_to_one")
    for c in ("anisotropy_ratio", "anisotropy_angle_deg"):
        if c not in df.columns:
            df[c] = 1.0 if c == "anisotropy_ratio" else 0.0
    return df


def relative_angle(heading_deg: np.ndarray, axis_deg: np.ndarray) -> np.ndarray:
    """Angle between a path direction and a map axis, folded to [0, 90] deg."""
    d = np.abs((np.asarray(heading_deg) - np.asarray(axis_deg)) % 180.0)
    return np.minimum(d, 180.0 - d)


def heading_effect(v3: pd.DataFrame, out: Path, k: int) -> pd.DataFrame:
    d = v3[v3["trajectory_type"] == "transect"].reset_index(drop=True)
    d["rel_angle_deg"] = relative_angle(d["heading_deg"], d["anisotropy_angle_deg"])
    y = np.log10(d[TARGET].to_numpy())
    # Everything but direction: the final feature set minus path-direction features.
    direction = set(GEOMETRY_FEATURES) | {"gradient_perpendicular_mean", "cumulative_fim_trace"}
    base = [f for f in _select_features(d, "final") if f not in direction and f not in ANISOTROPY_FEATURES]
    base += ["anisotropy_ratio"]
    splits = list(grouped_kfold(d[GROUP].to_numpy(), k, 0, strategy="grouped_map_seed"))
    _, oof = cross_validate(build_xgb_pipeline, d[base].to_numpy(), y, splits)
    d["resid_log10"] = y - oof
    rows = []
    for r, g in d.groupby("anisotropy_ratio"):
        for lab, m in g.groupby(pd.cut(g["rel_angle_deg"], ANGLE_EDGES, include_lowest=True), observed=True):
            rows.append({"anisotropy_ratio": r, "rel_angle_deg": str(lab), "n": len(m),
                         "median_resid_log10": float(m["resid_log10"].median()),
                         "factor_vs_model": float(10 ** m["resid_log10"].median())})
        along = g.loc[g["rel_angle_deg"] <= 15, "resid_log10"]
        across = g.loc[g["rel_angle_deg"] >= 75, "resid_log10"]
        rows.append({"anisotropy_ratio": r, "rel_angle_deg": "along (<=15) / across (>=75)",
                     "n": len(along) + len(across),
                     "median_resid_log10": float(along.median() - across.median()),
                     "factor_vs_model": float(10 ** (along.median() - across.median()))})
    res = pd.DataFrame(rows)
    res.to_csv(out / "heading_effect.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    mid = 0.5 * (np.array(ANGLE_EDGES[:-1]) + np.array(ANGLE_EDGES[1:]))
    for r, g in res[res["rel_angle_deg"].str.startswith(("(", "["))].groupby("anisotropy_ratio"):
        ax.plot(mid[: len(g)], 10 ** g["median_resid_log10"].to_numpy(), "o-", label=f"r = {r:g}")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set(xlabel="angle between path and map major axis [deg]", ylabel="PCRB CEP / model without direction",
           title="Straight paths on anisotropic maps")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "heading_effect.png", dpi=150)
    plt.close(fig)
    print(res.round(3).to_string(index=False))
    return res


def geometry_ablation(df: pd.DataFrame, out: Path, k: int) -> pd.DataFrame:
    y = np.log10(df[TARGET].to_numpy())
    final = _select_features(df, "final")
    geo = [f for f in GEOMETRY_FEATURES + ANISOTROPY_FEATURES if f in final]
    sets = {"final (with geometry + anisotropy)": final,
            "final without geometry/anisotropy": [f for f in final if f not in geo]}
    for f in geo:
        sets[f"drop {f}"] = [c for c in final if c != f]
    splits_map = list(grouped_kfold(df[GROUP].to_numpy(), k, 0, strategy="grouped_map_seed"))
    splits_fam = list(category_holdouts(df, "trajectory_type"))
    rows = []
    for name, cols in sets.items():
        for strategy, splits in (("held-out maps", splits_map), ("held-out family", splits_fam)):
            scores, oof = cross_validate(build_xgb_pipeline, df[cols].to_numpy(), y, splits)
            row = {"feature_set": name, "n_features": len(cols), "split": strategy,
                   "r2_mean": float(scores["r2"].mean()), "spearman_mean": float(scores["spearman"].mean())}
            if strategy == "held-out family":
                row.update({f"r2_{s}": float(v) for s, v in zip(scores["split"], scores["r2"])})
            rows.append(row)
            print(f"  {name:45s} {strategy:16s} R2={row['r2_mean']:.4f} rho={row['spearman_mean']:.4f}")
    res = pd.DataFrame(rows)
    base = res[res.feature_set.str.startswith("final (")].set_index("split")["r2_mean"]
    res["delta_r2"] = res["r2_mean"] - res["split"].map(base)
    res.to_csv(out / "geometry_ablation.csv", index=False)
    return res


def transfer(v2: pd.DataFrame, v3: pd.DataFrame, out: Path) -> pd.DataFrame:
    y2 = np.log10(v2[TARGET].to_numpy())
    final2 = _select_features(v2, "final")
    geo = [f for f in GEOMETRY_FEATURES + ANISOTROPY_FEATURES if f in final2]
    rows = []
    for name, cols in {"final with geometry + anisotropy": final2,
                       "final without geometry/anisotropy": [f for f in final2 if f not in geo]}.items():
        cols = [c for c in cols if c in v3.columns]
        model = build_xgb_pipeline().fit(v2[cols].to_numpy(), y2)
        for r, g in v3.groupby("anisotropy_ratio"):
            yt = np.log10(g[TARGET].to_numpy())
            s = summarize(yt, model.predict(g[cols].to_numpy()))
            rows.append({"feature_set": name, "anisotropy_ratio": r, "n": len(g), **{k_: s[k_] for k_ in
                         ("r2", "spearman", "factor_error", "bias_log10")}})
    res = pd.DataFrame(rows)
    res.to_csv(out / "transfer.csv", index=False)
    print(res.round(3).to_string(index=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v3", required=True)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--v2-features", required=True, help="recompute-features output for the v2 sweep.")
    ap.add_argument("--outdir", default="data/analysis_m4")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    v3 = _load(args.v3)
    v2 = _load(args.v2, args.v2_features)
    print(f"v2 {len(v2)} rows, v3 {len(v3)} rows")
    print("\n[heading effect, straight paths on v3]")
    heading_effect(v3, out, args.folds)
    print("\n[geometry ablation, v2 + v3]")
    both = pd.concat([v2, v3], ignore_index=True)
    fam_cols = sorted(c for c in both.columns if c.startswith("traj_is_"))
    both[fam_cols] = both[fam_cols].fillna(0.0)
    geometry_ablation(both, out, args.folds)
    print("\n[transfer: train isotropic v2, test v3]")
    transfer(v2, v3, out)
    (out / "inputs.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
