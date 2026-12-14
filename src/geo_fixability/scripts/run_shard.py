"""
Sharded, resumable sweep runner (local, homelab, GCP Batch or AWS Batch).

The full scenario list is expanded deterministically from the config, so every
worker sees the same ordering. Shard ``i`` of ``n`` takes scenarios
``i, i+n, i+2n, ...`` (strided, which balances cheap and expensive scenarios
across shards). Within a shard, results are written in chunks of
``--chunk-size`` scenarios to ``<outdir>/shard_<i>/part_<j>.csv.gz``. A chunk
whose file already exists is skipped, so a preempted or restarted task resumes
where it left off. Files are written to a temporary name and renamed, so a
partial chunk is never mistaken for a finished one.

Shard index and count default to the environment variables set by the batch
schedulers:

- GCP Batch: ``BATCH_TASK_INDEX`` / ``BATCH_TASK_COUNT``
- AWS Batch array jobs: ``AWS_BATCH_JOB_ARRAY_INDEX`` (pass ``--num-shards``)
- Anything else: ``SHARD_INDEX`` / ``NUM_SHARDS``

Usage
-----
    uv run run-shard --config sweep_config.yaml --outdir runs/test --num-shards 4 --shard-index 0
    uv run run-shard --config sweep_config.yaml --outdir runs/test --dry-run   # count only
    uv run merge-shards --outdir runs/test                                     # combine parts
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from geo_fixability.pipeline import ScenarioParams, load_sweep_config, run_scenario
from geo_fixability.trajectory import sigma_a_for_drift


def _env_int(*names: str) -> int | None:
    for n in names:
        v = os.environ.get(n)
        if v not in (None, ""):
            return int(v)
    return None


def _git_sha() -> str:
    sha = os.environ.get("GIT_SHA")
    if sha:
        return sha
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except Exception:
        return "unknown"




def _worker(args: tuple[int, dict]) -> dict:
    idx, pd_ = args
    # Closed-form calibration (drift specified at 1 h); exact for the discrete model.
    sigma_a, Q = sigma_a_for_drift(pd_["ins_drift_rate"], eval_time=3600.0, dt=pd_["dt"])
    t0 = time.perf_counter()
    try:
        res = run_scenario(pd_, sigma_a=sigma_a, Q=Q)
    except Exception as exc:  # keep the shard alive; record the failure
        res = {**pd_, "status": f"error: {type(exc).__name__}: {exc}"}
    res["scenario_index"] = idx
    res["runtime_s"] = time.perf_counter() - t0
    return res


def _write_chunk(path: Path, rows: list[dict], meta: dict) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    keys += [k for k in meta if k not in keys]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({**meta, **r})
    os.replace(tmp, path)


def build_scenarios(config: str | Path, overrides: dict | None = None) -> tuple[list[ScenarioParams], dict]:
    params, out_cfg = load_sweep_config(config)
    if overrides:
        params = [replace(p, **overrides) for p in params]
    return params, out_cfg.get("design_report", {})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", required=True, help="Output root (local disk or a mounted bucket).")
    ap.add_argument("--shard-index", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None, help="Processes per shard (default: all CPUs).")
    ap.add_argument("--run-pf", action="store_true")
    ap.add_argument("--n-particles", type=int, default=None)
    ap.add_argument("--n-pf-mc", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N scenarios (smoke tests).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shard-mode", choices=["contiguous", "strided"], default="contiguous",
                    help="contiguous keeps scenarios on the same map together (map reuse); "
                         "strided balances cost better for unsorted factorial grids.")
    args = ap.parse_args()

    shard = args.shard_index if args.shard_index is not None else (
        _env_int("BATCH_TASK_INDEX", "AWS_BATCH_JOB_ARRAY_INDEX", "SHARD_INDEX") or 0)
    nshards = args.num_shards if args.num_shards is not None else (
        _env_int("BATCH_TASK_COUNT", "NUM_SHARDS") or 1)
    if not 0 <= shard < nshards:
        sys.exit(f"shard index {shard} out of range for {nshards} shards")

    overrides: dict = {}
    if args.run_pf:
        overrides["run_pf"] = True
    if args.n_particles is not None:
        overrides["n_particles"] = args.n_particles
    if args.n_pf_mc is not None:
        overrides["n_pf_mc"] = args.n_pf_mc

    scenarios, report = build_scenarios(args.config, overrides)
    if report:
        print("design:", json.dumps(report))
    if args.limit:
        scenarios = scenarios[: args.limit]
    if args.shard_mode == "strided":
        mine = list(range(shard, len(scenarios), nshards))
    else:
        per = math.ceil(len(scenarios) / nshards)
        mine = list(range(shard * per, min(len(scenarios), (shard + 1) * per)))
    chunks = [mine[i : i + args.chunk_size] for i in range(0, len(mine), args.chunk_size)]
    print(f"{len(scenarios)} scenarios total; shard {shard}/{nshards}: {len(mine)} scenarios in {len(chunks)} chunks")
    if args.dry_run:
        return

    out = Path(args.outdir)
    sdir = out / f"shard_{shard:05d}"
    sdir.mkdir(parents=True, exist_ok=True)

    sha = _git_sha()
    manifest = out / "manifest.json"
    if not manifest.exists():
        tmp = manifest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            "config_path": str(args.config),
            "config": Path(args.config).read_text(),
            "git_sha": sha,
            "num_shards": nshards,
            "chunk_size": args.chunk_size,
            "n_scenarios": len(scenarios),
            "overrides": overrides,
            "shard_mode": args.shard_mode,
            "design_report": report,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2))
        os.replace(tmp, manifest)

    meta = {"git_sha": sha, "host": platform.node(), "shard_index": shard, "num_shards": nshards}
    workers = args.workers or os.cpu_count() or 1
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for j, idxs in enumerate(chunks):
            path = sdir / f"part_{j:05d}.csv.gz"
            if path.exists():
                print(f"  chunk {j}: done, skipping")
                continue
            t0 = time.time()
            cs = max(1, math.ceil(len(idxs) / workers)) if args.shard_mode == "contiguous" else 1
            rows = list(ex.map(_worker, [(i, asdict(scenarios[i])) for i in idxs], chunksize=cs))
            _write_chunk(path, rows, meta)
            print(f"  chunk {j}: {len(rows)} scenarios in {time.time() - t0:.1f}s")
    (sdir / "_DONE").write_text(sha)
    print("shard complete")


def merge() -> None:
    ap = argparse.ArgumentParser(description="Merge shard outputs into one CSV.")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--output", default=None, help="Default: <outdir>/merged.csv.gz")
    args = ap.parse_args()
    import pandas as pd

    out = Path(args.outdir)
    parts = sorted(out.glob("shard_*/part_*.csv.gz"))
    if not parts:
        sys.exit("no parts found")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).sort_values("scenario_index")
    n_dup = int(df.duplicated("scenario_index").sum())
    df = df.drop_duplicates("scenario_index", keep="last")
    mf = out / "manifest.json"
    expected = json.loads(mf.read_text())["n_scenarios"] if mf.exists() else None
    dest = Path(args.output) if args.output else out / "merged.csv.gz"
    df.to_csv(dest, index=False)
    errs = int(df["status"].astype(str).str.startswith("error").sum()) if "status" in df else 0
    print(f"{len(df)} rows ({n_dup} duplicates dropped, {errs} errors); expected {expected} -> {dest}")


if __name__ == "__main__":
    main()
