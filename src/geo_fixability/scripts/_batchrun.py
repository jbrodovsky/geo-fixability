"""
Sharded, checkpointed execution for per-scenario campaign scripts.

The same script runs on a laptop or as a GCP Batch task array:

* the shard is taken from ``BATCH_TASK_INDEX`` / ``BATCH_TASK_COUNT`` (GCP
  Batch), ``SHARD_INDEX`` / ``NUM_SHARDS``, or ``--shard-index`` /
  ``--num-shards``; shard ``i`` of ``n`` takes every ``n``-th job;
* every finished job is appended as one JSON line to
  ``<outdir>/rows/shard_<i>.jsonl``, so a preempted or killed task resumes
  where it stopped;
* :func:`collect_rows` reads the rows of all shards for the final analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def add_shard_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--shard-index", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=None)
    ap.add_argument("--collect-only", action="store_true",
                    help="Skip computing; assemble the outputs from the rows of all shards.")


def _env_int(*names: str) -> int | None:
    for n in names:
        if os.environ.get(n, "") != "":
            return int(os.environ[n])
    return None


def shard_spec(args: argparse.Namespace) -> tuple[int, int]:
    i = args.shard_index if args.shard_index is not None else (_env_int("BATCH_TASK_INDEX", "SHARD_INDEX") or 0)
    n = args.num_shards if args.num_shards is not None else (_env_int("BATCH_TASK_COUNT", "NUM_SHARDS") or 1)
    if not 0 <= i < n:
        raise ValueError(f"shard index {i} out of range for {n} shards")
    return i, n


def run_shard(fn: Callable[[tuple], dict], jobs: Sequence[tuple], key: Callable[[tuple], object],
              outdir: Path, shard: tuple[int, int], workers: int | None) -> None:
    """Run this shard's jobs, appending each result to its checkpoint file."""
    i, n = shard
    mine = list(jobs)[i::n]
    ckpt = outdir / "rows" / f"shard_{i:04d}.jsonl"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    done = {r["noise_seed"] for r in _read(ckpt)}
    todo = [j for j in mine if key(j) not in done]
    print(f"shard {i}/{n}: {len(mine)} jobs, {len(mine) - len(todo)} already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, ckpt.open("a") as fh:
        futs = [ex.submit(fn, j) for j in todo]
        for k, f in enumerate(as_completed(futs), 1):
            fh.write(json.dumps(f.result(), default=float) + "\n")
            fh.flush()
            if k % 10 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:          # a line cut off by preemption
            pass
    return rows


def collect_rows(outdir: Path) -> list[dict]:
    """All rows from every shard, last write per ``noise_seed`` wins."""
    rows = {}
    for p in sorted((outdir / "rows").glob("shard_*.jsonl")):
        for r in _read(p):
            rows[r["noise_seed"]] = r
    return list(rows.values())
