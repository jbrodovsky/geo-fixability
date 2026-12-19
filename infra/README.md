# Running sweeps: laptop, homelab, GCP, AWS

One runner (`run-shard`) and one container image cover every environment. The
scenario list is expanded deterministically from a config. Shard `i` of `n`
takes every `n`-th scenario and writes `shard_<i>/part_<j>.csv.gz` chunks.
Finished chunks are skipped on restart, so Spot preemption or a killed job just
resumes. Every row carries `git_sha`, `host`, `scenario_index` and `runtime_s`.
`manifest.json` stores the full config and SHA.

```bash
uv run run-shard --config sweep_config.yaml --outdir runs/x --dry-run --num-shards 64   # size it
uv run run-shard --config sweep_config.yaml --outdir runs/x --run-pf --limit 20         # smoke test
uv run merge-shards --outdir runs/x                                                    # -> runs/x/merged.csv.gz
```

## Laptop / homelab

Run shards as separate processes or machines pointing at shared storage (NFS,
a synced folder, or a bucket mount):

```bash
for i in 0 1 2 3; do SHARD_INDEX=$i NUM_SHARDS=4 uv run run-shard --config sweep_config.yaml --outdir /data/runs/x --workers 4 & done; wait
# or with the image
docker build --build-arg GIT_SHA=$(git rev-parse HEAD) -t geo-fixability .
docker run --rm --user "$(id -u):$(id -g)" -e SHARD_INDEX=0 -e NUM_SHARDS=4 -v /data/runs:/runs geo-fixability \
  run-shard --config sweep_config.yaml --outdir /runs/x
```

Pass `--user "$(id -u):$(id -g)"` on a local bind mount. Without it the container
writes as root, and a later `uv run merge-shards` on the host fails with
`PermissionError` when it tries to write `merged.csv.gz`. To clear root-owned
output from an earlier run without sudo:
`docker run --rm -v "$PWD/runs:/runs" --entrypoint rm geo-fixability -rf /runs/<dir>`.

## GCP Batch (Spot)

One-time, as project owner (enables APIs, creates the Artifact Registry repo, bucket and a
least-privilege service account):

```bash
# Defaults: GCP_PROJECT=research-384420 ("Research"), GCP_REGION=us-central1, BUCKET=fixability-storage
# Override any of them with env vars if needed.
bash infra/gcp/setup.sh
```

Then set a budget alert in **Billing → Budgets & alerts**.

Each run (builds the image with Cloud Build, tags it with the commit SHA, submits a task array):

```bash
bash infra/gcp/submit.sh sweep_config.yaml 64          # config path inside the image, shard count
RUN_ID=<same id> bash infra/gcp/submit.sh ...          # resume a partially finished run
gcloud storage cp -r gs://$BUCKET/runs/<run-id> runs/ && uv run merge-shards --outdir runs/<run-id>
```

Other campaign scripts (`zzb-campaign`, `wwb-campaign`) shard the same way and checkpoint every
finished scenario to `<outdir>/rows/shard_<i>.jsonl`. Pass them with `CMD`; `{OUT}` is the run's
bucket folder and `{IN}` is `gs://$BUCKET/runs/inputs` (upload inputs there first):

```bash
gcloud storage cp data/analysis_pf/campaign_rebased.csv.gz gs://$BUCKET/runs/inputs/
CMD="zzb-campaign --campaign {IN}/campaign_rebased.csv.gz --outdir {OUT}" \
  bash infra/gcp/submit.sh configs/pf_campaign_v2.yaml 32
gcloud storage cp -r gs://$BUCKET/runs/<run-id> data/analysis_m3/ && \
  uv run zzb-campaign --collect-only --outdir data/analysis_m3/<run-id>
```

Defaults: `c2d-standard-16` Spot, one shard per VM, 4 VMs at a time (`PARALLELISM`, sized for a new project's CPU quota), 4 retries on preemption.
Override with `MACHINE_TYPE`, `CPU_MILLI`, `MEMORY_MIB`, `PARALLELISM`. The
script refuses to run with uncommitted changes in `src/`, so every result maps to a commit.

## AWS Batch

Same image. Push to ECR, create an array job with size `N`, and pass
`--num-shards N`. The runner reads `AWS_BATCH_JOB_ARRAY_INDEX`. Mount S3 via
Mountpoint for S3 or write to EFS. Not scripted yet.

`job.yaml` (the earlier single-VM job) is superseded by this setup.
