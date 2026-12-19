#!/usr/bin/env bash
# Build/push the image and submit a sharded Spot run to GCP Batch.
#
#   Defaults: GCP_PROJECT=research-384420, GCP_REGION=us-central1, BUCKET=fixability-storage (override via env)
#   bash infra/gcp/setup.sh            # once
#   bash infra/gcp/submit.sh sweep_config.yaml 64      # config, number of shards
#
# Any other sharded command (it must read BATCH_TASK_INDEX / BATCH_TASK_COUNT):
#   CMD="zzb-campaign --campaign {IN}/campaign_rebased.csv.gz --outdir {OUT}" RUN_ID=zzb-x \
#     bash infra/gcp/submit.sh configs/pf_campaign_v2.yaml 32
# {OUT} becomes /mnt/disks/out/$RUN_ID (gs://$BUCKET/runs/$RUN_ID) and {IN} becomes
# /mnt/disks/out/inputs (gs://$BUCKET/runs/inputs: upload input files there first).
#
# Results land in gs://$BUCKET/runs/<run-id>/shard_*/part_*.csv.gz.
# Re-submitting with the same RUN_ID resumes: finished chunks are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG=${1:?config path (inside the image, e.g. sweep_config.yaml)}
NUM_SHARDS=${2:-32}
: "${GCP_PROJECT:=research-384420}" "${GCP_REGION:=us-central1}" "${BUCKET:=fixability-storage}"
MACHINE_TYPE=${MACHINE_TYPE:-c2d-standard-16}
CPU_MILLI=${CPU_MILLI:-16000}
MEMORY_MIB=${MEMORY_MIB:-60000}
# Concurrent VMs. New projects often have low regional CPU quotas (check IAM & Admin > Quotas);
# 4 x 16 vCPU = 64 vCPUs. Raise once quota allows.
PARALLELISM=${PARALLELISM:-4}
SHA=$(git rev-parse --short HEAD)
RUN_ID=${RUN_ID:-$(basename "$CONFIG" .yaml)-$SHA-$(date +%Y%m%d-%H%M)}
# Batch job names: lowercase letters, digits, hyphens; start with a letter; <= 63 chars.
JOB_NAME=$(echo "gf-${RUN_ID}" | tr '[:upper:]_.' '[:lower:]--' | tr -cd 'a-z0-9-' | cut -c1-63 | sed 's/-*$//')
REPO=${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/geo-fixability
IMAGE=${REPO}/runner:${SHA}
SERVICE_ACCOUNT=${SERVICE_ACCOUNT:-geo-fixability-batch@${GCP_PROJECT}.iam.gserviceaccount.com}

if [[ -n "$(git status --porcelain src configs Dockerfile pyproject.toml uv.lock)" ]]; then
  echo "Uncommitted changes in src/, configs/, Dockerfile or deps; commit first so results map to a SHA." >&2; exit 1
fi

# Cloud Build needs no local Docker. Tag = short SHA, so each image maps to a commit.
gcloud artifacts docker images describe "$IMAGE" --project "$GCP_PROJECT" >/dev/null 2>&1 \
  || gcloud builds submit --project "$GCP_PROJECT" --region "$GCP_REGION" --tag "$IMAGE" .
GIT_SHA=$(git rev-parse HEAD)

OUT="/mnt/disks/out/${RUN_ID}"
if [[ -n "${CMD:-}" ]]; then
  COMMANDS_JSON=$(python3 -c 'import json, shlex, sys; print(json.dumps(shlex.split(sys.argv[1])))' \
    "$(echo "$CMD" | sed "s#{OUT}#${OUT}#g; s#{IN}#/mnt/disks/out/inputs#g")")
else
  COMMANDS_JSON=$(python3 -c 'import json, sys; print(json.dumps(["run-shard", "--config", sys.argv[1], "--outdir", sys.argv[2]]))' "$CONFIG" "$OUT")
fi
echo "Command: $COMMANDS_JSON"

export COMMANDS_JSON GIT_SHA NUM_SHARDS PARALLELISM IMAGE CONFIG RUN_ID BUCKET CPU_MILLI MEMORY_MIB MACHINE_TYPE SERVICE_ACCOUNT
python3 - "/tmp/batch-$RUN_ID.json" <<'PY'
import os, string, sys
tpl = string.Template(open("infra/gcp/batch_job.template.json").read())
open(sys.argv[1], "w").write(tpl.substitute(os.environ))
PY
gcloud batch jobs submit "$JOB_NAME" --project "$GCP_PROJECT" --location "$GCP_REGION" \
  --config "/tmp/batch-$RUN_ID.json"
echo "Submitted job $JOB_NAME. Output: gs://$BUCKET/runs/$RUN_ID"
echo "Status: gcloud batch jobs describe $JOB_NAME --location $GCP_REGION --project $GCP_PROJECT"
echo "Merge later: gcloud storage cp -r gs://$BUCKET/runs/$RUN_ID runs/ && uv run merge-shards --outdir runs/$RUN_ID"
