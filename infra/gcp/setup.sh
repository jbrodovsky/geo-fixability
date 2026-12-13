#!/usr/bin/env bash
# One-time GCP setup. Run as a project owner:
#   Defaults: GCP_PROJECT=research-384420, GCP_REGION=us-central1, BUCKET=fixability-storage (override via env)
#   bash infra/gcp/setup.sh
set -euo pipefail
: "${GCP_PROJECT:=research-384420}" "${GCP_REGION:=us-central1}" "${BUCKET:=fixability-storage}"
SA=geo-fixability-batch

gcloud services enable batch.googleapis.com compute.googleapis.com storage.googleapis.com \
  artifactregistry.googleapis.com cloudbuild.googleapis.com logging.googleapis.com --project "$GCP_PROJECT"

gcloud artifacts repositories describe geo-fixability --location "$GCP_REGION" --project "$GCP_PROJECT" >/dev/null 2>&1 \
  || gcloud artifacts repositories create geo-fixability --repository-format=docker \
       --location "$GCP_REGION" --project "$GCP_PROJECT"

gcloud storage buckets describe "gs://$BUCKET" --project "$GCP_PROJECT" >/dev/null 2>&1 \
  || gcloud storage buckets create "gs://$BUCKET" --location "$GCP_REGION" --project "$GCP_PROJECT" \
       --uniform-bucket-level-access

gcloud iam service-accounts describe "$SA@$GCP_PROJECT.iam.gserviceaccount.com" --project "$GCP_PROJECT" >/dev/null 2>&1 \
  || gcloud iam service-accounts create "$SA" --project "$GCP_PROJECT" --display-name "geo-fixability Batch runner"
for role in roles/batch.agentReporter roles/logging.logWriter roles/artifactregistry.reader; do
  gcloud projects add-iam-policy-binding "$GCP_PROJECT" --quiet \
    --member "serviceAccount:$SA@$GCP_PROJECT.iam.gserviceaccount.com" --role "$role" >/dev/null
done
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$SA@$GCP_PROJECT.iam.gserviceaccount.com" --role roles/storage.objectAdmin >/dev/null

echo "Done. Now set a budget alert: Billing > Budgets & alerts (not scriptable without billing admin)."
