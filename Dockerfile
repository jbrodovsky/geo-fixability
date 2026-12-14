# Portable runtime image for geo-fixability sweeps.
# Same image runs on a laptop, a homelab box, GCP Batch or AWS Batch.
#   docker build --build-arg GIT_SHA=$(git rev-parse HEAD) -t geo-fixability .
#   docker run --rm --user "$(id -u):$(id -g)" -v $PWD/runs:/runs geo-fixability \
#       run-shard --config sweep_config.yaml --outdir /runs/test --num-shards 1 --limit 20
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 MPLBACKEND=Agg

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY *.yaml ./
COPY configs ./configs
RUN uv sync --frozen --no-dev

ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}
CMD ["run-shard", "--help"]
