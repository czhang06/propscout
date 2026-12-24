# syntax=docker/dockerfile:1
# One image for everything PropScout runs in Kubernetes:
#   - the dashboard Deployment:  propscout dashboard --no-open --host 0.0.0.0 --port 8080  (default CMD)
#   - the 10-minute CronJob:      propscout tick
#   - one-off Jobs:               propscout backfill / features / agent train ...
# Data (DuckDB, models, checkpoints) and the dashboard's JSON export live on a mounted
# volume at /var/lib/propscout, never in the image.

# ---- 1. build the React dashboard -------------------------------------------
# The bundle is the same on every platform, so build it natively, not under emulation.
FROM --platform=$BUILDPLATFORM node:22-slim AS web
WORKDIR /web
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

# ---- 2. Python runtime ------------------------------------------------------
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PROPSCOUT_DATA=/var/lib/propscout/data \
    PROPSCOUT_EXPORT=/var/lib/propscout/export \
    PROPSCOUT_DIST=/app/dashboard/dist

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Dependencies first so code changes don't reinstall them.
COPY pyproject.toml ./
RUN mkdir propscout && touch propscout/__init__.py \
 && pip install . && pip uninstall -y propscout && rm -rf propscout build *.egg-info
# Opt-in: PyTorch (CPU-only wheel) for the ensemble challenger, docs/decisions/ensemble.md.
#   docker build --build-arg WITH_TORCH=1 .
# The published image doesn't set it, so it has no PyTorch.
ARG WITH_TORCH=0
ARG TORCH_VERSION=2.15.0
RUN if [ "$WITH_TORCH" = 1 ]; then \
      pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu; fi
COPY propscout/ propscout/
RUN pip install --no-deps .
COPY --from=web /web/dist dashboard/dist
# Pages workflow + README for the public demo repo (deploy/vm/setup.sh demo)
COPY deploy/demo/ deploy/demo/

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin propscout \
 && mkdir -p /var/lib/propscout/data /var/lib/propscout/export \
 && chown -R 10001:10001 /var/lib/propscout
USER 10001
EXPOSE 8080
ENTRYPOINT ["propscout"]
CMD ["dashboard", "--no-open", "--host", "0.0.0.0", "--port", "8080"]
