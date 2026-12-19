# ============================
# 1. Base builder image
# ============================
FROM python:3.13-slim AS builder

WORKDIR /app

# Install build dependencies if needed by your deps (optional)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Cache dependencies independently of application code and release metadata.
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Install the application from the current source and metadata.
COPY pyproject.toml ./
COPY README.md .
COPY LICENSE .
COPY src/ src/
COPY web/ web/
RUN pip install --no-deps . && pip check

# ============================
# 2. Runtime image
# ============================
FROM python:3.13-slim

WORKDIR /app

# Copy installed site-packages from builder
COPY --from=builder /usr/local /usr/local

# Keep the standalone sorter as the default. API deployments explicitly run Gunicorn.
CMD ["python", "-m", "ish.app"]
