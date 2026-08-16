# dealerflow — multi-stage image for the web app and the watch loop.
#
# The same image runs both services; compose.yml just varies the command. That keeps the
# analytics code identical between the collector and the reader, which matters because a
# version skew between them would produce charts computed by different maths.

# ---------------------------------------------------------------- build
FROM python:3.12-slim AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependency layer first so source edits do not invalidate the wheel cache.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip setuptools wheel \
 && pip install ".[web,parquet]"

# Vendor the front-end assets at BUILD time so the running container needs no CDN access and
# the CSP can stay 'self'-only. Doing this at runtime would mean a first-request stall and a
# hard dependency on egress that the app otherwise only needs for market data.
RUN python -c "from dealerflow.web.vendor import vendor_assets; vendor_assets()" \
 && python -c "from dealerflow.web.vendor import assets_present; assert assets_present(), 'asset vendoring failed'"

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    DEALERFLOW_CONFIG=/app/config.yaml \
    MPLCONFIGDIR=/tmp/matplotlib

# curl is only for the container healthcheck; tini reaps zombies and forwards signals so
# Ctrl-C / docker stop shuts the watch loop down cleanly instead of SIGKILLing it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl tini \
 && rm -rf /var/lib/apt/lists/*

# Never run as root: a container escape from a web process should not land on uid 0.
RUN useradd --create-home --uid 10001 dealerflow
COPY --from=build /opt/venv /opt/venv

WORKDIR /app
COPY --chown=dealerflow:dealerflow config.example.yaml alerts.example.yaml ./
RUN mkdir -p /app/data /app/output && chown -R dealerflow:dealerflow /app

USER dealerflow
EXPOSE 8765
VOLUME ["/app/data", "/app/output"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8765/healthz || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["uvicorn", "dealerflow.web.app:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8765", \
     "--proxy-headers", "--forwarded-allow-ips", "*", \
     "--workers", "1", "--log-level", "warning"]
