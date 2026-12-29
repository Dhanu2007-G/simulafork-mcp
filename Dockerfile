# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

# Optional comma-separated extras for cloud builds (e.g., --build-arg EXTRAS=postgres,otel,cache)
ARG EXTRAS=""

WORKDIR /build

COPY pyproject.toml README.md ./
COPY migrations ./migrations
COPY simulafork ./simulafork

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && if [ -n "$EXTRAS" ]; then \
         /opt/venv/bin/pip install --no-cache-dir ".[${EXTRAS}]"; \
       else \
         /opt/venv/bin/pip install --no-cache-dir .; \
       fi

# Artifact Evaluation E1 stage (--target e1): offline <=5-minute functional smoke test.
# Placed before the final runtime stage so `docker build .` keeps `runtime` as default.
FROM python:3.12-slim AS e1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --gid 10001 simulafork \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/simulafork simulafork \
    && mkdir -p /app /data \
    && chown -R 10001:10001 /app /data

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
RUN /opt/venv/bin/pip install --no-cache-dir \
    "pytest>=9.2.0,<10" \
    "pytest-asyncio>=1.5.0,<2" \
    "hypothesis>=6.173.3,<7"

COPY --chown=10001:10001 pyproject.toml README.md ./
COPY --chown=10001:10001 simulafork ./simulafork
COPY --chown=10001:10001 migrations ./migrations
COPY --chown=10001:10001 configs ./configs
COPY --chown=10001:10001 eval ./eval
COPY --chown=10001:10001 tests ./tests
COPY --chown=10001:10001 scripts ./scripts
RUN chmod +x /app/scripts/e1_smoke.sh /app/scripts/e2_reduced.sh

USER 10001:10001

ENTRYPOINT ["/app/scripts/e1_smoke.sh"]

# Default production/cloud runtime target (100% compatible with existing deployment).
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --gid 10001 simulafork \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/simulafork simulafork \
    && mkdir -p /app /data \
    && chown -R 10001:10001 /app /data

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 simulafork ./simulafork
COPY --chown=10001:10001 migrations ./migrations
COPY --chown=10001:10001 configs ./configs
COPY --chown=10001:10001 eval ./eval

USER 10001:10001

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('SIMULAFORK_HTTP_PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/readyz', timeout=2).read()"

ENTRYPOINT ["python", "-m", "simulafork.server"]
CMD ["--config", "configs/cloud.yaml"]
