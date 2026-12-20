FROM python:3.12-alpine@sha256:3ed2b2d6f92e4b4fce1ae0ea0e6759f05799626387ec288962e947565ab7d3dc AS cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HOME=/tmp
WORKDIR /app
RUN apk upgrade --no-cache
COPY locks/runtime.txt /locks/runtime.txt
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r /locks/runtime.txt && pip check
HEALTHCHECK --interval=20s --timeout=5s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"

COPY examples/routes.json examples/routes.json
COPY autorouter autorouter
USER 10001:10001
CMD ["uvicorn", "autorouter.api:app", "--host", "127.0.0.1", "--no-access-log", "--no-server-header", "--no-proxy-headers"]

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS gpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HOME=/tmp
WORKDIR /app
HEALTHCHECK --interval=20s --timeout=5s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"

COPY locks/gpu.txt /locks/gpu.txt
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r /locks/gpu.txt && pip check
ENV ROUTER_BACKEND=adaptive ROUTER_DEVICE=cuda ROUTER_MODEL_DIR=/models/multilingual
COPY examples/routes.json examples/routes.json
COPY autorouter autorouter
USER 10001:10001
CMD ["uvicorn", "autorouter.api:app", "--host", "127.0.0.1", "--no-access-log", "--no-server-header", "--no-proxy-headers"]
