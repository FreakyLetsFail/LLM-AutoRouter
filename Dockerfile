FROM python:3.15-alpine@sha256:13776e2caf0d34b5e76aedb7cec8682d4912b694e2cfda15ec7391124c1d211b AS cpu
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

FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a AS gpu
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
