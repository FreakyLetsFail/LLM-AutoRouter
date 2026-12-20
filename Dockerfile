FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HOME=/tmp
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
HEALTHCHECK --interval=20s --timeout=5s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"

FROM base AS cpu
COPY examples/routes.json examples/routes.json
COPY autorouter autorouter
USER 10001:10001
CMD ["uvicorn", "autorouter.api:app", "--host", "127.0.0.1", "--no-access-log", "--no-server-header", "--no-proxy-headers"]

FROM base AS gpu
COPY requirements-gpu.txt .
RUN pip install --no-cache-dir -r requirements-gpu.txt
ENV ROUTER_BACKEND=adaptive ROUTER_DEVICE=cuda ROUTER_MODEL_DIR=/models/multilingual
COPY examples/routes.json examples/routes.json
COPY autorouter autorouter
USER 10001:10001
CMD ["uvicorn", "autorouter.api:app", "--host", "127.0.0.1", "--no-access-log", "--no-server-header", "--no-proxy-headers"]
