[Documentation](README.md)  /  [Project overview](../README.md)

# Deploy on an offline Linux GPU server

Use a Linux x86-64 staging host with Docker and [Trivy](https://trivy.dev/) and the same CPU architecture as the destination. The server needs Docker Compose v2, an NVIDIA driver compatible with the selected PyTorch and vLLM images, and the NVIDIA container runtime registered as `nvidia`. Reserve disk space for both images and models. Check the [vLLM container instructions](https://docs.vllm.ai/en/stable/deployment/docker/) and the [NVIDIA setup guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

## Select the topology

For **Open WebUI → AutoRouter → LiteLLM**, follow [the integration guide](integration.md) in addition to the steps below. Configure the router using the root `.env.example` with a dedicated bearer key and the LiteLLM URL and credential. The Compose GPU overlay sets `ROUTER_BACKEND` from `GPU_BACKEND` (default `adaptive`). The router container mounts `examples/routes.json` read-only. Omit `--profile engines` to skip the three optional vLLM servers. Use the existing LiteLLM deployment or separately stage its example image. LiteLLM and Open WebUI images are not part of the archive.

For **direct vLLM**, the following procedure uses `.env.gpu.example` without `ROUTER_CONFIG`. It bypasses LiteLLM and uses three environment-defined targets. Never let a proxy endpoint point back at this router.

## 1. Stage the images and models

From a clean checkout on the connected build host, run the staging script once.

```sh
./scripts/stage.sh
```

This builds both router images, pulls the default vLLM image by digest and scans all three local images with Trivy before export. See [security checks](security-checks.md) for the failure policy. The script prepares the [multilingual Laya checkpoint](https://huggingface.co/convaiinnovations/laya) and probes the neural router on CPU in a network-disabled container. It produces `offline-stack.tar` and its checksum. The classifier's model directory is separate from the archive. To use a different vLLM image, set the same `VLLM_IMAGE` at staging and deployment.

For chat generation, place three complete vLLM-compatible, locally licensed text model directories in `models/mini`, `models/standard` and `models/opus`. Include weights, tokenizer, chat template and configuration. Use actual files or self-contained symlinks. Models requiring remote code, downloads or hosted APIs are unsuitable for this configuration. If you already have local inference services, skip these three directories and configure the tier URLs instead.

Transfer the checkout, the two archive files and the entire `models/` directory to the offline host. Git excludes local models and secrets. Verify transfers using trusted checksums for both the images and your model files.

## 2. Configure device placement

```sh
sha256sum -c offline-stack.tar.sha256
docker load -i offline-stack.tar
nvidia-smi
cp .env.gpu.example .env
chmod 600 .env
```

Set `ROUTER_API_KEYS` to a random secret in `.env`. For example, generate one with `openssl rand -hex 32`. The template shows three GPUs. For one GPU, put every service on device 0 and reduce the per-engine fractions. An illustrative single-card configuration follows.

```dotenv
ROUTER_GPU=0
MINI_GPUS=0
STANDARD_GPUS=0
OPUS_GPUS=0
MINI_VRAM=0.18
STANDARD_VRAM=0.28
OPUS_VRAM=0.39
```

These fractions are starting points. Budget for each model, its KV cache, runtime overhead and the separate classifier. Check peak memory and model context lengths under load. If the engines cannot coexist, use smaller models, distribute them over more cards or point multiple tiers at one server. For a model split across two GPUs set, for example, `OPUS_GPUS=2,3` and `OPUS_TP=2`. Select a model compatible with that tensor parallel size. Use `MINI_CONTEXT`, `STANDARD_CONTEXT` and `OPUS_CONTEXT` to adjust the default 4,096-token engine limits.

## 3. Start without network pulls

```sh
docker compose -f compose.yaml -f compose.gpu.yaml --profile engines config --quiet
docker compose -f compose.yaml -f compose.gpu.yaml --profile engines up -d --no-build --pull never
docker compose -f compose.yaml -f compose.gpu.yaml --profile engines ps
```

The stack uses Linux host networking. The router listens on `127.0.0.1:8000`, and the three engines listen on loopback ports 8001 through 8003. Host networking allows outbound connectivity if the host has it. Block egress at the host or network boundary for an air gap. Keep the engine ports private. The Compose router explicitly disables remote upstreams and requires an API key.

- For existing inference endpoints, omit `--profile engines` and set `UPSTREAM_MINI_BASE_URL`, `UPSTREAM_STANDARD_BASE_URL` and `UPSTREAM_OPUS_BASE_URL` with the corresponding model IDs and per-tier keys. Include the `/v1` path. Use literal private IPs.
- For a CPU rules router and GPU generators, omit `-f compose.gpu.yaml`. The classifier then uses no GPU memory.
- For routing only, omit `--profile engines`. Without configured inference servers, use `/v1/route`.
- The router stores no conversation history. Each client sends the required messages with every request. Keep credentials and routing policy consistent across replicas.

## 4. Verify the actual server

After loading finishes, run the checks inside the router container. Omit `--chat` for routing-only deployments.

```sh
docker compose -f compose.yaml -f compose.gpu.yaml exec -T router python - --chat < scripts/smoke.py
```

Check the expected device and follow-up decision. The chat probe uses automatic routing on four synthetic prompts and prints the distinct verified destinations. It fails on an unexpected fallback. Exercise any remaining groups individually on the LiteLLM instance. Inspect container state with `docker compose ps`. Container logging is disabled. Debug only with synthetic traffic in an isolated environment. Check mounts, permissions, device IDs, driver versions, context limits and VRAM. A green router readiness check alone does not establish that generators are loaded.

The Linux CUDA image and multi-GPU stack require validation on the target hardware. Development tests ran on Apple Silicon CPU, including a network-disabled Docker CPU probe and local neural inference.

---

[Security checks →](security-checks.md) · [All guides](README.md)
