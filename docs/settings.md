[Documentation](README.md)  /  Router settings

# Router settings

The CLI loads [`.env`](../.env.example) from the current working directory. Exported variables take precedence. Set values before startup and restart every worker after changes. Keep credentials and site-specific secrets outside the repository.

Start with these decisions.

| If you want to change… | Edit |
| --- | --- |
| Which model receives Python questions | The `routine-code` rule in [routes.json](../examples/routes.json) |
| The actual model behind an alias | The `targets` map and your [LiteLLM model groups](integration.md#1-configure-a-dedicated-litellm-proxy) |
| When a task reaches the neural classifier | `ROUTER_BACKEND` and `ROUTER_HYBRID_THRESHOLD` |
| How much concurrent work the router accepts | `ROUTER_MAX_INFLIGHT`, `ROUTER_QUEUE_SIZE` and [connection limits](upstream.md#capacity-and-failure-behavior) |
| How many GPUs each generation model uses | The [deployment profile](deployment.md#2-configure-device-placement) and [.env.gpu.example](../.env.gpu.example) |

## Access and policy

Defaults here apply to the CLI without a configuration file. Compose and the example environment can override them.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ROUTER_API_KEYS` | Required for HTTP | Comma-separated, independently generated client secrets. All grant the same permissions. |
| `ROUTER_CONFIG` | Unset | Path to the [routing policy](configuration.md). With no policy file, [legacy per-tier variables](upstream.md#environment-only-compatibility) apply. |
| `ROUTER_KEY_RPS` | `0` | Requests per second per configured key per worker. Zero disables rate limiting. |
| `ROUTER_KEY_BURST` | One second of requests | Capacity of each enabled rate-limit bucket. |
| `ROUTER_MAX_OUTPUT_TOKENS` | `0` | Optional output cap, up to 131,072. For Chat Completions, sets a missing limit and rejects larger explicit limits. Messages requires an explicit limit. |

Use `UPSTREAM_BASE_URL` and `UPSTREAM_API_KEY` for the proxy. The bare CLI defaults to `http://127.0.0.1:8001/v1` while [.env.example](../.env.example) selects port 4000 for LiteLLM. The [gateway reference](upstream.md) lists connection, timeout, pricing and fallback variables. [Direct Claude aliases](anthropic.md#direct-claude-access) additionally require `UPSTREAM_ALLOW_REMOTE=true`, `UPSTREAM_ANTHROPIC_TARGETS` and `ANTHROPIC_API_KEY`. The offline Compose service forces remote access off.

## Classification

| `ROUTER_BACKEND` | How it decides | Local files needed |
| --- | --- | --- |
| `rules` | Lightweight rules, the CLI default | None beyond the checkout |
| `adaptive` | Rules for clear cases, trained classifier for uncertain cases | Laya snapshot and trained head |
| `learned` | Trained classifier on every request | Laya snapshot and trained head |
| `laya` | Zero-shot classification with the configured task criteria | Laya snapshot |
| `hybrid` | Rules for clear cases, blended rules and zero-shot scores otherwise | Laya snapshot |

The GPU overlay defaults to `adaptive`. [Prepare the classifier](getting-started.md#enable-the-multilingual-classifier) before selecting any neural backend.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ROUTER_MODEL_DIR` | `models/multilingual` | Directory containing the verified Laya snapshot. |
| `ROUTER_HEAD` | `autorouter/router.npz` | Bundled trained head or a compatible custom head. |
| `ROUTER_HEAD_SHA256` | Unset | Optional approved digest for a custom head. The bundled file is always checked. |
| `ROUTER_DEVICE` | `auto` | Use CUDA if available, otherwise CPU. Specify `cpu` or `cuda` to choose explicitly. |
| `ROUTER_CPU_THREADS` | `4` | CPU inference threads for the neural backend. |
| `ROUTER_HYBRID_THRESHOLD` | `0.70` | Run the neural path in adaptive or hybrid mode when the highest rules score falls below this value. |
| `ROUTER_MIN_CONFIDENCE` | `0.50` | Below this score, use the standard tier unless follow-up logic retains a previous tier. Ordered rules can still override the destination. |
| `ROUTER_TEMPERATURE` | `1` | Rescale classification probabilities. This does not control answer generation. [Calibration](evaluation.md#confidence) |

## Concurrency and batching

| Variable | Default | Per-process behavior |
| --- | --- | --- |
| `ROUTER_MAX_INFLIGHT` | `256` | Concurrent admitted requests, including active streams. |
| `ROUTER_QUEUE_SIZE` | `128` | Maximum queued classification jobs. A full queue returns 503. |
| `ROUTER_TIMEOUT` | `15` | Maximum seconds for queueing and inference. Generation has [separate timeouts](upstream.md#capacity-and-failure-behavior). |
| `ROUTER_BATCH_SIZE` | `8` | Maximum number of requests grouped for classification. |
| `ROUTER_BATCH_MS` | `0` rules, `2` neural | Milliseconds to wait for other jobs when a batch has room. |

Measure the [routing baseline](evaluation.md#local-load-test) first. If the classifier queue fills while the GPU has headroom, test a larger batch and compare P95 latency and peak memory. If the queue is empty while streams stall, check the upstream pool and generator capacity. Raising every limit at once can increase memory use and wait times.

[Gateway settings →](upstream.md) · [API troubleshooting](api.md#troubleshooting) · [All guides](README.md)
