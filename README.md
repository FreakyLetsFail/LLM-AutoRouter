# LLM AutoRouter

Automatic model selection for OpenAI Chat Completions and Anthropic Messages. Connect **Open WebUI → AutoRouter → LiteLLM → your models**. The client sends a text conversation to `auto`. The router estimates task difficulty locally, applies operator-defined rules and forwards the request to a configured LiteLLM group or an explicitly enabled Claude endpoint.

[Setup](docs/integration.md) · [Anthropic API](docs/anthropic.md) · [Routing rules](docs/configuration.md) · [GPU deployment](docs/deployment.md) · [Security](SECURITY.md) · [Automated checks](docs/security-checks.md) · [Evaluation](docs/evaluation.md) · [Contributing](CONTRIBUTING.md)

## Train your own router

[Download 12,000 labeled prompts](https://raw.githubusercontent.com/FreakyLetsFail/LLM-AutoRouter/main/data/train.jsonl) across **15 languages**, with 4,000 examples each for `simple`, `standard` and `complex`. The [dataset card](data/README.md) explains the synthetic examples, their sources and limitations. Follow the [offline Llama LoRA guide](docs/llama.md) to check a local tokenizer, train an adapter and compare predictions. The bundled Laya classifier still uses the earlier training set.

**Contributions welcome.** Add a prompt in your own language, review a translation or challenge a label. [Start with one example](CONTRIBUTING.md#contribute-a-prompt) or [open an issue](https://github.com/FreakyLetsFail/LLM-AutoRouter/issues/new). Please use fictional examples only.

## Choose your own models

The [example policy](examples/routes.json) uses Haiku for simple tasks, Sonnet for standard and uncertain tasks, Opus for complex tasks and GPT-5.5 for selected programming and structured output requests. These names are configurable aliases. Use any model IDs served by your LiteLLM deployment. The repository includes no provider credentials or generator weights.

Rules can match language, difficulty, transcript length, confidence, tool usage, output format and literal keywords. The first matching rule wins. By default only `auto` is visible to users. Explicitly expose aliases to allow manual selection. All configured targets must meet your privacy requirements.

## Start the routing API locally

Use Python 3.12. For Linux x86-64 deployments, use the [hash-verified dependency files](docs/security-checks.md#reproduce-the-checks). This quick start runs a lightweight CPU baseline. It can classify requests without an upstream or model download.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export ROUTER_API_KEYS="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export ROUTER_CONFIG=examples/routes.json
python main.py route 'Erkläre eine Python-Funktion.'
python main.py serve
```

The service binds to loopback. Keep the key private. From a shell with the same environment, inspect a routing decision without calling a generator.

```sh
curl -fsS http://127.0.0.1:8000/v1/route \
  -H "Authorization: Bearer $ROUTER_API_KEYS" -H 'Content-Type: application/json' \
  -d '{"prompt":"Design a distributed job queue with replication and failover."}'
```

For persistent settings, copy `.env.example` to a private `.env` and fill in the credentials. Use the first individual key when multiple keys are configured. The CLI loads this file. Exported variables take precedence.

## Run the multilingual classifier

Use these commands on a connected build machine. The encoder can also be staged with `python -m autorouter.prepare --cached` if already downloaded. The classifier runs locally on CPU or CUDA. Missing model files stop startup.

```sh
python -m pip install -r requirements-gpu.txt
python -m autorouter.prepare
ROUTER_BACKEND=adaptive python main.py serve
```

The **adaptive** backend handles clear tasks with rules and passes uncertain ones to a trained classifier on a frozen multilingual Laya encoder. The GPU profile uses this backend by default. The trained head is included in `autorouter/router.npz`. Training combines 105 development examples with 3,240 down-weighted synthetic variations across 15 languages. See [training data](docs/dataset.md) and [retraining instructions](docs/evaluation.md).

On 90 separately authored synthetic tasks the adaptive backend matched 68 assigned tiers (75.6%). The trained-only backend matched 65, and the CPU rules baseline matched 54. This small test does not measure actual answer quality. Validate the policy with approved, representative examples before deploying to production.

## Connect LiteLLM and Open WebUI

Set `UPSTREAM_BASE_URL=http://127.0.0.1:4000/v1` and `UPSTREAM_API_KEY` for LiteLLM. Configure the [model groups](examples/litellm/config.yaml) and [routing policy](examples/routes.json). Restart the router, then point the Open WebUI server-side Chat Completions connection at `http://127.0.0.1:8000/v1` using a dedicated router key. Select `auto`.

Anthropic SDK clients use the router origin `http://127.0.0.1:8000`, a router key and model `auto`. See [Anthropic Messages](docs/anthropic.md) for native streaming, token counts, tool calls and optional direct Claude routing. Remote access stays disabled by default.

See the [step-by-step guide](docs/integration.md) for private networks, temporary chat settings and validation. The [gateway reference](docs/upstream.md) covers pooling, timeouts, streaming and optional failover.

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/models` | Discover `auto` and explicitly exposed aliases |
| `GET /v1/models/{alias}` | Look up one public router alias using Anthropic headers |
| `POST /v1/messages` | Native Anthropic Messages, including SSE and client tools |
| `POST /v1/messages/count_tokens` | Request an input count from the selected backend |
| `POST /v1/route` | Inspect an alias, class, confidence and rule without generation |
| `POST /v1/chat/completions` | Forward text and function calls, with optional SSE streaming |
| `GET /metrics` | Aggregate routing, queue, inference and usage counters |
| `GET /healthz`, `GET /readyz` | Public liveness and router readiness probes |

## Privacy boundary

The HTTP router is stateless. It requires a router key and retains no conversation history, prompt fingerprints, response cache, cookies or per-request logs. Follow-ups require the relevant messages in the current request. The router keeps aggregate counters and optional key-based rate limits in process memory. Training and evaluation are separate offline commands and never consume live requests.

Open WebUI, LiteLLM, the host and model providers have separate retention behavior. Enforce temporary chats, disable logging and external integrations, restrict privileged users and verify the whole chain before using sensitive data. For offline use, stage all images and weights, restrict egress and point every model group at a local inference server. [Security checklist](SECURITY.md)

## License

The project code, bundled synthetic examples and fitted routing head are released under [Apache-2.0](LICENSE). The external [Laya checkpoint](https://huggingface.co/convaiinnovations/laya), third-party packages, container images and downstream models retain their own licenses and terms.
