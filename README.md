# LLM AutoRouter

Choose a model for a text request or forward the conversation to a local OpenAI-compatible inference server. The router runs without an internet connection after staging. It supports streaming, bounded session memory, batched classification and per-tier usage counters.

The labels `mini`, `chatgpt5.6` and `opus` retain the original project's routing classes. **They are aliases.** You decide which small, general and specialist models actually run. No commercial model weights or API access come with this repository.

[Offline GPU deployment](docs/deployment.md) · [Conversation memory](docs/sessions.md) · [Upstreams and fallback](docs/upstream.md) · [Evaluation](docs/evaluation.md)

## Quick start

Use Python 3.12 from the repository root. The default `rules` backend has no model download.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python main.py route 'Übersetze ins Englische: Der Zug kommt um acht.'
python main.py serve
```

In a second terminal, ask a follow-up using the same session ID.

```sh
curl -sS http://127.0.0.1:8000/v1/route -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","prompt":"Design a distributed architecture with failover and replication."}'
curl -sS http://127.0.0.1:8000/v1/route -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","prompt":"Und wie teste ich das?"}'
```

Run `python main.py interactive` for a terminal session. Use `/reset` to clear the previous tier and `exit` to quit. The CLI loads a local `.env` when present. Environment variables take precedence.

### Use the trained router

The recommended neural backend combines multilingual Laya embeddings with a small regularized classifier trained on 105 examples. The fitted head is in `autorouter/router.npz`. Prepare its encoder once on a connected machine or add `--cached` to use an existing Hugging Face cache.

```sh
python -m pip install -r requirements-gpu.txt
python -m autorouter.prepare
ROUTER_BACKEND=learned python main.py serve
```

For NVIDIA servers, follow the [staging and Compose guide](docs/deployment.md). Neural modes require local files at startup and fail if those files are missing. `ROUTER_DEVICE=auto` chooses CUDA when available and otherwise uses CPU. Set `ROUTER_DEVICE=cuda` to require a GPU at startup.

| Backend | Decision policy | Correct on 45 held-out prompts |
| --- | --- | ---: |
| `learned` | Trained multilingual classifier on every cache miss | 39 |
| `adaptive` | Rules for clear cases, trained classifier for uncertain cases | 36 |
| `rules` | Lightweight CPU rules | 24 |
| `hybrid` | Rules blended with zero-shot Laya for uncertain cases | 24 |
| `laya` | Zero-shot multilingual Laya | 14 |

These are small, synthetic routing tests. The results describe agreement with assigned tiers. See [measurements and limitations](docs/evaluation.md) before choosing a policy. The rules and language hints cover English, German, Spanish, French, Portuguese, Italian, Dutch, Polish, Turkish, Russian, Arabic, Hindi, Chinese, Japanese and Korean. Mixed-language requests can be routed even when the language hint is `und`.

## API

The CLI binds to loopback by default. Local development allows unauthenticated requests when `ROUTER_API_KEYS` is empty. Configure comma-separated private bearer keys before sharing the service. Send `Authorization: Bearer <key>` on every protected request. Use a TLS reverse proxy with request timeouts, rate limits and connection limits for remote clients.

| Method and path | Behavior |
| --- | --- |
| `POST /v1/route` | Accepts either `prompt` or `messages`. Returns a decision without contacting a generator. |
| `POST /v1/chat/completions` | Routes `model: auto` or accepts an explicit tier. Returns the generator's JSON or SSE stream. |
| `GET /v1/models` | Lists available routing aliases. |
| `DELETE /v1/sessions/{id}` | Clears this caller's saved routing and chat histories for an ID. |
| `GET /metrics` | JSON counts for automatic routing, cache hits, queue depth, token use and estimated cost. |
| `GET /healthz`, `GET /readyz` | Public liveness and router readiness. Generator availability is checked separately. |

Use `session_id` in JSON or `X-Session-ID` in a header. Without an ID requests are stateless. The two POST endpoints use separate histories per key. A short continuation can inherit the previous tier. A new task is scored independently. Clients can supply the full conversation instead. See [session limits](docs/sessions.md).

`probabilities` and `confidence` describe the classifier's normalized scores and highest score before policy overrides. They are estimates. Check `reason` for a follow-up or low-confidence fallback. `elapsed_ms` covers the routing batch, excluding queueing, generation and network time.

### Generate an answer

Point [the tier mappings](docs/upstream.md) at running text models. For instance, with a compatible upstream serving all aliases at `127.0.0.1:8001/v1`, run the following against the router.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Session-ID: example-1' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Explique la photosynthèse."}],"stream":true}'
```

This is a text-only subset of Chat Completions. Supply up to 128 messages totaling 128,000 characters, ending with a user message. The request size cap is 1 MiB. Supported roles are system, developer, user and assistant. One completion per request. Tools, image parts and unsupported fields return 422. Generator context limits still apply. Concurrent writes to the same session return 409. A full classification queue returns 503.

## Tuning and verification

Copy `.env.example` for local settings. The classifier caches scores by a digest of the caller namespace and sampled text. It never caches generated answers. Set `ROUTER_CACHE_SIZE=0` to disable reuse. The default queue holds 128 requests. Neural inference groups up to 8 requests over a 2 ms window. Adjust `ROUTER_QUEUE_SIZE`, `ROUTER_BATCH_SIZE`, `ROUTER_BATCH_MS` and `ROUTER_CPU_THREADS` on your hardware. Use one process per model instance.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check . && ruff format --check .
python main.py evaluate tests/data/holdout.json --repeat 10 --output reports/rules.json
```

CI builds and probes the CPU image with networking disabled. The neural smoke test additionally runs when Laya and local weights are present. The original `processed.test_prompts.json` is retained as a historical baseline.
