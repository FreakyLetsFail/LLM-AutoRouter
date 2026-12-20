# Chat backends

`POST /v1/chat/completions` needs a running OpenAI-compatible text inference server. The three historical tier names are aliases. Set each model to the name its backend actually serves. For example, on a single Linux host with three local GPU servers listening on separate ports, set these values in the router environment.

```dotenv
UPSTREAM_MINI_BASE_URL=http://127.0.0.1:8001/v1
UPSTREAM_MINI_MODEL=small
UPSTREAM_STANDARD_BASE_URL=http://127.0.0.1:8002/v1
UPSTREAM_STANDARD_MODEL=medium
UPSTREAM_OPUS_BASE_URL=http://127.0.0.1:8003/v1
UPSTREAM_OPUS_MODEL=large
```

Substitute actual served names for `small`, `medium` and `large`. With just one server and one model, point all three names at that model and set only the shared base URL. This tests the entire request path but every tier will produce answers from the same model. In container deployments, loopback addresses refer to the current network namespace. Use host networking on Linux or a private IP reachable from the router.

| Variable | Default | Behavior |
| --- | --- | --- |
| `UPSTREAM_BASE_URL` | `http://127.0.0.1:8001/v1` | Shared base. The gateway appends `/chat/completions`. |
| `UPSTREAM_API_KEY` | unset | Bearer credential for the shared base only. |
| `UPSTREAM_TIMEOUT` | `120` | Seconds per HTTPX connect, read, write or pool operation. A stream can run longer while data arrives. |
| `UPSTREAM_ALLOW_REMOTE` | `false` | Set to `true` only if external HTTPS providers are intended. |
| `UPSTREAM_FALLBACK` | unset | Single additional tier to try on a transient error before the response starts. |

Per-tier variables use `UPSTREAM_MINI_` for `mini`, `UPSTREAM_STANDARD_` for `chatgpt5.6` and `UPSTREAM_OPUS_` for `opus`. Append any of these suffixes.

| Suffix | Behavior |
| --- | --- |
| `MODEL` | Served model ID. Defaults to the tier name. |
| `BASE_URL` | Override the shared base. |
| `API_KEY` | Override the shared key. A tier with its own base URL receives no credential unless its own key is set. |
| `INPUT_USD_PER_MILLION`, `OUTPUT_USD_PER_MILLION` | Both prices must be configured for a dollar estimate. |

## Offline mode and external providers

By default, the gateway accepts only loopback, RFC 1918 IPv4 and unique-local IPv6 addresses. It rewrites `localhost` to `127.0.0.1`, ignores proxy environment variables and does not follow redirects. Preload all downstream model assets and disable outbound traffic for the entire stack if you need an air gap. A local proxy can itself contact an external service.

For an explicitly online configuration, an OpenRouter example is below. Supply the actual `UPSTREAM_API_KEY` from your secret manager. Replace the three placeholders with provider model IDs. Remove any tier-specific URLs and keys first. Remote providers receive the messages, including relevant conversation history.

```dotenv
UPSTREAM_ALLOW_REMOTE=true
UPSTREAM_BASE_URL=https://openrouter.ai/api/v1
UPSTREAM_MINI_MODEL=vendor/small-model
UPSTREAM_STANDARD_MODEL=vendor/medium-model
UPSTREAM_OPUS_MODEL=vendor/large-model
```

## Streaming, fallback and accounting

Successful responses include `X-Routed-Tier` and `X-Routed-Model` identifying the final target. For streaming, send `"stream": true`. Add `"stream_options": {"include_usage": true}` when the backend supports it. The gateway reads one complete event before committing the stream. A later error produces a sanitized SSE error and closes the stream without `[DONE]`. No retry occurs after streaming begins. Failed responses and assistant texts exceeding 128,000 characters are excluded from session updates.

Fallback is disabled by default. Setting a different fallback tier allows one replay on timeouts, transport failures, malformed responses, HTTP 408, 429 or 5xx. The first server may already have incurred costs. Check both destinations before enabling fallback, especially if one is external.

Per-tier counters are process-local and reset at restart. `completed` counts valid responses and finished streams, and `metered` counts those reporting both token counts. `estimated_usd` covers metered completions only. It excludes failed attempts, interrupted streams, unreported usage and provider-specific adjustments.

The gateway accepts up to 16 MiB per non-streamed response and 1 MiB per SSE data event. Use UTF-8 SSE with LF or CRLF line endings.
