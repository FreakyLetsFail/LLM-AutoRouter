[Documentation](README.md)  /  [Project overview](../README.md)

# LiteLLM gateway reference

See [the integration guide](integration.md) for the complete Open WebUI setup. Open WebUI supplies the conversation in `messages` on each turn. The gateway forwards a single chat completion to the LiteLLM model selected by the routing policy and relays the result, including tool calls. It does not execute tools.

For a local LiteLLM instance listening on port 4000, start the router with these settings and inject `UPSTREAM_API_KEY` separately. Use a distinct key for the Open WebUI connection.

```dotenv
ROUTER_CONFIG=examples/routes.json
UPSTREAM_BASE_URL=http://127.0.0.1:4000/v1
UPSTREAM_ALLOW_REMOTE=false
```

Edit [the example policy](../examples/routes.json) so every value in `targets` is a model name served by LiteLLM. Keys are local routing aliases. Aliases share the proxy URL and credential unless explicitly assigned to [direct Anthropic routing](anthropic.md#direct-claude-access). Setting `ROUTER_CONFIG` supersedes the older per-tier variables, including their keys, model names and prices. The router appends `/chat/completions`, `/messages` or `/messages/count_tokens` to the base URL according to the incoming endpoint. Successful responses include `X-Routed-Tier` (the alias) and `X-Routed-Model` (the configured LiteLLM name).

## Data boundaries

The gateway keeps no chat history, request logs, response cache or cookie jar. In-flight requests, responses and SSE events occupy memory during processing. It rejects `session_id` and `store: true`, discards top-level `user`, `metadata` and `store: false` and constructs fresh request headers. It ignores redirects and proxy environment variables, omits provider headers and returns `Cache-Control: no-store`. Errors contain a generic message and status code. Disable HTTP debug tracing and access logs in the surrounding deployment.

These controls apply to this gateway only. Check history, logging, caching, telemetry, retention and retries separately in Open WebUI, LiteLLM, the model provider and every intervening proxy. A private LiteLLM address can still forward prompts externally. For an air gap, preload the model assets, point LiteLLM exclusively at internal model servers and restrict outbound network access for the entire stack.

By default, the gateway accepts only loopback, RFC 1918 IPv4 and unique-local IPv6 addresses. It rewrites `localhost` to `127.0.0.1`. In separate containers, use a reachable private IP. Set `UPSTREAM_ALLOW_REMOTE=true` only if you intend to use an external HTTPS endpoint. Incoming requests cannot configure a destination. Link-local, multicast, IPv4-mapped IPv6 and other special-use IP literals outside the approved ranges are blocked. Remote DNS names rely on trusted resolution and a network egress policy.

## Capacity and failure behavior

| Variable | Default | Behavior per process |
| --- | --- | --- |
| `UPSTREAM_BASE_URL` | `http://127.0.0.1:8001/v1` | Shared OpenAI-compatible endpoint. |
| `UPSTREAM_API_KEY` | unset | Optional bearer credential for the shared endpoint. |
| `UPSTREAM_MAX_CONNECTIONS` | `256` | Maximum concurrent upstream connections. |
| `UPSTREAM_MAX_KEEPALIVE` | `64` | Maximum idle connections, capped by the connection limit. Zero disables reuse. |
| `UPSTREAM_KEEPALIVE_EXPIRY` | `30` | Idle connection lifetime in seconds. |
| `UPSTREAM_POOL_TIMEOUT` | `2` | Seconds to wait for a connection before returning HTTP 503. |
| `UPSTREAM_CONNECT_TIMEOUT` | `5` | Seconds to establish a connection. |
| `UPSTREAM_TIMEOUT` | `120` | Seconds per network read or write. Active streams can run longer. |
| `UPSTREAM_TOTAL_TIMEOUT` | `600` | Total seconds across all attempts including streamed reads. A stalled stream has up to two extra seconds to flush the final error. |
| `UPSTREAM_FALLBACK` | unset | Optional alias for one additional attempt before the response starts. |

Each active HTTP/1.1 stream occupies one connection. Set the combined connection limits across workers to match downstream capacity. The router requests uncompressed responses and accepts up to 16 MiB per non-streamed response and 1 MiB per SSE data event. The entire SSE stream is limited to 64 MiB, including keepalives. Use UTF-8 SSE with LF or CRLF line endings. Chat Completions ends with `[DONE]`. Anthropic Messages ends with `message_stop`.

Fallback is off by default. An explicit fallback can replay a request after a transport failure, timeout, malformed response or HTTP 408, 429 or 5xx. The original request may already have incurred costs. A global fallback must meet all required privacy, context and tool capabilities. No replay occurs on pool saturation or after the first event starts streaming. A later failure emits a sanitized SSE error and closes the stream without `[DONE]`.

Process-local counters track aggregate attempts, failures, completions and reported token counts by alias. They reset at restart. For Chat Completions streamed usage reporting, send `"stream_options": {"include_usage": true}` alongside `"stream": true` when supported. `metered` counts completions reporting both token counts. `estimated_usd` is null without configured prices. Estimates exclude failed attempts, interrupted streams, unreported usage and provider-specific adjustments.

## Environment-only compatibility

Without `ROUTER_CONFIG`, the gateway retains three legacy aliases. Use `UPSTREAM_MINI_` for `mini`, `UPSTREAM_STANDARD_` for `chatgpt5.6` and `UPSTREAM_OPUS_` for `opus`. Append the following suffixes as needed.

| Suffix | Behavior |
| --- | --- |
| `MODEL` | Served model ID. Defaults to the alias. |
| `BASE_URL` | Override the shared base. |
| `API_KEY` | Override the shared key. An alias with its own base URL receives no credential unless its own key is set. |
| `INPUT_USD_PER_MILLION`, `OUTPUT_USD_PER_MILLION` | Set both prices to estimate the cost of metered completions. |

---

[Troubleshooting →](api.md#troubleshooting) · [All guides](README.md)
