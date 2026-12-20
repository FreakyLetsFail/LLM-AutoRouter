[Documentation](README.md)  /  HTTP API

# HTTP API

Start the [local server](getting-started.md#start-the-api) and set `ROUTER_CLIENT_KEY` to **one** router key. The examples below use the second terminal from that guide. Send UTF-8 JSON with one `Content-Type: application/json` header. Use a private connection and TLS between hosts.

| Endpoint | Authentication | Does the conversation leave the router? |
| --- | --- | --- |
| `GET /healthz` and `GET /readyz` | Public probes | No |
| `GET /v1/models` | Bearer or Anthropic headers | No |
| `GET /v1/models/{alias}` | Anthropic headers | No |
| `POST /v1/route` | Bearer | No |
| `POST /v1/chat/completions` | Bearer | Yes, for generation |
| `POST /v1/messages` | Anthropic headers | Yes, for generation |
| `POST /v1/messages/count_tokens` | Anthropic headers | Yes, to count input tokens |
| `GET /metrics` | Bearer | No |

For Anthropic calls, include an accepted `anthropic-version` plus either `x-api-key` or a Bearer credential. See [SDK examples, version differences and supported blocks](anthropic.md). An upstream on the same machine still receives the payload.

## Preview a decision

Use `prompt` for a single question. Use `messages` for a conversation. Both forms accept optional `tools` and `response_format`. Omit the model name when previewing.

```sh
curl -fsS http://127.0.0.1:8000/v1/route \
  -H "Authorization: Bearer $ROUTER_CLIENT_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Write a Python function to retry a failed job."}'
```

With the CPU rules and [sample configuration](../examples/routes.json), the response looks like this. Timing varies by machine and load.

```json
{
  "model": "gpt-5.5",
  "level": "standard",
  "rule": "routine-code",
  "language": "en",
  "reason": "classification",
  "source": "rules",
  "confidence": 0.78,
  "probabilities": {"simple": 0.11, "standard": 0.78, "complex": 0.11},
  "elapsed_ms": 1.4
}
```

Read `level` first, then `rule` and `model`. The classifier estimates difficulty. The policy can redirect a standard task to a specialist. `confidence` is the largest class score before policy overrides. It does not predict whether a particular model will answer correctly. `elapsed_ms` measures the classification batch, excluding HTTP transfer, time in the queue and generation.

## Follow-up questions

Each HTTP request stands alone. To see the effect of prior context, compare this preview with a request containing only `Warum?`.

```sh
curl -fsS http://127.0.0.1:8000/v1/route \
  -H "Authorization: Bearer $ROUTER_CLIENT_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[
    {"role":"user","content":"Design a distributed queue with failover."},
    {"role":"assistant","content":"Replicate the queue across three nodes."},
    {"role":"user","content":"Warum?"}
  ]}'
```

Look for `"reason":"followup"`. A short continuation can inherit the earlier difficulty class. Ordered rules still apply, so the final alias can change. A session ID cannot retrieve a previous conversation.

## Chat Completions

Configure an [upstream](upstream.md) before sending this request. A Chat Completions client uses the base URL `http://127.0.0.1:8000/v1` and the model `auto`. Include the relevant history in each request.

```sh
curl -fsS -i http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $ROUTER_CLIENT_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is a queue?"}],"max_tokens":80}'
```

The headers `X-Routed-Tier` and `X-Routed-Model` show the alias and configured model used for the successful response. For streaming, add `-N` to curl and `"stream":true` to the JSON object. A successful Chat Completions stream ends with `[DONE]`. An interrupted stream can emit a sanitized error instead. [Timeouts and retries](upstream.md#capacity-and-failure-behavior)

- The gateway accepts text and text blocks with `system`, `developer`, `user`, `assistant` and `tool` roles. Include user text and finish with a user message or tool result.
- Function calls are passed through to the client. Check tool permissions, names and arguments before running anything. Return tool results with the matching `tool_call_id`.
- Choose one output limit, `max_tokens` or `max_completion_tokens`. Use one completion per request. Tool, structured output and sampling support depend on the target. See the [request schemas](../autorouter/api.py) for the full field list.
- The router drops `user` and `metadata`, rejects `store: true` and rejects unrecognized request fields. Do not send images, audio, private credentials or session identifiers.

## Health and metrics

```sh
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $ROUTER_CLIENT_KEY"
curl -fsS http://127.0.0.1:8000/metrics -H "Authorization: Bearer $ROUTER_CLIENT_KEY"
```

`/healthz` checks liveness. `/readyz` reports the backend and device while the inference worker is running and its queue has space. Test the chosen generator separately. Model discovery lists `auto` and explicitly exposed aliases, regardless of provider availability.

Metrics are process-local JSON counters. `routing` counts internal difficulty tiers using the legacy names `mini`, `chatgpt5.6` and `opus`. `queued` and `batching` describe classifier load. `upstream` reports attempts and usage for each configured alias. Counters reset on restart. A preview increments routing counters without a generation attempt.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Startup refuses to serve | Confirm `ROUTER_API_KEYS` is set, the policy file is readable and the selected backend's assets are present. |
| Only `auto` appears | This is the default. Review the [manual selection policy](configuration.md#add-a-model) before exposing aliases to every caller. |
| `400`, `415` or `422` | Check JSON syntax, content type, duplicate fields, API version, tool shape and output limits. |
| `401` or `404` | Use one router credential, the correct API path and a public alias. Check for an extra `/v1` in Anthropic client URLs. |
| `408` or `413` | Check upload speed and the 1 MiB request limit. Reduce the transcript or schema size. |
| `429` | Check per-key admission limits and provider quotas. Respect `Retry-After` when present. |
| Preview works but chat fails | Confirm the upstream URL, proxy credential, model group and network reachability from the router container. |
| `502`, `503`, `504` or `529` | Inspect readiness, aggregate queue counters, connection pool limits and upstream availability. Avoid automatic replay of requests that may have started generating. |

Use synthetic requests for diagnostics. Never paste production requests, logs or credentials into public issues.

[Router settings →](settings.md) · [Anthropic Messages](anthropic.md) · [All guides](README.md)
