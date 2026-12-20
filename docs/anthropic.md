[Documentation](README.md)  /  [Project overview](../README.md)

# Anthropic Messages

Anthropic clients and Open WebUI can share one router and [routing policy](configuration.md). Use `auto` to pick an alias for each turn. The router classifies the most recent user text locally. Send the relevant conversation again for follow-ups. A tool-result-only turn reuses the most recent user task in that request.

## Use the local LiteLLM proxy

1. Follow the [LiteLLM setup](integration.md) and keep `UPSTREAM_ALLOW_REMOTE=false`. The selected upstream must implement [Messages](https://docs.litellm.ai/docs/anthropic_unified). The example config sends requests for OpenAI-compatible local models through Chat Completions. A standalone Chat Completions server may need a LiteLLM proxy in front of it.
2. Start the router with `ROUTER_CONFIG=examples/routes.json` and `UPSTREAM_BASE_URL=http://127.0.0.1:4000/v1`. Supply a separate `UPSTREAM_API_KEY` for LiteLLM. Restart after changing settings.
3. On the client, set `ROUTER_CLIENT_KEY` to **one** configured router key. Use the router origin without `/v1` as the Anthropic SDK base URL. Never share the upstream credentials with clients.

```sh
curl -fsS http://127.0.0.1:8000/v1/messages \
  -H "x-api-key: $ROUTER_CLIENT_KEY" \
  -H 'anthropic-version: 2023-06-01' \
  -H 'content-type: application/json' \
  -d '{"model":"auto","max_tokens":128,"messages":[{"role":"user","content":"Erkläre die Gezeiten."}]}'
```

With the optional [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) installed in a client environment, try streaming and token counts. The router requires no Anthropic SDK dependency.

```python
import os
from anthropic import Anthropic

with Anthropic(
    base_url="http://127.0.0.1:8000",
    api_key=os.environ["ROUTER_CLIENT_KEY"],
    max_retries=0,
) as client:
    print([model.id for model in client.models.list()])
    task = dict(model="auto", messages=[{"role": "user", "content": "What is a tide?"}])
    with client.messages.stream(**task, max_tokens=128) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
    print(client.messages.count_tokens(**task).input_tokens)
```

Counting sends the input to the selected upstream. It needs that backend's counting support, which may involve `/v1/responses/input_tokens` for an OpenAI deployment. It never falls back to another model and does not increase generation counters. Use `POST /v1/route` with a text prompt for a local routing preview without contacting a generator.

## Direct Claude access

This is an opt-in **online** configuration. Both message creation and token counts can transmit full conversations, system instructions, tool inputs and tool results to an external provider. Check your organization's retention requirements and the provider agreement before enabling it. For air-gapped use, keep all targets local. The supplied offline Compose stack forces remote access off.

On a host running the router outside the offline Compose stack, copy [the mixed example](../examples/routes.anthropic.json) to a private configuration. Change the model names to the [Claude IDs available to your account](https://platform.claude.com/docs/en/models/overview). Inject `ANTHROPIC_API_KEY` through your server's secret manager. Keep it separate from `ROUTER_API_KEYS` and the LiteLLM credential.

```sh
export ROUTER_CONFIG=examples/routes.anthropic.json
export UPSTREAM_ALLOW_REMOTE=true
export UPSTREAM_ANTHROPIC_TARGETS=haiku,sonnet,opus
export UPSTREAM_BASE_URL=http://127.0.0.1:4000/v1
python main.py serve
```

Only the listed aliases use the direct endpoint at `https://api.anthropic.com/v1`. All other configured targets, such as `gpt-5.5` in the example, use the normal proxy. For Claude-only service remove that target and its rules. Supplying a provider key alone does not enable cloud calls. The router refuses to start with unknown direct aliases, missing provider credentials or disabled remote access. Any automatic rule, manual alias and fallback must be approved for every caller.

Anthropic clients use the native [Messages API](https://platform.claude.com/docs/en/api/messages/create). Open WebUI continues to use Chat Completions. Direct Claude aliases use Anthropic's [OpenAI compatibility endpoint](https://platform.claude.com/docs/en/api/openai-sdk) for those requests. Review its parameter limitations and test model-specific behavior. To route Claude entirely through LiteLLM, leave the direct alias list empty and configure the provider in LiteLLM.

## Supported API surface

- Supply exactly one `anthropic-version` header and either `x-api-key` or `Authorization: Bearer …`. The router supports [versions](https://platform.claude.com/docs/en/api/versioning) `2023-06-01` and `2026-10-21`. The latter rejects `temperature`, `top_p` and `top_k`. Credentials, cookies, workspace headers and other incoming headers are never copied to the provider.
- `POST /v1/messages` requires `model`, `messages` and `max_tokens`. It supports text, a top-level system instruction, client-defined tools, tool results, thinking blocks, structured output options and [named SSE events](https://platform.claude.com/docs/en/build-with-claude/streaming). Feature availability also depends on the selected model. The router never runs tools. For model-specific thinking signatures or tool state, explicitly expose and select a compatible alias throughout the exchange.
- `POST /v1/messages/count_tokens` accepts the input conversation and compatible tools and system options. Omit generation fields such as `max_tokens` and `stream`. Treat the returned [token count](https://platform.claude.com/docs/en/api/messages/count_tokens) as backend-specific.
- With Anthropic headers, `GET /v1/models` lists `auto` and explicitly exposed aliases. Use `limit` and `before_id` or `after_id` to page. `GET /v1/models/{alias}` describes one visible router alias. Discovery is local and gives no provider availability guarantee.
- The router removes metadata and rejects persistent threads, cache directives, remote content sources, images, files, hosted tools, beta headers and unknown fields. Clients that automatically add these options need a compatible configuration. This is a stateless text subset of the API.
- The [same size, rate and timeout limits](security-checks.md) apply to both protocols. A successful response identifies the selected alias and configured model in `X-Routed-Tier` and `X-Routed-Model`. Errors omit provider details. A broken stream emits a sanitized error when possible and never retries after output begins.

---

[Routing policy →](configuration.md) · [All guides](README.md)
