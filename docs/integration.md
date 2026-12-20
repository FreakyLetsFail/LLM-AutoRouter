[Documentation](README.md)  /  [Project overview](../README.md)

# Open WebUI → AutoRouter → LiteLLM

Use one model, `auto`, in Open WebUI. For each turn the UI sends the conversation so far, AutoRouter picks one LiteLLM group, and LiteLLM calls the configured model. Follow-ups depend on the messages supplied in the current request. There is no router session ID.

**Privacy boundary.** Use only self-hosted inference servers for the offline profile. Configure them to discard request content and metadata, disable cross-request prefix caches and block outbound network access. The router cannot enforce storage policies in the browser, Open WebUI, LiteLLM, the model server or an external provider. All components handle data in memory during processing.

## 1. Configure a dedicated LiteLLM proxy

The [example](../examples/litellm/config.yaml) assumes Linux with LiteLLM, AutoRouter and the model servers on the same host. The listeners use loopback. Preload the [pinned LiteLLM image](https://docs.litellm.ai/release_notes/v1.113.5/v1-113-5) before disconnecting. The Compose file will never pull it automatically.

On the connected x86-64 staging host, pull the approved image by digest, tag it for offline Compose and scan it before transfer. Use the same image version and digest for all three steps. Recheck the digest when upgrading.

```sh
image=ghcr.io/berriai/litellm:v1.113.5
source_image="$image@sha256:929120feb76d45552a9514f1b22a30a18d1ba1fbd0518a70dae63be5dc956759"
docker pull "$source_image"
docker tag "$(docker image inspect --format '{{.Id}}' "$source_image")" "$image"
./scripts/scan-image.sh "$image"
```

Run from the repository root on first setup. Edit the new private file before starting the proxy.

```sh
cd examples/litellm
umask 077
cp -n .env.example .env
```

Set `LITELLM_MASTER_KEY` to an independent, long random secret starting with `sk-`. Set each group's `_MODEL`, `_API_BASE` and `_API_KEY` for the endpoints you already serve. Leave `unused` only for isolated, unauthenticated local engines. These names are placeholders for your own deployments. The sample installs no generation models.

| LiteLLM group | Variable prefix | Example deployment | Local API port |
| --- | --- | --- | --- |
| `haiku` | `HAIKU` | `openai/local-small` | 8001 |
| `sonnet` | `SONNET` | `openai/local-medium` | 8002 |
| `opus` | `OPUS` | `openai/local-large` | 8003 |
| `gpt-5.5` | `GPT55` | `openai/local-reasoning` | 8004 |

For a local OpenAI-compatible server, `openai/` selects the protocol. The suffix must match the served model ID. Point the base at that server's `/v1` endpoint. Multiple groups can share an engine. Keep the four public group names aligned with [routes.json](../examples/routes.json). See [LiteLLM model groups](https://docs.litellm.ai/docs/router/learn/deployments_and_model_groups).

```sh
docker compose --env-file .env config --quiet
docker compose --env-file .env up -d
cd ../..
```

The example has no database, Redis, observability callbacks or persistence volume. It disables response caching, spend writes, error database records, prompt logging to callbacks and telemetry. The Docker log driver discards stdout and stderr. This also removes diagnostics. Test startup and failures with synthetic data before handling real traffic. The offline flag disables background downloads while configured provider calls still work. Enforce egress restrictions separately. See [LiteLLM settings](https://docs.litellm.ai/docs/proxy/config_settings) and [offline mode](https://docs.litellm.ai/docs/proxy/outbound_requests).

If you already operate LiteLLM, add the four groups to your existing deployment and use a dedicated credential restricted to those groups. Review that instance's existing logging, callbacks, storage and caches independently. The standalone sample uses the administrative master credential because it has no database. Isolate that proxy and protect the router environment accordingly.

## 2. Connect AutoRouter

Configure the router separately in the repository root. Replace the two placeholders with **different** secrets. For this proxy-only setup, keep provider credentials in LiteLLM.

```dotenv
ROUTER_CONFIG=examples/routes.json
ROUTER_API_KEYS=<dedicated Open WebUI key>
UPSTREAM_BASE_URL=http://127.0.0.1:4000/v1
UPSTREAM_API_KEY=<LiteLLM credential>
```

For the router container use `ROUTER_CONFIG=/app/examples/routes.json`. Start the router using the [deployment instructions](deployment.md). The example exposes only `auto`. An authenticated `GET http://127.0.0.1:8000/v1/models` should return that ID. Restrict network access to the three intended hops. If components run on different machines, use authenticated TLS and private addresses. A container with bridge networking has its own loopback address.

## 3. Connect Open WebUI

1. As an administrator, open **Settings → Connections → + → OpenAI-Compatible (Chat Completions)**. Use the server-side connection, default provider, URL `http://127.0.0.1:8000/v1` and Bearer authentication with the dedicated Open WebUI key. The URL must be reachable from the Open WebUI backend.
2. Select **Verify Connection**, confirm `auto`, then save. Disable alternative connections, custom headers and tools for the restricted workspace. Choose `auto` in the model selector. See [Open WebUI's connection guide](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/).
3. Under **Settings → Groups**, enable both **Allow Temporary Chat** and **Enforce Temporary Chat** for every affected user. Test as a regular user. Administrators are exempt and can save conversations. Existing saved chats remain. A temporary chat by default is only a preference. See [temporary chat behavior](https://docs.openwebui.com/features/chat/#chat-without-saving-temporary-chat).
4. Disable notes, memory, attachments, external tools, web search, integrations and automatic generation tasks that can store data or make additional calls. Apply the following settings to a dedicated Open WebUI instance. Check effective settings in the UI after restarting, since persisted configuration may override environment values. See [Open WebUI configuration](https://docs.openwebui.com/reference/env-configuration/).

```dotenv
OFFLINE_MODE=true
USER_PERMISSIONS_CHAT_TEMPORARY=true
USER_PERMISSIONS_CHAT_TEMPORARY_ENFORCED=true
ENABLE_FORWARD_USER_INFO_HEADERS=false
ENABLE_MEMORIES=false
ENABLE_WEB_SEARCH=false
ENABLE_TITLE_GENERATION=false
ENABLE_TAGS_GENERATION=false
ENABLE_FOLLOW_UP_GENERATION=false
ENABLE_AUTOCOMPLETE_GENERATION=false
AUDIT_LOG_LEVEL=NONE
ENABLE_AUDIT_LOGS_FILE=false
ENABLE_AUDIT_STDOUT=false
```

## Acceptance checks

- Use a fresh regular account and a synthetic phrase. Send a two-turn chat, confirm the answer uses the preceding message, close the chat and confirm it is absent from history and search. Check that the account cannot save a temporary chat.
- Repeat with a cancelled stream, an invalid request and a deliberately unavailable **test** backend. Check all storage and log destinations for the phrase and for per-request metadata. Include reverse proxies, tracing, host journals, container logging, client storage, swap, crash dumps and backups. Disable persistence there as well. If a component retains traffic, keep real traffic off that deployment.
- Keep provider aliases local for a strict offline requirement. Substituting hosted Claude or GPT deployments sends the supplied conversation to those services. An alias, a local router or a disabled cache gives no assurance about provider retention. Check applicable agreements, endpoint eligibility and exceptions in [Anthropic's retention policy](https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data) and [OpenAI's data controls](https://developers.openai.com/api/docs/guides/your-data).

### Optional hosted mappings outside the offline profile

These examples require network access, appropriate provider entitlements and a separate retention review. Keep them out of the offline configuration. For each enabled group, set its corresponding `_API_KEY` to a provider credential on LiteLLM only. Select an approved model version available to that account. The hosted identifiers below illustrate [LiteLLM's Claude aliases](https://docs.litellm.ai/docs/model_latest_aliases) and [OpenAI model format](https://docs.litellm.ai/docs/providers/openai). The `latest` aliases can move between model versions.

| Group | `_MODEL` value | `_API_BASE` value |
| --- | --- | --- |
| `haiku` | `anthropic/claude-haiku-latest` | `https://api.anthropic.com` |
| `sonnet` | `anthropic/claude-sonnet-latest` | `https://api.anthropic.com` |
| `opus` | `anthropic/claude-opus-latest` | `https://api.anthropic.com` |
| `gpt-5.5` | `openai/gpt-5.5` | `https://api.openai.com/v1` |

---

[API examples →](api.md) · [All guides](README.md)
