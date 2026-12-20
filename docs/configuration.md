[Documentation](README.md)  /  [Project overview](../README.md)

# Model selection and configuration

Use `ROUTER_CONFIG=examples/routes.json` to connect one router instance to a LiteLLM proxy. Edit the [file](../examples/routes.json), check the decisions with synthetic requests, then restart all router workers. The server validates configuration before declaring readiness. Unknown target aliases, misspelled fields, duplicate JSON keys, duplicate rule names and incomplete defaults stop startup.

## Example policy

| Incoming request | Destination in the sample |
| --- | --- |
| Function definitions, tool calls or results | `sonnet` |
| Transcript of at least 32,000 characters, without tools | `opus` |
| Structured output after the first two checks | `gpt-5.5` |
| Standard tasks mentioning Python, TypeScript, SQL or JavaScript | `gpt-5.5` |
| Low confidence with no matching rule | `sonnet` |
| Other simple / standard / complex tasks | `haiku` / `sonnet` / `opus` |

These are operator choices. A name such as `gpt-5.5` denotes a LiteLLM model group, independent of the actual provider deployment or version. The supplied proxy example points each group at a local OpenAI-compatible endpoint. For a hosted service, configure its real provider model ID in LiteLLM and review privacy terms first. The classifier never needs provider credentials.

## Add a model

1. Configure a model group in LiteLLM, for example `research-v2`.
2. Add `"research": "research-v2"` to `targets`. Keys identify router aliases, values are the exact model IDs sent to LiteLLM. Use at most 128 aliases. Names start with an alphanumeric character and may contain letters, digits, dots, underscores or hyphens. The alias `auto` is reserved.
3. Set a default or insert an ordered rule. For example, put the following object before broader conditions to send complex German or French requests to that deployment.

```json
{"name":"advanced-research","languages":["de","fr"],"levels":["complex"],"target":"research"}
```

4. Leave `expose` empty to allow only `auto`. Adding `"research"` to that array advertises it in `/v1/models` and allows **every authenticated client** to bypass automatic selection for that alias. Direct selection can still trigger the configured global fallback.

## Rule evaluation

The model scores the last user question. For a short follow-up it can also score the preceding user question in the same transcript. No earlier request is recalled. A harder continuation can escalate. The `level` reflects confidence and follow-up policy. The final target is selected separately.

The first matching rule wins. Conditions within one rule must all match. Values inside an array are alternatives. Omit a condition to ignore it.

| Condition | Meaning |
| --- | --- |
| `levels` | One of `simple`, `standard`, `complex` after confidence and continuation handling |
| `languages` | Two- or three-letter lowercase language hints, including `und` for unknown |
| `contains` | Case-insensitive literal substrings in the last user text |
| `min_chars` | Minimum transcript text length including function arguments, excluding schemas |
| `max_confidence` | Upper bound on the highest score before policy overrides |
| `tools` | Presence or absence of offered tools, calls or tool messages |
| `structured` | Presence or absence of a non-text response format |

When no rule matches, a low-confidence classification uses `uncertain`. Other requests use the three `defaults`. Users can influence selections through their text. Do not rely on these rules to enforce quotas, privacy boundaries, geographic residency or access restrictions.

## API limits

- Send the router bearer key except for liveness and readiness probes. [Anthropic requests](anthropic.md) also accept the router key in `x-api-key`. Use different credentials for Open WebUI and LiteLLM. Secrets belong in the environment.
- `POST /v1/route` accepts `prompt` or `messages`, plus optional `tools` and `response_format`. It returns an alias, class, normalized scores, language hint, confidence, decision reason, matched rule, classifier source and batch timing. No provider call occurs.
- `POST /v1/chat/completions` accepts Chat Completions text or text-part arrays and function calling. Supported roles include system, developer, user, assistant and tool. Send history on each request. End with a user message or tool result. Use one completion per request. SSE streaming and optional usage reports are supported.
- Image and audio content, arbitrary provider parameters, `store: true`, session IDs in JSON and extra fields are rejected. Tool execution occurs outside this service. The router omits user and metadata fields when forwarding. Tool compatibility and model context limits depend on the selected backend.
- Requests have a 1 MiB body limit, a 15-second upload deadline, up to 128 messages and up to 128,000 text characters. A saturated queue or exhausted inference deadline returns 503. See [capacity settings](upstream.md) for generator timeouts.

---

[Router settings →](settings.md) · [All guides](README.md)
