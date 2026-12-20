# Security and privacy

Use [GitHub private vulnerability reporting](https://github.com/FreakyLetsFail/LLM-AutoRouter/security/advisories/new) or contact the maintainer privately. Include a synthetic reproduction. Never post credentials or live conversations in issues, pull requests or logs.

## Scope of the router

- The HTTP service requires a router key (Bearer or, for Anthropic requests, `x-api-key`) and handles conversations only in the current request. It does not write request records, store chat content, retain prompt hashes, collect training data or keep a response cache. Supply context in the messages array. A session header has no effect. JSON session IDs and requests for stored completions are rejected.
- The server constructs the destination, credential and model ID from operator settings. It excludes user and metadata fields, does not forward incoming headers and never executes functions. Prompts can influence selection among configured aliases. Routing rules are not authorization controls. Every automatic destination, manual alias and fallback must be approved for every caller and data class on this instance.
- [Anthropic Messages](docs/anthropic.md) and token counting send the supplied conversation to the selected backend. Only assign aliases to direct Claude access if external processing is approved. A configured fallback can also cross provider boundaries. The default Compose stack forces local-only endpoints.
- Keys grant access to chat, routing and aggregate metrics. Use a separate instance and credentials for clients with distinct trust boundaries. Use a dedicated, minimally scoped LiteLLM credential. Keep secrets and local configuration out of Git.
- Only aggregate counters and optional per-key rate limit balances with refill times survive requests. The batch queue, request bodies, GPU buffers and network connections use volatile memory. Timeouts cannot interrupt an already running device kernel. Freed memory is not securely erased. Restrict host access, disable core dumps and persistent swap, and use encrypted storage where applicable.
- No access logs are enabled in the shipped server entry points. Keep verbose logging, tracing, prompt analytics and HTTP capture disabled. The Compose services discard container logs. Never pass private prompts as CLI arguments or commit customer data as training or evaluation examples.
- Require TLS for traffic across machines. The example uses loopback. Keep the listener private, terminate TLS at a trusted gateway with logging disabled and apply connection, rate, size and generation quotas. Block external network access for offline deployments. Limit access to the model files, configuration, Docker socket and process environment.
- Open WebUI, LiteLLM, the model servers and any reverse proxies each have their own data handling. Review [the complete deployment checklist](docs/integration.md) before processing sensitive data. Test regular and privileged accounts, retries, disconnected streams, validation errors and generator failures using synthetic markers. A hosted model alias alone provides no data retention guarantee.

## Upgrading from a development build

Stop old workers. Remove obsolete `SESSION_*` and `ROUTER_CACHE_SIZE` settings. A former SQLite database, logs, backups and previously saved Open WebUI chats are outside this release's control. Inventory and handle them under your deletion policy. This version never reads those databases or deletes existing records.

## Maintenance

The [security guide](docs/security-checks.md) describes the checks that block merges, package and container updates, model integrity checks, reporting and incident response. Review unfixed high-severity container findings before deploying. An automated pass does not certify the deployment. Validate the complete GPU image, driver and models on your hardware.
