[LLM AutoRouter](../README.md)  /  Documentation  ·  [Deutsch](../README.de.md)

# What would you like to do?

**[Try your first route](getting-started.md)** if you're new here. With Python 3.12 you can see which model would receive a question before connecting any provider.

| Goal | Guide | Example or reference |
| --- | --- | --- |
| Run a local preview and start the API | [Getting started](getting-started.md) | [CLI commands](getting-started.md#command-line-reference) |
| Use one model in Open WebUI | [Open WebUI and LiteLLM](integration.md) | [Proxy configuration](../examples/litellm/config.yaml) |
| Send requests from an application | [HTTP API and errors](api.md) | [Chat Completions](api.md#chat-completions) |
| Use Claude or the Anthropic SDK | [Anthropic Messages](anthropic.md) | [Mixed deployment](../examples/routes.anthropic.json) |
| Change a routing decision | [Models and rule order](configuration.md) | [Example policy](../examples/routes.json) |
| Set limits, timeouts and failover | [Router settings](settings.md) | [Upstream settings](upstream.md) |
| Deploy on a GPU server | [Offline deployment](deployment.md) | [GPU configuration](../.env.gpu.example) |
| Check privacy and dependencies | [Security boundaries](../SECURITY.md) | [Checks and incident response](security-checks.md) |
| Understand accuracy and speed | [Evaluation](evaluation.md) | [Local load test](evaluation.md#local-load-test) |
| Train with your own examples | [Llama and Laya recipes](llama.md) | [Full corpus](../data/README.md) · [Original subset](dataset.md) |
| Improve the project | [Contributing](../CONTRIBUTING.md) | [Add one prompt](../CONTRIBUTING.md#contribute-a-prompt) |

## Where does my prompt go?

```mermaid
flowchart LR
    client["Chat app or SDK"] --> router["AutoRouter"]
    router -->|Preview| decision["Routing decision"]
    router -->|Chat or count| proxy["LiteLLM"]
    proxy --> models["Your models"]
    router -.->|Direct opt-in| claude["Claude API"]
```

1. **The client** sends the current conversation and requests `auto`. Include previous turns for follow-ups. An explicitly exposed alias skips automatic selection.
2. **AutoRouter** authenticates the request and checks its size. For `auto` it estimates difficulty locally, then checks your ordered rules. The first matching rule chooses an alias. A preview at `/v1/route` ends here.
3. **The gateway** resolves that alias to a configured model and credential. For generation and counting, it sends the conversation to the chosen upstream. A configured fallback can also receive it. Check [where data may be retained](../SECURITY.md) before sending private material.

## Find the implementation

| Area | Files |
| --- | --- |
| HTTP admission, limits and request validation | [api.py](../autorouter/api.py) · [messages.py](../autorouter/messages.py) |
| Batching, follow-ups and policy | [batching.py](../autorouter/batching.py) · [routing.py](../autorouter/routing.py) · [policy.py](../autorouter/policy.py) |
| Local classification and model integrity | [heuristics.py](../autorouter/heuristics.py) · [model.py](../autorouter/model.py) · [learned.py](../autorouter/learned.py) · [prepare.py](../autorouter/prepare.py) |
| Provider requests and streaming | [upstream.py](../autorouter/upstream.py) · [anthropic.py](../autorouter/anthropic.py) |
| Training data, evaluation and tests | [training/](../training) · [evaluation.py](../evaluation.py) · [tests/](../tests) |
| Staging, smoke tests and benchmarking | [scripts/](../scripts) · [Dockerfile](../Dockerfile) · [Compose](../compose.yaml) · [GPU overlay](../compose.gpu.yaml) |

[Back to the project](../README.md) · [Report a vulnerability privately](https://github.com/FreakyLetsFail/LLM-AutoRouter/security/advisories/new)
