<h1 align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="LLM AutoRouter · OpenAI, Anthropic, LiteLLM">
</h1>

<p align="center">
  <a href="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/ci.yml"><img src="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push" alt="Router CI"></a>
  <a href="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/security.yml"><img src="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/security.yml/badge.svg?branch=main&amp;event=push" alt="Security"></a>
</p>

<p align="center">
  <a href="#try-it-locally">Quick start</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="data/README.md">Training data</a> ·
  <a href="CONTRIBUTING.md">Contribute</a> ·
  <a href="README.de.md"><strong>Deutsch</strong></a>
</p>

**Pick `auto` once in your chat app.** LLM AutoRouter classifies each request locally and picks a model using your rules. You can change which model handles code, long conversations or difficult questions without reconfiguring every client.

## One chat, four possible routes

Here’s how the CPU router handles four questions about queues with the [example policy](examples/routes.json). Each row is a separate request to `auto`.

| You ask | Router decision |
| --- | --- |
| What is a queue? | `haiku` for a simple definition |
| Explain how a job queue works. | `sonnet` for a standard explanation |
| Write a Python function to retry a failed job. | `gpt-5.5` via the Python rule |
| Design a distributed queue with failover. | `opus` for a complex design |

These names are aliases. You can [point them at your own models](docs/configuration.md#add-a-model), including locally hosted ones. The first matching rule wins.

## Try it locally

With **Python 3.12** and a macOS or Linux shell, run a routing preview on your CPU. It needs no GPU, provider key or model download.

```sh
git clone https://github.com/FreakyLetsFail/LLM-AutoRouter.git
cd LLM-AutoRouter
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export ROUTER_CONFIG=examples/routes.json
python main.py route 'Write a Python function to retry a failed job.'
```

Look for these fields in the JSON output.

```json
{"level": "standard", "rule": "routine-code", "model": "gpt-5.5"}
```

The classifier picked the standard tier. The Python rule selected `gpt-5.5` instead of the usual `sonnet`. Try changing that rule’s `target` in [routes.json](examples/routes.json) and run the command again.

**[Start the HTTP server →](docs/getting-started.md#start-the-api)** The preview only shows the decision. To get an answer, connect a model server.

## Connect your stack

| I want to… | Start here |
| --- | --- |
| Select `auto` in Open WebUI | [Connect Open WebUI and LiteLLM](docs/integration.md) |
| Use an existing OpenAI client | [Chat Completions, streaming and tools](docs/api.md#chat-completions) |
| Use the Anthropic SDK or route directly to Claude | [Messages, token counts and model discovery](docs/anthropic.md) |
| Run a multilingual classifier on CPU or CUDA | [Set up the adaptive backend](docs/getting-started.md#enable-the-multilingual-classifier) |
| Deploy on one or more NVIDIA GPUs without internet access | [Stage and verify the offline stack](docs/deployment.md) |
| Tune throughput or diagnose a failed request | [Capacity settings](docs/settings.md) · [Troubleshooting](docs/api.md#troubleshooting) |

**How do follow-ups work?** Send the relevant turns in `messages`. A short “Why?” can keep the previous difficulty tier. The HTTP router retains no chat history, prompt fingerprints or response cache.

> [!IMPORTANT]
> Classification runs locally. Generation and token counting send the conversation to the selected backend. For a private deployment, verify retention in Open WebUI, LiteLLM and every model service, and restrict outbound traffic. [Privacy checklist](SECURITY.md)

## How well does it route?

On [90 separately written test prompts](tests/data/acceptance.json), the adaptive backend matched **68 of 90** difficulty labels (75.6%). The trained classifier alone matched 65 and the CPU rules matched 54. Adaptive routing underestimated 11 of 30 complex prompts. If a task must go to a particular model, use an explicit rule.

These results measure agreement with the labels. Answer quality, cost and latency depend on your deployment. [See the confusion matrix and load tests](docs/evaluation.md).

## Build a better router with us

[**Download 12,000 labeled prompts**](https://raw.githubusercontent.com/FreakyLetsFail/LLM-AutoRouter/main/data/train.jsonl) across **15 languages**. The synthetic training set contains 4,000 examples per difficulty level. The [dataset card](data/README.md) explains how the examples were made and where they overlap in style.

The bundled Laya classifier uses an [earlier set of 3,345 examples](docs/evaluation.md#data-splits-for-the-shipped-classifier). You can [train a Llama adapter](docs/llama.md) or [refit the Laya head](docs/llama.md#alternative-for-the-shipped-classifier) with the full set.

**Know a question the router gets wrong?** [Contribute one fictional prompt](CONTRIBUTING.md#contribute-a-prompt), review a translation or [open an issue](https://github.com/FreakyLetsFail/LLM-AutoRouter/issues/new). Please keep real conversations and credentials private.

---

[Documentation](docs/README.md) · [Security checks](docs/security-checks.md) · [Report a vulnerability privately](https://github.com/FreakyLetsFail/LLM-AutoRouter/security/advisories/new)

[Apache 2.0](LICENSE) covers the project code, synthetic examples and bundled routing head. External model weights and third-party software keep their own licenses.
