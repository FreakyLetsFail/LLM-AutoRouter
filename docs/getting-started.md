[Documentation](README.md)  /  Getting started

# From a question to a routed answer

You can try model selection on a laptop. The first two steps only classify synthetic examples. You'll need an upstream model for the final chat request.

## Preview a route

Use Python 3.12. The commands below assume a macOS or Linux shell and a fresh checkout. If you already ran the [README quick start](../README.md#try-it-locally), continue with [Start the API](#start-the-api).

```sh
git clone https://github.com/FreakyLetsFail/LLM-AutoRouter.git
cd LLM-AutoRouter
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export ROUTER_CONFIG=examples/routes.json
python main.py route 'What is a queue?'
```

Expect `model` to be `haiku` and `level` to be `simple`. Use the [verified dependency locks](security-checks.md#reproduce-the-checks) on Linux x86-64 build hosts. For Windows PowerShell, create the environment with `py -3.12 -m venv .venv`, activate it with `.\.venv\Scripts\Activate.ps1` and set variables with `$env:ROUTER_CONFIG = "examples/routes.json"`.

## Start the API

In the repository root, create a private `.env` with a random router key. The command refuses to overwrite an existing file. If you already have one, check `ROUTER_API_KEYS`, `ROUTER_CONFIG` and `ROUTER_BACKEND` against [.env.example](../.env.example). Exported shell variables take precedence.

```sh
umask 077
python - <<'PY'
from pathlib import Path
import secrets

with Path(".env").open("x", encoding="utf-8") as file:
    file.write("ROUTER_API_KEYS=" + secrets.token_urlsafe(32) + "\n")
    file.write("ROUTER_CONFIG=examples/routes.json\nROUTER_BACKEND=rules\n")
    file.write("UPSTREAM_BASE_URL=http://127.0.0.1:4000/v1\n")
PY
python main.py serve
```

The server listens on `127.0.0.1:8000`. Keep it running. In a **second terminal**, change to the same repository root and run the following commands. The client reads one key from the local file without printing it.

```sh
. .venv/bin/activate
export ROUTER_CLIENT_KEY="$(python -c 'from dotenv import dotenv_values; print(dotenv_values(".env")["ROUTER_API_KEYS"].split(",")[0].strip())')"
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/v1/route \
  -H "Authorization: Bearer $ROUTER_CLIENT_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Design a distributed queue with failover."}'
```

The first response reports readiness. The second should include `"model":"opus"` and `"level":"complex"`. The router has made a decision without calling a model server. If something differs, check [common causes](api.md#troubleshooting).

## Get an answer

1. Start a [local LiteLLM proxy](integration.md#1-configure-a-dedicated-litellm-proxy) or use your existing one. Check that the selected group exists in the proxy.
2. Stop the router with Ctrl+C. In the private `.env`, set `UPSTREAM_BASE_URL` to your proxy's `/v1` URL and `UPSTREAM_API_KEY` to a separate, restricted proxy credential. Keep the client and upstream keys distinct.
3. Restart with `python main.py serve`. From the second terminal, try [Chat Completions](api.md#chat-completions) or [Anthropic Messages](anthropic.md#use-the-local-litellm-proxy). Generation may incur charges if a hosted backend is configured.
4. For a graphical client, [connect Open WebUI](integration.md#3-connect-open-webui). Select `auto` and try two related questions.

## Enable the multilingual classifier

The default `rules` backend works without model files. On a connected build machine, install the neural dependencies and stage the pinned Laya snapshot. Use a separate environment for neural deployments.

```sh
python3.12 -m venv .venv/neural
. .venv/neural/bin/activate
python -m pip install -r requirements-gpu.txt
python -m autorouter.prepare
ROUTER_BACKEND=adaptive ROUTER_DEVICE=cpu python main.py route 'Erkläre die Gezeiten.'
ROUTER_BACKEND=adaptive python main.py serve
```

Stop the earlier server first. Use `python -m autorouter.prepare --cached` if the required snapshot is already cached. Neural startup verifies its files and stops on a missing or altered snapshot. For a disconnected NVIDIA host, use the [offline staging procedure](deployment.md) and review [outstanding GPU base image findings](security-checks.md#gpu-base-image-review).

## Command-line reference

Run commands in the repository root with the chosen virtual environment active. Use fictional prompts because shells may retain command history.

| Command | Behavior |
| --- | --- |
| `python main.py route 'What is a queue?'` | Print a single routing decision. |
| `python main.py interactive` | Try follow-ups in the terminal. The loop carries the previous difficulty tier. Enter `/reset` to clear it or `exit` to quit. |
| `python main.py serve` | Start the API. Defaults to `--host 127.0.0.1 --port 8000`. Keep the listener private. |
| `python main.py evaluate tests/data/holdout.json` | Compare difficulty labels on a validation set. [Evaluation options](evaluation.md) |
| `python main.py --help` | List commands. Add `--help` after a subcommand to inspect its flags. |

[API examples →](api.md) · [Router settings](settings.md) · [All guides](README.md)
