# Contributing

We welcome first-time contributors. A single natural prompt, a correction in a language you know or a hard case for the router is useful. You can [open an issue](https://github.com/FreakyLetsFail/LLM-AutoRouter/issues/new) with a fictional example, its expected difficulty and a short explanation. No GPU is needed.

## Contribute a prompt

1. Fork the repository and create a branch. Add a UTF-8 file under [training/community](training/community), such as `training/community/de-stock.jsonl`. Use one JSON object per line. See [the starter file](training/community/starter.jsonl).
2. Write an original synthetic request. Include any data the user would provide. Do not copy real chats, customer data, logs, private documents, personal details, secrets or third-party datasets. Only submit material you can license under Apache 2.0.
3. Pick a [difficulty label](data/README.md) based on the work required. Short expert questions and long easy extractions are particularly useful. Use a unique short ID and family name with lowercase ASCII letters, digits, hyphens or underscores, starting with a letter or digit. Use a two- or three-letter lowercase language code.

```json
{"id":"de-stock-01","language":"de","family":"inventory","level":"simple","text":"Im Regal liegen 6 rote, 9 blaue und 4 grüne Hefte. Welche Farbe kommt am häufigsten vor?"}
```

Rebuild and verify from the project root using only Python 3.12.

```sh
python -m training.corpus --build
python -m training.corpus --check
git diff --stat
```

Include the source file and regenerated `data/train.jsonl` in your pull request. Explain the label, language and origin, including any generator used. Mention whether a fluent speaker reviewed it. Never reuse validation or acceptance prompts or paraphrase them for training. To correct a generated example, edit the corresponding [template](training/cases) or [input](training/inputs.py) and rebuild. The CI check rejects stale files and normalized duplicates.

## Dependency and workflow changes

Keep the relevant requirements and [hash-verified locks](docs/security-checks.md) together in one pull request. Run `./scripts/lock.sh` with the pinned security tools after updating requirements. Verify action and binary checksums against upstream releases. Explain scanner exceptions individually. Use only synthetic inputs when adding regression tests. Submit changes through an up-to-date branch and wait for required checks.

## Contribute code

Use Python 3.12 and a fresh virtual environment. Install `requirements-dev.txt`, then run the checks below from the repository root.

```sh
ruff check .
ruff format --check .
python -m pytest -q
python main.py evaluate tests/data/acceptance.json
```

Include the behavior change and a regression test in your pull request. For routing changes, report the backend, data split, accuracy, macro F1, latency and hardware. Keep evaluation tasks out of training. Use independently written synthetic cases and label each by intended difficulty. Never submit production prompts, logs, credentials, customer documents or private model files.

To verify optional neural inference, install `requirements-gpu.txt` and stage the pinned checkpoint as described in the README. The offline neural test blocks socket connections. For GPU changes, include measured throughput and peak memory when available. Clearly identify untested configurations.

Read [SECURITY.md](SECURITY.md) before reporting a possible security issue. By contributing, you agree to license your contribution under the project's Apache License 2.0.
