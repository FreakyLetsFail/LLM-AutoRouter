# Contributing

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
