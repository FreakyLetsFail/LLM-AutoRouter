# Open multilingual routing data

[Download train.jsonl](https://raw.githubusercontent.com/FreakyLetsFail/LLM-AutoRouter/main/data/train.jsonl) · [Train a Llama adapter](../docs/llama.md) · [Contribute prompts](../CONTRIBUTING.md)

This corpus teaches a router to estimate how hard a request is. Each training target is a single word. Your [routing policy](../docs/configuration.md) decides which local model or LiteLLM group handles that difficulty.

| Label | Intended task | Example operation | Initial rows |
| --- | --- | --- | ---: |
| `simple` | Bounded lookup or transformation | Extract the largest value in a CSV column | 4,000 |
| `standard` | Routine explanation or creation | Explain a sales trend for a team meeting | 4,000 |
| `complex` | Advanced reasoning or interacting constraints | Design a test to separate two competing explanations for the trend | 4,000 |

The initial release has 12,000 unique user texts. English and German have 826 examples each. Arabic, Chinese, Dutch, French, Hindi, Italian, Japanese, Korean, Polish, Portuguese, Russian, Spanish and Turkish have 796 each. Language refers to the request. Embedded material such as a product review can be in English.

## Read the data

Each UTF-8 line is a JSON object with `id`, `language`, `family` and `messages`. Pass the system instruction and user task to the classifier. Use the assistant reply as the target. Exclude metadata from model inputs because IDs and source groups can reveal labels. Shuffle before fitting. Treat embedded code and log examples as inert text.

```python
import json
from pathlib import Path

with Path("data/train.jsonl").open(encoding="utf-8") as rows:
    record = json.loads(next(rows))
    prompt = record["messages"][:2]
    label = record["messages"][2]["content"]
    print(prompt, label)
```

## Provenance and reproducibility

| Source | Initial rows |
| --- | ---: |
| [Original development tasks](../test_prompts.json) and [multilingual tasks](../tests/data/multilingual.json) | 105 |
| [Earlier synthetic set](../docs/dataset.md), 405 templates with eight variations | 3,240 |
| [Three Luna agents' templates](../training/cases), 15 languages × 12 task families × 3 labels × [16 inputs](../training/inputs.py) | 8,640 |
| [Standalone starter contributions](../training/community/starter.jsonl) | 15 |

The new templates cover transit, reviews, education, support, calendars, editing, Python, operations, sales, campaigns, energy and accessibility. The same input appears with different requested operations to help distinguish task difficulty from input length. No production conversations or router traffic were collected. The [Apache License 2.0](../LICENSE) covers this dataset and the repository code. External model weights have separate terms.

Run from the repository root with Python 3.12. These commands use the standard library and local files. The check regenerates the data in memory, verifies the published bytes and prints the counts and SHA-256. To reproduce a particular version, check out its Git commit first.

```sh
python -m training.corpus --check
# Only after editing source examples, rebuild the tracked file.
python -m training.corpus --build
python -m training.corpus --check
```

## How to interpret results

These are synthetic single-turn examples with assigned difficulty labels. Related prompts share templates, translations and input material. The row count overstates the number of independent tasks. Style and length can still predict labels. Language coverage does not imply native-speaker review or equal model performance. Evaluate multi-turn follow-ups, long documents, tool calls and your own model choices separately.

Keep [45 validation tasks](../tests/data/holdout.json) and [90 acceptance tasks](../tests/data/acceptance.json) out of fitting. The builder rejects duplicate IDs and repeated user texts inside training or across training and evaluation after Unicode NFKC normalization, case folding and whitespace normalization. It cannot detect all paraphrases. Avoid random row splits. Group related scenarios and translations together when building new tests. The public evaluations have already been used to assess the shipped router. Use fresh independent tasks for claims about generalization.
