[Documentation](README.md)  /  [Project overview](../README.md)

# Original synthetic training subset

This page describes the 3,240 variations used by the bundled Laya head. All of them are included in the [12,000-example corpus](../data/README.md). See the [Llama guide](llama.md) to train with the full set.

Generate the JSON file from the repository root with Python 3.12. This reads only the bundled UTF-8 templates. It needs no package installation, network access, user traffic, or evaluation files.

```sh
python -m training.generate training-prompts.json
```

For direct training, use `from training.generate import generate` and iterate over `generate()`. Every row contains `id`, `language`, `prompt` and `expected_model`. Feed **only the prompt** to the classifier. Labels stand for bounded operations (`mini`), routine generation or explanation (`chatgpt5.6`), and tasks requiring explicit guarantees or multi-step reasoning (`opus`).

## Composition

There are 3,240 unique prompts from 405 authored templates with eight input variations each. Each of the 15 languages contributes 72 prompts per tier. The languages are English, German, Spanish, French, Italian, Portuguese, Dutch, Polish, Turkish, Russian, Arabic, Hindi, Chinese, Japanese and Korean.

The task families cover purchasing, Python, accounting, public programs, arithmetic and proofs, incident logs, schedules, customer support and storage systems. Each language includes short proof requests and long extraction tasks. Related requests use the same code, CSV tables, logs or fictional English emails across tiers. This makes the desired operation matter even when the data is identical. Some tasks intentionally lack information and require identifying missing assumptions.

Each consecutive block of 45 rows covers all language and tier combinations for one family and input. For limited compute, a prefix of 405 rows covers all nine families. Use `--seed` to change order without changing the underlying corpus. IDs identify positions in that ordering. Shuffle the selected examples again for gradient-based training.

## Limitations

These labels reflect intended task difficulty, not measured output quality or model cost. The prompts are synthetic and share translated structures. They do not represent 3,240 independent user intents. Avoid random row splits for quality claims. Use separately written evaluation tasks without overlapping templates, and check performance by language and tier before deploying. The generator does not read or modify evaluation datasets.

---

[Full training corpus →](../data/README.md) · [All guides](README.md)
