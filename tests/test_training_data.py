import json
from collections import Counter
from itertools import product

from training.generate import generate

LANGUAGES = "en de es fr it pt nl pl tr ru ar hi zh ja ko".split()
LABELS = ["mini", "chatgpt5.6", "opus"]


def test_training_rows():
    rows = list(generate())
    texts = set()
    for i, row in enumerate(rows, 1):
        assert set(row) == {"prompt", "language", "expected_model", "id"}
        assert row["id"] == i
        text = " ".join(row["prompt"].casefold().split())
        assert text and text not in texts
        assert not any(t in text.split() for t in LABELS)
        assert "{" not in text and "}" not in text
        texts.add(text)
    assert len(rows) == len(texts) == 3240
    assert json.loads(json.dumps(rows, ensure_ascii=False)) == rows
    # Any prefix of complete blocks is balanced by language and tier.
    for i in range(0, len(rows), 45):
        counts = Counter((r["language"], r["expected_model"]) for r in rows[i : i + 45])
        assert counts == Counter(product(LANGUAGES, LABELS))


def test_reproducibility():
    rows = list(generate())
    assert rows == list(generate())
    other = list(generate(seed=42))
    assert rows != other
    assert {r["prompt"] for r in rows} == {r["prompt"] for r in other}


def test_range_and_shared_inputs():
    rows = list(generate())
    for language in LANGUAGES:
        samples = [r for r in rows if r["language"] == language]
        assert any(
            len(r["prompt"]) < 50 and r["expected_model"] == "opus" for r in samples
        )
        assert any(
            len(r["prompt"]) > 400 and r["expected_model"] == "mini" for r in samples
        )
        for marker in ["id,account,EUR,status", "@example.org", "node=", "stock[item]"]:
            counts = Counter(
                r["expected_model"] for r in samples if marker in r["prompt"]
            )
            assert set(counts) == set(LABELS) and len(set(counts.values())) == 1
