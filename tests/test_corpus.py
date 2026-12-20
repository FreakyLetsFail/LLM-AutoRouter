import json
from collections import Counter

import pytest

from training import corpus
from training.llama import encode, evaluation_rows


def test_published_data_is_reproducible():
    artifact = corpus.TRAIN.read_bytes()
    assert corpus.render() == artifact
    records = [json.loads(line) for line in artifact.splitlines()]
    assert len(records) >= 12000
    assert len({r["id"] for r in records}) == len(records)
    for row in records:
        system, user, answer = row["messages"]
        assert [x["role"] for x in row["messages"]] == ["system", "user", "assistant"]
        assert system["content"] == corpus.SYSTEM and user["content"].strip()
        assert answer["content"] in corpus.LEVELS
    luna = [r for r in records if r["id"].startswith("luna-")]
    counts = Counter(
        (r["language"], r["family"], r["messages"][-1]["content"]) for r in luna
    )
    assert len(counts) >= 15 * 12 * 3
    assert set(counts.values()) == {16}
    assert all(
        x >= 4000
        for x in Counter(r["messages"][-1]["content"] for r in records).values()
    )


def test_legacy_mapping_and_private_evaluation_split(monkeypatch):
    cases = evaluation_rows("acceptance")
    assert len(cases) == 90
    assert len(evaluation_rows("holdout")) == 45
    for new, old in zip(cases, corpus.legacy(cases), strict=True):
        assert old["prompt"] == new["messages"][1]["content"]
        assert (
            old["expected_model"]
            == corpus.TIERS[corpus.LEVELS.index(new["messages"][2]["content"])]
        )
    monkeypatch.setattr(corpus, "records", lambda: cases)
    with pytest.raises(ValueError, match="overlap"):
        list(corpus.validated())


def test_normalized_duplicates_and_unsafe_placeholders(monkeypatch):
    rows = [
        corpus.example("a", "de", "colors", "Grün  und Blau", "simple"),
        corpus.example("b", "de", "colors", "GRÜN und blau", "complex"),
    ]
    monkeypatch.setattr(corpus, "records", lambda: rows)
    with pytest.raises(ValueError, match="Duplicate"):
        list(corpus.validated())
    for text in ("{input}", "<|eot_id|>", " "):
        with pytest.raises(ValueError):
            corpus.example("a", "en", "feature", text, "simple")


class Tokenizer:
    """Small deterministic fixture. No external model or training is needed."""

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        assert not kwargs["tokenize"]
        text = "".join(m["role"] + ">" + m["content"] + "!" for m in messages)
        return text + ("assistant>" if add_generation_prompt else "")

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return bytes(ids).decode().removesuffix("!")


def test_assistant_only_mask_and_length_guard():
    tokenizer = Tokenizer()
    row = corpus.example("a", "de", "test", "Übersetze: guten Tag", "simple")
    packed = encode(row, tokenizer, 1024)
    assert bytes(x for x in packed["labels"] if x != -100) == b"simple!"
    assert (
        len(packed["labels"])
        == len(packed["input_ids"])
        == len(packed["attention_mask"])
    )
    with pytest.raises(ValueError, match="max-length"):
        encode(row, tokenizer, 3)
    tokenizer.decode = lambda *a, **kw: "wrong"
    with pytest.raises(ValueError, match="boundary"):
        encode(row, tokenizer, 1024)
