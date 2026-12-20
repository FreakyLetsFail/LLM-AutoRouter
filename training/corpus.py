"""Rebuild or verify the public routing corpus. Uses only Python's standard library."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .generate import TIERS, generate
from .inputs import FAMILIES, materials, subjects

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = ROOT / "data/train.jsonl"
SYSTEM = (
    "Classify the difficulty of the user's task. Reply with exactly one label: "
    "simple for a bounded lookup or transformation, standard for ordinary explanation or creation, "
    "complex for advanced reasoning or interacting constraints. Do not solve the task."
)
LEVELS = ("simple", "standard", "complex")
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,80}")
LANG = re.compile(r"[a-z]{2,3}")


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def example(key, lang, family, text, level):
    if not (ID.fullmatch(key) and ID.fullmatch(family) and LANG.fullmatch(lang)):
        raise ValueError(f"Invalid metadata for {key}")
    if level not in LEVELS or not text.strip() or len(text) > 16000:
        raise ValueError(f"Invalid example {key}")
    if any(t in text for t in ("{input}", "<|", "|>", "\x00")):
        raise ValueError(f"Placeholder or special token in {key}")
    return {
        "id": key,
        "language": lang,
        "family": family,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text.strip()},
            {"role": "assistant", "content": level},
        ],
    }


def labeled(row, source):
    level = LEVELS[TIERS.index(row["expected_model"])]
    return example(
        f"{source}-{row['id']}", row["language"], source, row["prompt"], level
    )


def records():
    for source, file in (
        ("original", "test_prompts.json"),
        ("multilingual", "tests/data/multilingual.json"),
    ):
        for row in json.loads((ROOT / file).read_text(encoding="utf-8")):
            yield labeled(row, source)
    for row in generate():
        yield labeled(row, "legacy")
    local = subjects()
    for path in sorted((HERE / "cases").glob("*.json")):
        for lang, families in json.loads(path.read_text(encoding="utf-8")).items():
            for i in range(16):
                inputs = materials(i, local[lang])
                for name, templates, material in zip(
                    FAMILIES, families, inputs, strict=True
                ):
                    for level, template in zip(LEVELS, templates, strict=True):
                        if template.count("{input}") != 1:
                            raise ValueError(f"Check the {lang} {name} placeholders")
                        # Put multiline fixtures after the task, with no dangling punctuation.
                        if material.startswith("\n"):
                            filename = {
                                "python": "sample.py",
                                "operations": "events.log",
                                "sales": "sales.csv",
                                "energy": "energy.csv",
                            }[name]
                            text = template.format(input=filename) + material
                        else:
                            text = template.format(input=material)
                        suffix = hashlib.sha256(template.encode()).hexdigest()[:10]
                        yield example(
                            f"luna-{lang}-{name}-{i + 1:02d}-{suffix}",
                            lang,
                            name,
                            text,
                            level,
                        )
    for path in sorted((HERE / "community").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if set(item) != {"id", "language", "family", "text", "level"}:
                raise ValueError(f"Unknown or missing fields in {path.name}")
            yield example(
                "community-" + item["id"],
                item["language"],
                item["family"],
                item["text"],
                item["level"],
            )


def validated():
    heldout = {
        norm(r["prompt"])
        for f in ("holdout", "acceptance")
        for r in json.loads((ROOT / f"tests/data/{f}.json").read_text(encoding="utf-8"))
    }
    ids = set()
    seen = set()
    for row in records():
        text = norm(row["messages"][1]["content"])
        if row["id"] in ids or text in seen or text in heldout:
            raise ValueError(f"Duplicate or evaluation overlap at {row['id']}")
        seen.add(text)
        ids.add(row["id"])
        yield row


def legacy(rows):
    for row in rows:
        _, user, target = row["messages"]
        yield {
            "id": row["id"],
            "language": row["language"],
            "prompt": user["content"],
            "expected_model": TIERS[LEVELS.index(target["content"])],
        }


def render():
    return b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for r in validated()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--legacy", type=Path, metavar="OUTPUT_JSON")
    args = parser.parse_args()
    data = render()
    if args.build:
        TRAIN.parent.mkdir(parents=True, exist_ok=True)
        TRAIN.write_bytes(data)
    elif not TRAIN.is_file() or TRAIN.read_bytes() != data:
        parser.error("Stale training corpus. Run python -m training.corpus --build")
    if args.legacy:
        args.legacy.parent.mkdir(parents=True, exist_ok=True)
        with args.legacy.open("x", encoding="utf-8") as file:
            json.dump(list(legacy(validated())), file, ensure_ascii=False, indent=2)
    counts = Counter(
        json.loads(line)["messages"][2]["content"] for line in data.splitlines()
    )
    print(sum(counts.values()), "examples", dict(counts))
    print("SHA256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
