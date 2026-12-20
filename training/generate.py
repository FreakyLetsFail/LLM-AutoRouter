"""Generate a balanced multilingual development corpus with no model or network."""

import argparse
import json
from pathlib import Path
from random import Random

TIERS = ("mini", "chatgpt5.6", "opus")
# Each column is a coherent scenario. The *same* values, identifiers, logs
# and source documents are given to all three tiers.
PROJECTS = ("Atlas", "Selva", "Kite", "Coral", "Delta", "Nami", "Orion", "Lumen")
STORES = (
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Redis",
    "Cassandra",
    "MariaDB",
    "SQLite",
    "DynamoDB",
)
CODE = (
    "balance[user] = balance.get(user, 0) + credit",
    "seats[train] -= party_size",
    "visits[url] = visits.get(url, 0) + 1",
    "total[team] += points",
    "stock[item] = stock[item] - quantity",
    "minutes[project] += duration",
    "bytes_sent[client] += size",
    "remaining[plan] = remaining[plan] - cost",
)
INCIDENTS = (
    "orders 503 upstream timeout",
    "media 504 backend stalled",
    "profiles 500 write conflict",
    "checkout 502 connection reset",
    "search 429 queue full",
    "reports 503 workers exhausted",
    "calendar 500 deadlock detected",
    "billing 502 TLS handshake failed",
)
REQUESTS = (
    "Please cancel my renewal. I was told it would be free.",
    "The parcel is marked as delivered, but I have not received it.",
    "I paid for 6 seats, yet only 4 people can sign in.",
    "My bicycle arrived without the battery. Can I get a replacement?",
    "Can you move my booking to Friday? I cannot pay another fee.",
    "Our team lost access to the shared folder after the upgrade.",
    "Two tickets were charged to my card. I ordered one.",
    "Why has my student discount disappeared from the new invoice?",
)


def _values(i, topic):
    rng = Random(299 + i)
    project = PROJECTS[i]
    ledger = ["id,account,EUR,status"]
    for row in range(10 + i * 2):
        fields = (
            1000 + i * 50 + row,
            rng.choice(PROJECTS),
            rng.randint(8, 499),
            rng.choice(("paid", "pending", "refunded")),
        )
        ledger.append(",".join(map(str, fields)))
    log = "\n".join(
        f"{h}:0{j}:12Z node={j % 2} GET /{INCIDENTS[i]}"
        for j, h in enumerate([8 + i] * 3)
    )
    return dict(
        nl="\n",
        p=rng.randint(19, 85),
        q=i + 3,
        d=5 + i * 2,
        topic=topic,
        code=CODE[i],
        ledger="\n".join(ledger),
        log=log,
        n=(2, 3, 5, 7, 11, 13, 17, 19)[i],
        t=f"{9 + i:02d}:{rng.choice((15, 35, 55))}",
        m=rng.randint(36, 159),
        tool=STORES[i],
        mail=f"From: {project.lower()}@example.org\n{REQUESTS[i]}",
    )


def generate(seed: int = 312):
    """Yield all rows in stratified blocks. Seed affects order only."""
    lines = Path(__file__).with_name("tasks.txt").read_text(encoding="utf-8").strip()
    rng = Random(seed)
    blocks = {}
    for locale in lines.split("\n\n"):
        header, *tasks = locale.splitlines()
        lang, *topics = header.split("|")
        if len(topics) != 8 or len(tasks) != 9:
            raise ValueError(f"Bad locale {lang}")
        for i, topic in enumerate(topics):
            values = _values(i, topic)
            for family, task in enumerate(tasks):
                for tier, template in zip(TIERS, task.split("|"), strict=True):
                    row = {
                        "language": lang,
                        "prompt": template.format(**values),
                        "expected_model": tier,
                    }
                    blocks.setdefault((family, i), []).append(row)
    # Spread task families across early batches for CPU-limited experiments.
    indices = list(range(8))
    rng.shuffle(indices)
    number = 1
    for i in indices:
        families = list(range(9))
        rng.shuffle(families)
        for family in families:
            block = blocks[family, i]
            rng.shuffle(block)
            for row in block:
                yield {"id": number, **row}
                number += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=312)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(list(generate(args.seed)), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
