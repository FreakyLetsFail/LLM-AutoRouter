"""Reproducible, uncached evaluation and temperature calibration."""

import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

from autorouter.model import TIERS
from autorouter.routing import Query, Router, rescale


def read_cases(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list")
    for row in rows:
        if row["expected_model"] not in TIERS or not row["prompt"].strip():
            raise ValueError("Invalid evaluation row")
    return rows


def metrics(rows):
    matrix = {t: dict.fromkeys(TIERS, 0) for t in TIERS}
    hit, total = Counter(), Counter()
    loss = 0
    for row in rows:
        truth, choice = row["expected_model"], row["actual_model"]
        matrix[truth][choice] += 1
        lang = row.get("language", "und")
        total[lang] += 1
        hit[lang] += truth == choice
        loss -= math.log(max(row["probabilities"][truth], 1e-12))
    f1 = []
    for tier in TIERS:
        denom = sum(matrix[tier].values()) + sum(x[tier] for x in matrix.values())
        if denom:
            f1.append(2 * matrix[tier][tier] / denom)
    return {
        "samples": len(rows),
        "correct": sum(hit.values()),
        "accuracy": sum(hit.values()) / len(rows),
        "macro_f1": sum(f1) / len(f1),
        "log_loss": loss / len(rows),
        "by_language": {k: {"correct": hit[k], "samples": n} for k, n in total.items()},
        "confusion_expected_by_actual": matrix,
    }


def calibrate(rows):
    # Fit one scalar on a *separate* development split. No checkpoint is modified.
    def objective(temp):
        return -sum(
            math.log(max(rescale(r["probabilities"], temp)[r["expected_model"]], 1e-12))
            for r in rows
        ) / len(rows)

    best = min((i / 20 for i in range(5, 101)), key=objective)
    return {"temperature": best, "before": objective(1), "after": objective(best)}


def evaluate(path, *, backend=None, batch=1, repeat=1, fit=False):
    if not 1 <= batch <= 128 or repeat < 1:
        raise ValueError("Choose batch 1..128 and repeat >= 1")
    cases = read_cases(path)
    start = perf_counter()
    router = Router(backend)
    if fit:
        router.temperature = 1
    router.route("Warm up the router.")
    startup = perf_counter() - start
    rows, latencies = [], []
    start = perf_counter()
    for iteration in range(repeat):
        for i in range(0, len(cases), batch):
            part = cases[i : i + batch]
            tick = perf_counter()
            results = router.route_many([Query(c["prompt"]) for c in part])
            latencies.append(1000 * (perf_counter() - tick))
            if not iteration:
                for case, result in zip(part, results, strict=True):
                    record = asdict(result)
                    record["actual_model"] = record.pop("model")
                    record["detected_language"] = record.pop("language")
                    rows.append(
                        {
                            "expected_model": case["expected_model"],
                            "language": case.get("language", "und"),
                            **record,
                        }
                    )
    elapsed = perf_counter() - start
    report = {
        **metrics(rows),
        "backend": router.backend,
        "device": router.device,
        "batch_size": batch,
        "repeat": repeat,
        "temperature": router.temperature,
        "min_confidence": router.min_confidence,
        "hybrid_threshold": router.gate,
        "startup_seconds": startup,
        "batch_p50_ms": median(latencies),
        "batch_p95_ms": sorted(latencies)[math.ceil(len(latencies) * 0.95) - 1],
        "prompts_per_second": len(rows) * repeat / elapsed,
        "language_hits": sum(r["detected_language"] == r.get("language") for r in rows),
    }
    if fit:
        report["calibration"] = calibrate(rows)
    return {"summary": report, "results": rows}
