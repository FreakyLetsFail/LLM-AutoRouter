"""Stateless scoring, then conversation policy. Cache entries never include history."""

import hashlib
import math
import os
from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import perf_counter

from . import heuristics
from .model import TIERS, Laya

STANDARD = TIERS[1]


def setting(name, default, minimum, maximum, cast=float):
    value = cast(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def rescale(scores, temperature):
    weights = {k: v ** (1 / temperature) for k, v in scores.items()}
    return {k: v / sum(weights.values()) for k, v in weights.items()}


@dataclass(frozen=True)
class Decision:
    model: str
    language: str
    probabilities: dict[str, float]
    confidence: float
    reason: str
    source: str
    cached: bool
    elapsed_ms: float


@dataclass(frozen=True)
class Query:
    prompt: str
    previous_tier: str | None = None
    prior_prompt: str | None = None
    owner: str = "local"

    @classmethod
    def from_turn(cls, turn, owner="local"):
        users = [m["content"] for m in turn.messages if m["role"] == "user"]
        return cls(
            users[-1], turn.previous_tier, users[-2] if len(users) > 1 else None, owner
        )


class Router:
    """Single inference worker. The API serializes access with a bounded batch queue."""

    def __init__(self, backend=None, *, cache_size=None):
        self.backend = backend or os.getenv("ROUTER_BACKEND", "rules")
        if self.backend not in ("rules", "laya", "hybrid", "learned", "adaptive"):
            raise ValueError(
                "ROUTER_BACKEND must be rules, laya, hybrid, learned or adaptive"
            )
        self.min_confidence = setting("ROUTER_MIN_CONFIDENCE", 0.5, 0, 1)
        self.temperature = setting("ROUTER_TEMPERATURE", 1, 0.1, 10)
        self.gate = setting("ROUTER_HYBRID_THRESHOLD", 0.70, 0, 1)
        self.limit = (
            setting("ROUTER_CACHE_SIZE", 2048, 0, 100000, int)
            if cache_size is None
            else cache_size
        )
        self.cache = OrderedDict()
        if self.backend in ("learned", "adaptive"):
            from .learned import Learned

            self.network = Learned()
        else:
            self.network = Laya() if self.backend != "rules" else None
        self.device = self.network.device if self.network else "cpu"
        self.counts = Counter()

    def _infer(self, texts):
        results = {}
        neural = {}
        for key, prompt in texts.items():
            rules = heuristics.classify(prompt)
            results[key] = (rules, "rules", heuristics.detect_language(prompt))
            if self.backend in ("laya", "learned") or (
                self.network and max(rules.values()) < self.gate
            ):
                neural[key] = prompt
        if neural:
            for key, scores in zip(
                neural, self.network.scores(list(neural.values())), strict=True
            ):
                rules, _, lang = results[key]
                if self.backend == "hybrid":
                    scores = {t: 0.45 * rules[t] + 0.55 * scores[t] for t in TIERS}
                results[key] = (scores, self.backend, lang)
        for key, (scores, source, lang) in results.items():
            if not all(math.isfinite(x) and x >= 0 for x in scores.values()):
                raise ValueError("Invalid scores")
            results[key] = (rescale(scores, self.temperature), source, lang)
        return results

    def _select(self, scores):
        top = max(scores, key=scores.get)
        if scores[top] < self.min_confidence:
            return STANDARD, "low_confidence"
        return top, "classification"

    def route_many(self, queries: list[Query]) -> list[Decision]:
        start = perf_counter()
        found, misses, jobs = {}, {}, []

        def lookup(text, owner):
            text = text.strip()
            if not text:
                raise ValueError("Empty prompt")
            # Sample both ends for very large documents. Forwarded text is never changed.
            if len(text) > 16384:
                text = text[:8192] + "\n…\n" + text[-8192:]
            key = hashlib.sha256(owner.encode() + b"\0" + text.encode()).digest()
            if key in self.cache:
                self.cache.move_to_end(key)
                found[key] = self.cache[key]
            else:
                misses[key] = text
            return key

        for q in queries:
            key = lookup(q.prompt, q.owner)
            previous = q.previous_tier
            prior_key = None
            if (previous or q.prior_prompt) and heuristics.is_followup(q.prompt):
                if not previous:
                    prior_key = lookup(q.prior_prompt, q.owner)
            else:
                previous = None
            jobs.append((key, previous, prior_key))
        fresh = self._infer(misses)
        if self.limit:
            self.cache.update(fresh)
            while len(self.cache) > self.limit:
                self.cache.popitem(last=False)
        found.update(fresh)
        decisions = []
        for key, previous, prior_key in jobs:
            scores, source, language = found[key]
            tier, reason = self._select(scores)
            if prior_key:
                previous, _ = self._select(found[prior_key][0])
            if previous in TIERS:
                # A terse follow-up keeps the specialist; an explicit harder task can escalate.
                if reason == "low_confidence" or TIERS.index(previous) >= TIERS.index(
                    tier
                ):
                    tier, reason = previous, "followup"
            self.counts[tier] += 1
            self.counts["cache_hits"] += key not in misses
            decisions.append(
                Decision(
                    tier,
                    language,
                    scores.copy(),
                    max(scores.values()),
                    reason,
                    source,
                    key not in misses,
                    (perf_counter() - start) * 1000,
                )
            )
        return decisions

    def route(self, prompt, previous_tier=None):
        return self.route_many([Query(prompt, previous_tier)])[0]
