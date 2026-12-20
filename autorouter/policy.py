"""Model identifiers and upstream destinations come only from trusted configuration."""

import json
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .model import TIERS
from .routing import Decision

Level = Literal["simple", "standard", "complex"]
LEVELS = dict(zip(TIERS, ("simple", "standard", "complex"), strict=True))
Alias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$")]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Rule(Config):
    name: Alias
    target: Alias
    levels: list[Level] = Field(default_factory=list)
    languages: list[Annotated[str, Field(pattern=r"^[a-z]{2,3}$")]] = Field(
        default_factory=list
    )
    contains: list[
        Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")]
    ] = Field(default_factory=list, max_length=32)
    min_chars: int = Field(default=0, ge=0)
    tools: bool | None = None
    structured: bool | None = None
    max_confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def bounded(self):
        if not (
            self.levels
            or self.languages
            or self.contains
            or self.min_chars
            or self.tools is not None
            or self.structured is not None
            or self.max_confidence is not None
        ):
            raise ValueError("A rule needs a condition")
        return self

    def matches(self, decision, prompt, chars, tools, structured):
        return (
            (not self.levels or LEVELS[decision.model] in self.levels)
            and (not self.languages or decision.language in self.languages)
            and chars >= self.min_chars
            and (self.tools is None or self.tools == tools)
            and (self.structured is None or self.structured == structured)
            and (
                self.max_confidence is None
                or decision.confidence <= self.max_confidence
            )
            and (
                not self.contains
                or any(word.casefold() in prompt for word in self.contains)
            )
        )


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate routing configuration key")
        result[key] = value
    return result


class Policy(Config):
    targets: dict[Alias, Annotated[str, Field(pattern=r"^[!-~]{1,256}$")]] = Field(
        min_length=1, max_length=128
    )
    defaults: dict[Level, Alias]
    uncertain: Alias
    expose: list[Alias] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def references(self):
        if set(self.defaults) != set(LEVELS.values()) or "auto" in self.targets:
            raise ValueError("Define every level and reserve auto for the router")
        refs = {
            *self.defaults.values(),
            self.uncertain,
            *self.expose,
            *(r.target for r in self.rules),
        }
        if not refs.issubset(self.targets):
            raise ValueError("Unknown routing target")
        if len(set(self.expose)) != len(self.expose) or len(
            {r.name for r in self.rules}
        ) != len(self.rules):
            raise ValueError("Duplicate exposed alias or rule")
        return self

    @classmethod
    def load(cls):
        filename = os.getenv("ROUTER_CONFIG")
        if not filename:
            return cls(
                targets={t: t for t in TIERS},
                defaults={v: k for k, v in LEVELS.items()},
                uncertain=TIERS[1],
            )
        return cls.model_validate(
            json.loads(
                Path(filename).read_text(encoding="utf-8"), object_pairs_hook=unique
            )
        )

    def resolve(
        self, decision: Decision, prompt: str, chars: int, tools=False, structured=False
    ):
        folded = prompt.casefold()
        for rule in self.rules:
            if rule.matches(decision, folded, chars, tools, structured):
                return rule.target, rule.name
        if decision.reason == "low_confidence":
            return self.uncertain, "uncertain"
        return self.defaults[LEVELS[decision.model]], "default"
