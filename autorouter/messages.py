"""Stateless Anthropic Messages inputs. Only client-defined tools are supported."""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .policy import Alias
from .routing import Query

Text = Annotated[str, Field(min_length=1, max_length=128000, pattern=r"\S")]
Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")]


class Body(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        cache_strings=False,
        allow_inf_nan=False,
        serialize_by_alias=True,
    )


class TextBlock(Body):
    type: Literal["text"]
    text: Text
    # Assistant text returned by the SDK can include a null citations field.
    citations: None = None


class ToolUse(Body):
    type: Literal["tool_use"]
    id: Name
    name: Name
    input: dict


class ToolResult(Body):
    type: Literal["tool_result"]
    tool_use_id: Name
    content: str | list[TextBlock] | None = None
    is_error: bool | None = None


class Thinking(Body):
    type: Literal["thinking"]
    thinking: str
    signature: Text


class Redacted(Body):
    type: Literal["redacted_thinking"]
    data: Text


UserBlock = Annotated[TextBlock | ToolResult, Field(discriminator="type")]
AssistantBlock = Annotated[
    TextBlock | ToolUse | Thinking | Redacted, Field(discriminator="type")
]


class User(Body):
    role: Literal["user"]
    content: Text | Annotated[list[UserBlock], Field(min_length=1, max_length=256)]

    def prompt(self):
        if isinstance(self.content, str):
            return self.content
        return "\n".join(b.text for b in self.content if isinstance(b, TextBlock))


class Assistant(Body):
    role: Literal["assistant"]
    content: Text | Annotated[list[AssistantBlock], Field(min_length=1, max_length=256)]


Turn = Annotated[User | Assistant, Field(discriminator="role")]


def _chars(block):
    if isinstance(block, TextBlock):
        return len(block.text)
    if isinstance(block, ToolUse):
        return len(json.dumps(block.input, ensure_ascii=False))
    if isinstance(block, ToolResult):
        if isinstance(block.content, str):
            return len(block.content)
        return sum(len(t.text) for t in block.content or [])
    if isinstance(block, Thinking):
        return len(block.thinking) + len(block.signature)
    return len(block.data)


class Tool(Body):
    type: Literal["custom"] | None = None
    name: Name
    description: str | None = None
    input_schema: dict
    strict: bool | None = None


class Choice(Body):
    type: Literal["auto", "any", "none", "tool"]
    name: Name | None = None
    disable_parallel_tool_use: bool | None = None

    @model_validator(mode="after")
    def check_name(self):
        if (self.type == "tool") != bool(self.name):
            raise ValueError("Only named tool selection requires a name")
        return self


class ThinkingConfig(Body):
    type: Literal["adaptive", "enabled", "disabled"]
    budget_tokens: int | None = Field(default=None, ge=1024, le=131072)
    display: Literal["summarized", "omitted"] | None = None

    @model_validator(mode="after")
    def check_budget(self):
        if (self.type == "enabled") != (self.budget_tokens is not None):
            raise ValueError("Only enabled thinking requires a budget")
        return self


class Format(Body):
    type: Literal["json_schema"]
    json_schema: dict = Field(alias="schema")


class OutputConfig(Body):
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    format: Format | None = None


class CountTokens(Body):
    model: Alias
    messages: list[Turn] = Field(min_length=1, max_length=128)
    system: str | list[TextBlock] | None = None
    tools: list[Tool] | None = Field(default=None, max_length=128)
    tool_choice: Choice | None = None
    thinking: ThinkingConfig | None = None
    output_config: OutputConfig | None = None
    metadata: dict | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def check_context(self):
        if not isinstance(self.messages[-1], User) or not any(
            isinstance(m, User) and m.prompt() for m in self.messages
        ):
            raise ValueError("Expected user text and a final user turn")
        if self.chars() > 128000:
            raise ValueError("Transcript too long")
        return self

    def query(self):
        # A turn containing only tool results resumes the last user task.
        prompts = [
            text for m in self.messages if isinstance(m, User) and (text := m.prompt())
        ]
        return Query(
            prompts[-1], prior_prompt=prompts[-2] if len(prompts) > 1 else None
        )

    def chars(self):
        size = (
            len(self.system)
            if isinstance(self.system, str)
            else sum(len(b.text) for b in self.system or [])
        )
        for turn in self.messages:
            size += (
                len(turn.content)
                if isinstance(turn.content, str)
                else sum(_chars(b) for b in turn.content)
            )
        return size

    def has_tools(self):
        return bool(self.tools) or any(
            isinstance(block, (ToolUse, ToolResult))
            for turn in self.messages
            if isinstance(turn.content, list)
            for block in turn.content
        )

    def structured(self):
        return bool(self.output_config and self.output_config.format)


class Messages(CountTokens):
    max_tokens: int = Field(gt=0, le=131072)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=1)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    stop_sequences: (
        list[Annotated[str, Field(min_length=1, max_length=4096)]] | None
    ) = Field(default=None, max_length=128)
