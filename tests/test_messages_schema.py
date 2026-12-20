"""Anthropic request validation and routing semantics, with no external calls."""

import pytest
from pydantic import ValidationError

from autorouter.messages import CountTokens, Messages
from autorouter.routing import Query

USER = {"role": "user", "content": "Erkläre die Gezeiten."}
BODY = {"model": "auto", "messages": [USER]}
TOOL = {"name": "tide", "input_schema": {"type": "object", "properties": {}}}
USE = {"type": "tool_use", "id": "toolu_1", "name": "tide", "input": {"day": None}}
RESULT = {
    "type": "tool_result",
    "tool_use_id": "toolu_1",
    "content": [{"type": "text", "text": "07:00"}],
}


def test_stateless_followup_and_output_options():
    turns = [
        USER,
        {"role": "assistant", "content": "Der Mond spielt eine Rolle."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Warum?"},
                {"type": "text", "text": "🌊"},
            ],
        },
    ]
    data = {
        "model": "auto",
        "messages": turns,
        "max_tokens": 256,
        "stream": True,
        "system": [{"type": "text", "text": "Be brief"}],
        "temperature": 0,
        "top_p": 0.1,
        "top_k": 10,
        "stop_sequences": ["\n\n"],
        "output_config": {
            "format": {"type": "json_schema", "schema": {"type": "object"}}
        },
    }
    request = Messages.model_validate({**data, "metadata": {"user_id": "fictional"}})
    assert request.model_dump(exclude_none=True) == data
    assert request.query() == Query("Warum?\n🌊", prior_prompt=USER["content"])
    assert request.structured() and not request.has_tools()
    assert request.chars() == len(
        "Be brief" + USER["content"] + turns[1]["content"] + "Warum?🌊"
    )


def test_tool_turn_is_forwarded_without_classifying_its_contents():
    data = {
        "model": "sonnet",
        "messages": [
            USER,
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "signature"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    USE,
                ],
            },
            {"role": "user", "content": [RESULT]},
        ],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "tools": [TOOL],
        "tool_choice": {
            "type": "tool",
            "name": "tide",
            "disable_parallel_tool_use": True,
        },
    }
    request = CountTokens.model_validate(data)
    assert request.model_dump(exclude_none=True) == data
    assert request.query() == Query(USER["content"])
    assert request.has_tools() and not request.structured()
    assert request.chars() > len(USER["content"])
    assert CountTokens.model_validate({**data, "tools": []}).has_tools()


@pytest.mark.parametrize(
    "extra",
    [
        {"thread": {"type": "create"}},
        {"metadata": "invalid"},
        {"store": True},
        {"cache_control": {"type": "ephemeral"}},
        {
            "system": [
                {
                    "type": "text",
                    "text": "secret",
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        },
        {"tools": [{**TOOL, "type": "web_search_20250305"}]},
        {"tools": [{**TOOL, "api_key": "invalid"}]},
        {"tool_choice": {"type": "tool"}},
        {"thinking": {"type": "enabled", "budget_tokens": 100}},
        {"thinking": {"type": "adaptive", "budget_tokens": 1024}},
        {"messages": [{"role": "user", "content": [USE]}]},
        {"messages": [{"role": "user", "content": [RESULT]}]},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.org"},
                        }
                    ],
                }
            ]
        },
        {"messages": [{"role": "assistant", "content": [RESULT]}, USER]},
        {"messages": [USER, {"role": "assistant", "content": "prefill"}]},
        {"messages": [USER] * 129},
        {"system": "a" * 128000},
        {
            "messages": [
                USER,
                {"role": "user", "content": [{**RESULT, "content": "b" * 128000}]},
            ]
        },
        {"model": "https://example.org"},
        {"stream": "false"},
        {"temperature": 1.1},
        {"max_tokens": True},
        {"max_tokens": 0},
    ],
)
def test_forbid_unsupported_or_unbounded_inputs(extra):
    with pytest.raises(ValidationError):
        Messages.model_validate({**BODY, "max_tokens": 5, **extra})


def test_count_input_has_no_generation_controls():
    assert CountTokens.model_validate(BODY).model_dump(exclude_none=True) == BODY
    with pytest.raises(ValidationError):
        Messages.model_validate(BODY)
    with pytest.raises(ValidationError):
        CountTokens.model_validate({**BODY, "max_tokens": 5})
    with pytest.raises(ValidationError):
        CountTokens.model_validate({**BODY, "stream": True})
