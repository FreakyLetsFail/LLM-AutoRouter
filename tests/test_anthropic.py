"""End-to-end ASGI requests against synthetic Messages providers only."""

import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from autorouter.api import create_app

PATH = "/v1/messages"
COUNT = PATH + "/count_tokens"
HEADERS = {"x-api-key": "router-test", "anthropic-version": "2023-06-01"}
BODY = {
    "model": "auto",
    "messages": [{"role": "user", "content": "2 + 2"}],
    "max_tokens": 32,
}
ANSWER = {
    "id": "msg_test",
    "type": "message",
    "model": "test-model",
    "role": "assistant",
    "content": [{"type": "text", "text": "Vier"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 8, "output_tokens": 2},
}
START = {
    "type": "message_start",
    "message": {
        **ANSWER,
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 8, "output_tokens": 0},
    },
}
EVENTS = [
    START,
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Grüße 🌍"},
    },
    {"type": "ping"},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 3},
    },
    {"type": "message_stop"},
]


@pytest.fixture(autouse=True)
def config(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("UPSTREAM_", "ANTHROPIC_", "ROUTER_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("ROUTER_CONFIG", "examples/routes.json")
    monkeypatch.setenv("ROUTER_API_KEYS", "router-test")
    monkeypatch.setenv("UPSTREAM_BASE_URL", "http://127.0.0.1:4000/v1/")
    monkeypatch.setenv("UPSTREAM_API_KEY", "proxy-test")


def client(handler):
    return TestClient(create_app(transport=httpx.MockTransport(handler)))


def test_litellm_stateless_tool_request(caplog):
    tool = {"name": "weather", "input_schema": {"type": "object", "properties": {}}}
    body = {
        **BODY,
        "system": "Answer in German",
        "tools": [tool],
        "metadata": {"user_id": "private-marker"},
    }

    def provider(req):
        assert str(req.url) == "http://127.0.0.1:4000/v1/messages"
        assert req.headers["x-api-key"] == "proxy-test"
        assert req.headers["anthropic-version"] == "2023-06-01"
        assert not {
            "authorization",
            "cookie",
            "x-forwarded-for",
            "anthropic-workspace-id",
        } & set(req.headers)
        assert json.loads(req.content) == {
            k: v for k, v in {**body, "model": "sonnet"}.items() if k != "metadata"
        }
        return httpx.Response(
            200, json=ANSWER, headers={"set-cookie": "private-marker"}
        )

    with client(provider) as c:
        r = c.post(
            PATH,
            headers={
                **HEADERS,
                "cookie": "private-marker",
                "anthropic-workspace-id": "private-marker",
            },
            json=body,
        )
        assert r.json() == ANSWER and r.headers["x-routed-tier"] == "sonnet"
        assert (
            r.headers["cache-control"] == "no-store" and "set-cookie" not in r.headers
        )
        m = c.get("/metrics", headers={"authorization": "Bearer router-test"})
        assert m.json()["upstream"]["sonnet"]["prompt_tokens"] == 8
        assert "private-marker" not in m.text + caplog.text


@pytest.mark.parametrize(
    "headers,status",
    [
        ({}, 401),
        ({**HEADERS, "x-api-key": "invalid"}, 401),
        ({**HEADERS, "authorization": "Bearer router-test"}, 401),
        ([*HEADERS.items(), ("x-api-key", "router-test")], 401),
        ({"x-api-key": "router-test"}, 400),
        ({**HEADERS, "anthropic-version": "future"}, 400),
        ([*HEADERS.items(), ("anthropic-version", "2023-06-01")], 400),
        ({**HEADERS, "anthropic-beta": "private-marker"}, 400),
    ],
)
def test_bad_auth_and_version(headers, status):
    with client(pytest.fail) as c:
        r = c.post(PATH, headers=headers, json=BODY)
        assert r.status_code == status and r.json()["type"] == "error"
        assert "private-marker" not in r.text and "router-test" not in r.text


@pytest.mark.parametrize(
    "extra,status",
    [
        ({"model": "opus"}, 404),
        ({"cache_control": {"type": "ephemeral"}}, 400),
        ({"max_tokens": 128}, 400),
        ({"api_base": "http://example.org"}, 400),
        ({"thread": {"type": "create"}}, 400),
        ({"temperature": 0.5}, 400),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "image", "source": {}}]}
                ]
            },
            400,
        ),
    ],
)
def test_policy_and_privacy(monkeypatch, extra, status):
    monkeypatch.setenv("ROUTER_MAX_OUTPUT_TOKENS", "64")
    with client(pytest.fail) as c:
        r = c.post(
            PATH,
            headers={**HEADERS, "anthropic-version": "2026-10-21"},
            json={**BODY, **extra},
        )
        assert r.status_code == status and r.json()["type"] == "error"
        assert c.get("/metrics", headers=HEADERS).status_code == 401


def test_count_uses_selected_model_and_does_not_generate(monkeypatch):
    monkeypatch.setenv("UPSTREAM_FALLBACK", "opus")
    seen = []

    def provider(req):
        seen.append(json.loads(req.content))
        assert (
            req.url.path == COUNT
            and req.headers["authorization"] == "Bearer proxy-test"
        )
        return httpx.Response(200, json={"input_tokens": 12, "private": "marker"})

    headers = {"authorization": "Bearer router-test", "anthropic-version": "2026-10-21"}
    with client(provider) as c:
        body = {"messages": BODY["messages"], "model": "auto"}
        r = c.post(COUNT, headers=headers, json=body)
        assert r.json() == {"input_tokens": 12}
        assert seen == [{**body, "model": "haiku"}]
        assert (
            c.get("/metrics", headers=headers).json()["upstream"]["haiku"]["attempts"]
            == 0
        )


@pytest.mark.parametrize(
    "direct,remote,key",
    [
        ("invalid", True, "synthetic"),
        ("haiku", False, "synthetic"),
        ("haiku", True, ""),
    ],
)
def test_direct_targets_fail_closed(monkeypatch, direct, remote, key):
    monkeypatch.setenv("UPSTREAM_ANTHROPIC_TARGETS", direct)
    monkeypatch.setenv("UPSTREAM_ALLOW_REMOTE", str(remote))
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    with pytest.raises(ValueError), client(pytest.fail):
        pass


def test_direct_and_fallback_credential_isolation(monkeypatch, tmp_path):
    policy = {
        "targets": {"haiku": "claude-a", "local": "small"},
        "defaults": dict.fromkeys(["simple", "standard", "complex"], "haiku"),
        "uncertain": "haiku",
        "expose": ["haiku"],
    }
    config = tmp_path / "routing.json"
    config.write_text(json.dumps(policy))
    monkeypatch.setenv("ROUTER_CONFIG", str(config))
    monkeypatch.setenv("UPSTREAM_ALLOW_REMOTE", "true")
    monkeypatch.setenv("UPSTREAM_ANTHROPIC_TARGETS", "haiku")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "provider-test")
    monkeypatch.setenv("UPSTREAM_FALLBACK", "local")
    calls = []

    def provider(req):
        calls.append(req.url.path)
        if req.url.host == "api.anthropic.com":
            assert json.loads(req.content)["model"] == "claude-a"
            if req.url.path == "/v1/chat/completions":
                assert req.headers["authorization"] == "Bearer provider-test"
                assert "x-api-key" not in req.headers
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": "ok"}}]}
                )
            assert req.headers["x-api-key"] == "provider-test"
            return httpx.Response(529, json={"error": "private-marker"})
        assert req.url.host == "127.0.0.1" and req.headers["x-api-key"] == "proxy-test"
        assert json.loads(req.content)["model"] == "small"
        return httpx.Response(200, json=ANSWER)

    with client(provider) as c:
        r = c.post(PATH, headers=HEADERS, json={**BODY, "model": "haiku"})
        assert r.json() == ANSWER and r.headers["x-routed-tier"] == "local"
        assert (
            c.post(
                "/v1/chat/completions",
                headers={"authorization": "Bearer router-test"},
                json=BODY,
            ).status_code
            == 200
        )
        r = c.post(
            COUNT, headers=HEADERS, json={"messages": BODY["messages"], "model": "auto"}
        )
        assert r.status_code == 529 and "private-marker" not in r.text
        assert calls == [PATH, PATH, "/v1/chat/completions", COUNT]


def sse(events):
    return "".join(
        f"event: {e['type']}\r\ndata: {json.dumps(e, ensure_ascii=False)}\r\n\r\n"
        for e in events
    ).encode()


class Split(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data
        self.closed = False

    async def __aiter__(self):
        for byte in self.data:
            yield bytes([byte])

    async def aclose(self):
        self.closed = True


def test_native_sse_fragmentation_and_metering():
    stream = Split(sse(EVENTS))

    def provider(req):
        assert req.headers["accept"] == "text/event-stream"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )

    with client(provider) as c:
        r = c.post(PATH, headers=HEADERS, json={**BODY, "stream": True})
        assert r.status_code == 200 and "Grüße 🌍" in r.text and "[DONE]" not in r.text
        assert [
            json.loads(line[6:])
            for line in r.text.splitlines()
            if line.startswith("data: ")
        ] == EVENTS
        stats = c.get(
            "/metrics", headers={"authorization": "Bearer router-test"}
        ).json()["upstream"]["haiku"]
        assert (
            stats["prompt_tokens"] == 8
            and stats["completion_tokens"] == 3
            and stream.closed
        )


@pytest.mark.parametrize(
    "suffix",
    [
        b"",
        sse([{"type": "error", "error": {"message": "private-marker"}}]),
        sse([EVENTS[-1]]),
        b"data: [DONE]\n\n",
        sse([EVENTS[2]]),
    ],
)
def test_interrupted_stream_no_replay(monkeypatch, suffix):
    monkeypatch.setenv("UPSTREAM_FALLBACK", "opus")
    calls = []

    def provider(req):
        calls.append(req.url.path)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse([START]) + suffix,
        )

    with client(provider) as c:
        r = c.post(PATH, headers=HEADERS, json={**BODY, "stream": True})
        assert r.status_code == 200 and "event: error" in r.text
        assert (
            calls == [PATH]
            and "private-marker" not in r.text
            and "message_stop" not in r.text
        )


def test_models_paginate_without_disclosing_hidden_aliases(monkeypatch, tmp_path):
    policy = {
        "targets": {"private": "claude-hidden", "visible": "model-2"},
        "defaults": dict.fromkeys(["simple", "standard", "complex"], "private"),
        "uncertain": "private",
        "expose": ["visible"],
    }
    file = tmp_path / "policy.json"
    file.write_text(json.dumps(policy))
    monkeypatch.setenv("ROUTER_CONFIG", str(file))
    with client(pytest.fail) as c:
        first = c.get("/v1/models?limit=1", headers=HEADERS).json()
        assert first["has_more"] and first["last_id"] == "auto"
        second = c.get("/v1/models?after_id=auto", headers=HEADERS).json()
        assert not second["has_more"] and second["first_id"] == "visible"
        assert c.get("/v1/models/visible", headers=HEADERS).json() == second["data"][0]
        assert c.get("/v1/models/private", headers=HEADERS).status_code == 404
        assert c.get("/v1/models?after_id=private", headers=HEADERS).status_code == 400
        assert c.get("/v1/models?limit=0", headers=HEADERS).status_code == 400


@pytest.mark.parametrize(
    "reply",
    [
        {"input_tokens": 0},
        {"input_tokens": False},
        {"input_tokens": -1},
        {"error": {"message": "private-marker"}},
    ],
)
def test_bad_count_is_never_passed_through(reply):
    with client(lambda req: httpx.Response(200, json=reply)) as c:
        r = c.post(
            COUNT, headers=HEADERS, json={"messages": BODY["messages"], "model": "auto"}
        )
        assert (
            r.status_code == 502
            and r.json()["type"] == "error"
            and "private-marker" not in r.text
        )
