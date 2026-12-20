"""Defensive checks against synthetic malformed traffic, without network access."""

import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from autorouter.api import create_app

ROUTE = "/v1/route"
CHAT = "/v1/chat/completions"
AUTH = ("Authorization", "Bearer synthetic-test")
JSON = ("Content-Type", "application/json")
MARKER = "private-synthetic-marker"


@pytest.fixture
def client(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("UPSTREAM_", "ROUTER_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("ROUTER_API_KEYS", "first,synthetic-test")
    monkeypatch.setenv("ROUTER_MAX_INFLIGHT", "1")
    transport = httpx.MockTransport(lambda req: pytest.fail("Unexpected upstream call"))
    with TestClient(create_app(transport=transport)) as c:
        yield c


def assert_private(response, status):
    assert response.status_code == status
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert MARKER not in response.text


@pytest.mark.parametrize(
    "headers", [[], [AUTH, AUTH], [AUTH, ("Authorization", MARKER)]]
)
def test_authentication_precedes_body_validation(client, headers):
    response = client.post(ROUTE, headers=headers, content=MARKER)
    assert_private(response, 401)
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ([], 415),
        ([("Content-Type", "text/plain")], 415),
        ([JSON, JSON], 415),
        ([("Content-Type", "application/json, application/x+json")], 415),
        ([JSON, ("Transfer-Encoding", "gzip")], 400),
        ([JSON, ("Content-Encoding", "gzip")], 415),
        ([JSON, ("Content-Length", "0")], 400),
        ([JSON, ("Content-Length", "-1")], 400),
        ([JSON, ("Content-Length", "1"), ("Content-Length", "2")], 400),
        ([JSON, ("Content-Length", "1"), ("Transfer-Encoding", "chunked")], 400),
        ([JSON, ("Content-Length", "1048577")], 413),
    ],
)
def test_framing_and_encoding(client, headers, status):
    response = client.post(ROUTE, headers=[AUTH, *headers], content=MARKER)
    assert_private(response, status)


@pytest.mark.parametrize(
    "extra",
    [
        '"model":"auto","model":"auto"',
        r'"metadata":{"name":1,"\u006eame":2}',
        '"response_format":{"type":"json_object","type":"text"}',
        '"metadata":{"n":NaN}',
        '"metadata":{"n":1e999}',
        r'"metadata":{"name":"\ud800"}',
        r'"metadata":{"\udfff":1}',
        '"metadata":{"items":' + "[" * 65 + "1" + "]" * 65 + "}",
        '"metadata":{"items":[' + "0," * 16384 + "0]}",
    ],
)
def test_invalid_json_never_forwarded(client, extra, caplog):
    valid = json.dumps({"messages": [{"role": "user", "content": MARKER}]})
    bad = valid[:-1] + "," + extra + "}"
    response = client.post(CHAT, headers=[AUTH, JSON], content=bad)
    assert_private(response, 422)
    assert MARKER not in caplog.text
    assert MARKER not in client.get("/metrics", headers=[AUTH]).text


def test_chunked_size_and_recovery(client):
    response = client.post(
        ROUTE, headers=[AUTH, JSON], content=iter([b" " * (1 << 20), b"x"])
    )
    assert_private(response, 413)
    response = client.post(
        ROUTE,
        headers=[AUTH, ("Content-Type", "application/example+json; charset=UTF-8")],
        content=iter([b'{"prompt":"', "Pünktlich? 🌎".encode(), b'"}']),
    )
    assert_private(response, 200)


def test_invalid_utf8_and_recovery(client):
    response = client.post(ROUTE, headers=[AUTH, JSON], content=b'{"prompt":"\xff"}')
    assert_private(response, 422)
    assert_private(client.post(ROUTE, headers=[AUTH], json={"prompt": "Hi!"}), 200)


@pytest.mark.asyncio
async def test_slow_reader_overload_and_recovery(monkeypatch, client):
    import asyncio

    monkeypatch.setattr("autorouter.api._BODY_TIMEOUT", 0.1)
    reading = asyncio.Event()

    async def delayed():
        reading.set()
        await asyncio.sleep(10)
        yield b"{}"

    transport = httpx.ASGITransport(app=client.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver", headers=[AUTH, JSON]
    ) as c:
        task = asyncio.create_task(c.post(ROUTE, content=delayed()))
        await asyncio.wait_for(reading.wait(), timeout=1)
        busy = await c.get("/v1/models")
        assert_private(busy, 503)
        assert busy.headers["retry-after"] == "1"
        assert_private(await c.get("/healthz"), 200)
        assert_private(await task, 408)
        assert_private(await c.get("/v1/models"), 200)


def test_per_key_budget_and_recovery(monkeypatch):
    clock = [4.0]
    monkeypatch.setattr("autorouter.api.monotonic", lambda: clock[0])
    monkeypatch.setenv("ROUTER_API_KEYS", "first,second")
    monkeypatch.setenv("ROUTER_KEY_RPS", "2")
    monkeypatch.setenv("ROUTER_KEY_BURST", "1")
    with TestClient(create_app()) as c:
        first = {"Authorization": "Bearer first"}
        second = {"Authorization": "Bearer second"}
        assert c.get("/v1/models", headers=first).status_code == 200
        busy = c.post(ROUTE, headers=first, content=MARKER)
        assert_private(busy, 429)
        assert busy.headers["retry-after"] == "1"
        assert c.get("/v1/models", headers=second).status_code == 200
        assert c.get("/readyz").status_code == 200
        clock[0] += 0.5
        assert c.get("/v1/models", headers=first).status_code == 200


def test_output_limit_is_applied_before_inference(monkeypatch):
    monkeypatch.setenv("ROUTER_API_KEYS", "synthetic-test")
    monkeypatch.setenv("ROUTER_MAX_OUTPUT_TOKENS", "100")
    monkeypatch.setenv("UPSTREAM_BASE_URL", "http://127.0.0.1:8001/v1")
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        )

    with TestClient(create_app(transport=httpx.MockTransport(respond))) as c:
        payload = {"messages": [{"role": "user", "content": "Hello"}]}
        for field in ("max_tokens", "max_completion_tokens"):
            r = c.post(CHAT, headers=[AUTH], json={**payload, field: 101})
            assert_private(r, 422)
        assert calls == []
        assert c.post(CHAT, headers=[AUTH], json=payload).status_code == 200
        assert calls[0]["max_tokens"] == 100
        assert (
            c.post(
                CHAT, headers=[AUTH], json={**payload, "max_completion_tokens": 50}
            ).status_code
            == 200
        )
        assert calls[1]["max_completion_tokens"] == 50
        assert "max_tokens" not in calls[1]
