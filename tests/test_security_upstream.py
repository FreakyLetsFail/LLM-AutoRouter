"""Defensive egress checks. All upstream traffic goes to an in-process mock."""

import os

import anyio
import httpx
import pytest

from autorouter import upstream

CHAT = {"messages": [{"role": "user", "content": "synthetic"}]}
EVENT = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'


@pytest.fixture(autouse=True)
def reset_config(monkeypatch):
    for name in os.environ:
        if name.startswith("UPSTREAM_"):
            monkeypatch.delenv(name)


@pytest.mark.parametrize(
    "base",
    [
        "https://169.254.169.254/v1",
        "https://[fe80::1]/v1",
        "https://[fc00::1%25eth0]/v1",
        "https://[::ffff:127.0.0.1]/v1",
        "https://0.0.0.0/v1",
        "https://127.0.0.1:0",
        "https://localhost:65536/v1",
        "https://api.example.org/v1?",
        "https://api.example.org/v1#",
        "https://api.example.org/ v1",
        "https://api.example.org\\v1",
    ],
)
def test_remote_opt_in_still_validates_endpoint(monkeypatch, base):
    monkeypatch.setenv("UPSTREAM_ALLOW_REMOTE", "true")
    monkeypatch.setenv("UPSTREAM_BASE_URL", base)
    with pytest.raises(ValueError) as error:
        upstream.Gateway.from_env(transport=httpx.MockTransport(pytest.fail))
    assert base not in str(error.value)


@pytest.mark.parametrize("timeout", ["0", "nan", "-1", "inf"])
def test_total_timeout_must_be_finite_and_positive(monkeypatch, timeout):
    monkeypatch.setenv("UPSTREAM_TOTAL_TIMEOUT", timeout)
    with pytest.raises(ValueError):
        upstream.Gateway.from_env(transport=httpx.MockTransport(pytest.fail))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    "field",
    [
        '"error":"private-marker","error":null',
        '"usage":{"extra":1e9999}',
        '"usage":{"extra":NaN}',
    ],
)
async def test_invalid_json_never_relayed(streaming, field):
    key = "delta" if streaming else "message"
    body = f'{{"choices":[{{"{key}":{{"content":"private-marker"}}}}],{field}}}'
    if streaming:
        body = f"data: {body}\n\ndata: [DONE]\n\n"

    def provider(request):
        media_type = "text/event-stream" if streaming else "application/json"
        return httpx.Response(200, headers={"content-type": media_type}, text=body)

    gateway = upstream.Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        result = await gateway.chat("mini", {**CHAT, "stream": streaming})
        assert result.status_code == 502
        assert b"private-marker" not in result.body
        assert result.headers["cache-control"] == "no-store"


class Feed(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            if chunk is None:
                await anyio.sleep_forever()
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("constraint", ["deadline", "bytes"])
async def test_stream_budget_includes_heartbeats(monkeypatch, constraint, started):
    chunks = [EVENT] if started else []
    if constraint == "deadline":
        monkeypatch.setenv("UPSTREAM_TOTAL_TIMEOUT", "0.05")
        monkeypatch.setenv("UPSTREAM_FALLBACK", "opus")
        chunks.append(None)
    else:
        monkeypatch.setattr(upstream, "_MAX_STREAM_BYTES", len(EVENT) * 2)
        chunks.extend([b": private-marker\n\n"] * 10)
        chunks.extend([EVENT, b"data: [DONE]\n\n"])
    feed = Feed(chunks)

    def provider(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=feed
        )

    gateway = upstream.Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        with anyio.fail_after(2):
            result = await gateway.chat("mini", {**CHAT, "stream": True})
            if started:
                messages = []

                async def send(event):
                    messages.append(event.get("body", b""))

                await result(
                    {"type": "http", "asgi": {"spec_version": "2.4"}}, None, send
                )
                output = b"".join(messages)
                assert EVENT in output
                assert b"[DONE]" not in output
            else:
                assert result.status_code == (504 if constraint == "deadline" else 502)
                output = result.body
        assert feed.closed
        assert b"upstream_error" in output and b"private-marker" not in output
        assert gateway.stats()["mini"]["failed"] == 1
        assert gateway.stats()["opus"]["attempts"] == 0


@pytest.mark.asyncio
async def test_stalled_client_releases_pool_slot(monkeypatch):
    monkeypatch.setenv("UPSTREAM_TOTAL_TIMEOUT", "0.05")
    monkeypatch.setattr(upstream, "_STREAM_DRAIN_GRACE", 0.02)
    feed = Feed([EVENT, b"data: [DONE]\n\n"])

    def provider(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=feed
        )

    async def stalled_send(event):
        if event["type"] == "http.response.body":
            await anyio.sleep_forever()

    gateway = upstream.Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        response = await gateway.chat("mini", {**CHAT, "stream": True})
        with anyio.fail_after(2), pytest.raises(TimeoutError):
            await response(
                {"type": "http", "asgi": {"spec_version": "2.4"}}, None, stalled_send
            )
        assert feed.closed
        assert gateway.stats()["mini"]["completed"] == 0
