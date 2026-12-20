"""Network-free gateway tests using the real HTTPX and ASGI response paths."""

import json
import os

import httpx
import pytest
from starlette.requests import ClientDisconnect

from autorouter.upstream import Gateway

CHAT = {"messages": [{"role": "user", "content": "Hallo"}], "model": "auto"}
REPLY = {
    "choices": [{"message": {"role": "assistant", "content": "Hallo!"}}],
    "usage": {"prompt_tokens": 2, "completion_tokens": 3},
}


@pytest.fixture(autouse=True)
def reset_config(monkeypatch):
    for name in os.environ:
        if name.startswith("UPSTREAM_"):
            monkeypatch.delenv(name)


@pytest.mark.parametrize(
    "base",
    [
        "https://openrouter.ai/api/v1",
        "http://169.254.169.254/",
        "http://10.0.0.1@example.org",
        "http://localhost.example.org/",
        "https://[::ffff:8.8.8.8]/",
        "http://127.0.0.1/v1?query=1",
        "file:///tmp/chat",
    ],
)
def test_local_only(monkeypatch, base):
    monkeypatch.setenv("UPSTREAM_MINI_BASE_URL", base)
    with pytest.raises(ValueError):
        Gateway.from_env()


@pytest.mark.asyncio
async def test_mapped_and_metered(monkeypatch):
    monkeypatch.setenv("UPSTREAM_BASE_URL", "https://openrouter.ai/api/v1/")
    monkeypatch.setenv("UPSTREAM_ALLOW_REMOTE", "true")
    monkeypatch.setenv("UPSTREAM_STANDARD_MODEL", "org/model")
    monkeypatch.setenv("UPSTREAM_API_KEY", "example")
    monkeypatch.setenv("UPSTREAM_STANDARD_INPUT_USD_PER_MILLION", "0.5")
    monkeypatch.setenv("UPSTREAM_STANDARD_OUTPUT_USD_PER_MILLION", "5")

    def provider(request):
        assert request.url == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer example"
        assert json.loads(request.content) == {**CHAT, "model": "org/model"}
        assert "cookie" not in request.headers
        return httpx.Response(200, json=REPLY, headers={"set-cookie": "sample=user"})

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    calls = []
    async with gateway.client:
        for _ in range(2):
            result = await gateway.chat(
                "chatgpt5.6", CHAT, on_complete=lambda *args: calls.append(args)
            )
            assert json.loads(result.body) == REPLY
            assert result.headers["X-Routed-Model"] == "org/model"
            assert "set-cookie" not in result.headers
        assert calls == [("chatgpt5.6", "Hallo!")] * 2
        assert gateway.stats()["chatgpt5.6"] == {
            "attempts": 2,
            "completed": 2,
            "failed": 0,
            "metered": 2,
            "prompt_tokens": 4,
            "completion_tokens": 6,
            "estimated_usd": 32e-6,
        }


@pytest.mark.asyncio
async def test_explicit_fallback_isolated_credentials(monkeypatch):
    monkeypatch.setenv("UPSTREAM_API_KEY", "private")
    monkeypatch.setenv("UPSTREAM_MINI_BASE_URL", "http://192.168.10.1:8000/v1")
    monkeypatch.setenv("UPSTREAM_FALLBACK", "mini")

    def provider(request):
        if request.url.host == "127.0.0.1":
            assert request.headers["authorization"] == "Bearer private"
            return httpx.Response(503)
        assert request.url.host == "192.168.10.1"
        assert "authorization" not in request.headers
        return httpx.Response(200, json=REPLY)

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    calls = []
    async with gateway.client:
        result = await gateway.chat(
            "opus", CHAT, on_complete=lambda *args: calls.append(args)
        )
        assert calls == [("mini", "Hallo!")]
        assert result.headers["X-Routed-Tier"] == "mini"
        assert gateway.stats()["opus"]["failed"] == 1
        assert gateway.stats()["mini"]["estimated_usd"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "status"),
    [(302, 502), (401, 502), (400, 400), (429, 429), (200, 502), (None, 504)],
)
async def test_sanitized_errors_no_retry(code, status):
    calls = []

    def provider(request):
        calls.append(request)
        if code is None:
            raise httpx.ReadTimeout("secret")
        return httpx.Response(
            code, content=b"secret", headers={"location": "https://example.org"}
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.client:
        result = await gateway.chat(
            "mini", CHAT, on_complete=lambda *args: pytest.fail()
        )
        assert result.status_code == status
        assert b"secret" not in result.body
        assert len(calls) == 1


class Chunks(httpx.AsyncByteStream):
    def __init__(self, end):
        self.end = end
        self.closed = False

    async def __aiter__(self):
        yield b": heartbeat\r\n\r\n"
        yield b'data: {"choices":[{"delta":{"content":"Gr\xc3'
        yield b'\xbc\xc3\x9fe"}}]}\r\n\r\n'
        yield b'data: {"choices":[{"delta":{"content":"!"}}]}\n\n'
        yield b'data: {"choices":[], "usage":{"prompt_tokens":4,"completion_tokens":7}}\n\n'
        yield self.end

    async def aclose(self):
        self.closed = True


async def consume(response, disconnect=False):
    chunks = []

    async def send(message):
        if disconnect:
            raise OSError()
        chunks.append(message.get("body", b""))

    await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
    return b"".join(chunks).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "end", [b"data: [DONE]\n\n", b"", b'data: {"error":"secret"}\n\n']
)
async def test_stream_and_failure_without_replay(monkeypatch, end):
    monkeypatch.setenv("UPSTREAM_FALLBACK", "mini")
    stream = Chunks(end)

    def provider(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            stream=stream,
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    calls = []
    async with gateway.client:
        result = await gateway.chat(
            "opus",
            {**CHAT, "stream": True},
            on_complete=lambda *args: calls.append(args),
        )
        assert not stream.closed
        output = await consume(result)
        assert stream.closed
        assert "Grüße" in output and "secret" not in output
        assert gateway.stats()["mini"]["attempts"] == 0
        if b"[DONE]" in end:
            assert output.endswith("data: [DONE]\n\n")
            assert calls == [("opus", "Grüße!")]
            assert gateway.stats()["opus"]["completion_tokens"] == 7
        else:
            assert "[DONE]" not in output and "upstream_error" in output
            assert not calls and gateway.stats()["opus"]["failed"] == 1


@pytest.mark.asyncio
async def test_stream_disconnect_before_first_send():
    stream = Chunks(b"data: [DONE]\n\n")

    def provider(request):
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=stream
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.client:
        result = await gateway.chat(
            "opus", {**CHAT, "stream": True}, on_complete=lambda *args: pytest.fail()
        )
        with pytest.raises(ClientDisconnect):
            await consume(result, disconnect=True)
        assert stream.closed


@pytest.mark.asyncio
async def test_long_completion_skips_capture():
    def provider(request):
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "x" * 128001}}]}
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.client:
        result = await gateway.chat(
            "mini", CHAT, on_complete=lambda *args: pytest.fail()
        )
        assert result.status_code == 200


@pytest.mark.asyncio
async def test_multiline_sse_preserves_unicode_separator():
    data = 'data: {"choices":\ndata: [{"delta":{"content":"A\u2028B"}}]}\n\ndata: [DONE]\n\n'

    def provider(request):
        return httpx.Response(
            200, text=data, headers={"content-type": "text/event-stream"}
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    calls = []
    async with gateway.client:
        result = await gateway.chat(
            "mini",
            {**CHAT, "stream": True},
            on_complete=lambda *args: calls.append(args),
        )
        assert await consume(result) == data
        assert calls == [("mini", "A\u2028B")]
