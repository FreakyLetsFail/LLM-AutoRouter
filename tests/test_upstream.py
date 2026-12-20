"""Network-free gateway tests using the real HTTPX and ASGI response paths."""

import asyncio
import json
import logging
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
    async with gateway.transport:
        for _ in range(2):
            result = await gateway.chat("chatgpt5.6", CHAT)
            assert json.loads(result.body) == REPLY
            assert result.headers["X-Routed-Model"] == "org/model"
            assert "set-cookie" not in result.headers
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
    async with gateway.transport:
        result = await gateway.chat("opus", CHAT)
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
    async with gateway.transport:
        result = await gateway.chat("mini", CHAT)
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
    async with gateway.transport:
        result = await gateway.chat(
            "opus",
            {**CHAT, "stream": True},
        )
        assert not stream.closed
        output = await consume(result)
        assert stream.closed
        assert "Grüße" in output and "secret" not in output
        assert gateway.stats()["mini"]["attempts"] == 0
        if b"[DONE]" in end:
            assert output.endswith("data: [DONE]\n\n")
            assert gateway.stats()["opus"]["completion_tokens"] == 7
        else:
            assert "[DONE]" not in output and "upstream_error" in output
            assert gateway.stats()["opus"]["failed"] == 1


@pytest.mark.asyncio
async def test_stream_disconnect_before_first_send():
    stream = Chunks(b"data: [DONE]\n\n")

    def provider(request):
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=stream
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        result = await gateway.chat("opus", {**CHAT, "stream": True})
        with pytest.raises(ClientDisconnect):
            await consume(result, disconnect=True)
        assert stream.closed


@pytest.mark.asyncio
async def test_long_completion():
    def provider(request):
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "x" * 128001}}]}
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        result = await gateway.chat("mini", CHAT)
        assert result.status_code == 200


@pytest.mark.asyncio
async def test_multiline_sse_preserves_unicode_separator():
    data = 'data: {"choices":\ndata: [{"delta":{"content":"A\u2028B"}}]}\n\ndata: [DONE]\n\n'

    def provider(request):
        return httpx.Response(
            200, text=data, headers={"content-type": "text/event-stream"}
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        result = await gateway.chat(
            "mini",
            {**CHAT, "stream": True},
        )
        assert await consume(result) == data


@pytest.mark.asyncio
async def test_aliases_exclusive_stateless_litellm(monkeypatch, caplog):
    monkeypatch.setenv("UPSTREAM_BASE_URL", "http://localhost:4000/v1")
    monkeypatch.setenv("UPSTREAM_API_KEY", "shared-key")
    monkeypatch.setenv("UPSTREAM_MINI_API_KEY", "ignored")
    monkeypatch.setenv("UPSTREAM_MINI_MODEL", "ignored")
    monkeypatch.setenv("UPSTREAM_MINI_BASE_URL", "http://127.0.0.1:8001/v1")
    aliases = {"mini": "a", "code-pro": "my-org/code-instruct"}
    args = {"tools": [{"type": "function", "function": {"name": "weather"}}]}

    async def provider(request):
        assert request.url == "http://127.0.0.1:4000/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer shared-key"
        assert request.headers["accept-encoding"] == "identity"
        assert "cookie" not in request.headers
        body = json.loads(request.content)
        assert body == {**CHAT, **args, "model": body["model"]}
        assert body["model"] in aliases.values()
        await asyncio.sleep(0)
        return httpx.Response(200, json=REPLY, headers={"set-cookie": "sample=user"})

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider), aliases=aliases)
    payload = {
        **CHAT,
        **args,
        "store": True,
        "metadata": {"a": "b"},
        "user": "private",
        "session_id": "private",
    }
    with caplog.at_level(logging.INFO):
        async with gateway.transport:
            replies = await asyncio.gather(
                *(gateway.chat(alias, payload) for alias in list(aliases) * 30)
            )
    assert not caplog.records
    assert payload["model"] == "auto" and payload["store"]
    assert not hasattr(gateway.transport, "cookies")
    for result, alias in zip(replies, list(aliases) * 30, strict=True):
        assert result.headers["X-Routed-Tier"] == alias
        assert result.headers["X-Routed-Model"] == aliases[alias]
        assert result.headers["Cache-Control"] == "no-store"
        assert "set-cookie" not in result.headers
    assert set(gateway.stats()) == set(aliases)
    assert gateway.stats()["code-pro"]["completed"] == 30
    assert "private" not in repr(vars(gateway)) and "Hallo" not in repr(vars(gateway))


@pytest.mark.parametrize(
    "aliases", [{}, {"a": "bad\r\nheader"}, {"a\nx": "b"}, {"x": ""}, {"a": None}]
)
def test_bad_aliases(aliases):
    with pytest.raises(ValueError):
        Gateway.from_env(aliases=aliases)


@pytest.mark.parametrize(
    "key,value",
    [
        ("MAX_CONNECTIONS", "0"),
        ("MAX_KEEPALIVE", "-1"),
        ("KEEPALIVE_EXPIRY", "nan"),
        ("TIMEOUT", "-1"),
        ("POOL_TIMEOUT", "0"),
        ("CONNECT_TIMEOUT", "inf"),
        ("FALLBACK", "mini"),
        ("BASE_URL", "http://public.example/v1"),
    ],
)
def test_bad_alias_configuration(monkeypatch, key, value):
    monkeypatch.setenv(f"UPSTREAM_{key}", value)
    with pytest.raises(ValueError):
        Gateway.from_env(aliases={"a": "x"})


@pytest.mark.asyncio
async def test_pool_saturation_no_retry(monkeypatch):
    monkeypatch.setenv("UPSTREAM_POOL_TIMEOUT", "0.5")
    monkeypatch.setenv("UPSTREAM_TIMEOUT", "15")
    monkeypatch.setenv("UPSTREAM_CONNECT_TIMEOUT", "3")
    monkeypatch.setenv("UPSTREAM_FALLBACK", "b")

    def provider(request):
        assert request.extensions["timeout"] == {
            "connect": 3,
            "read": 15,
            "write": 15,
            "pool": 0.5,
        }
        raise httpx.PoolTimeout("secret")

    gateway = Gateway.from_env(
        transport=httpx.MockTransport(provider), aliases={"a": "m", "b": "n"}
    )
    async with gateway.transport:
        response = await gateway.chat("a", CHAT)
        assert response.status_code == 503
        assert gateway.stats()["b"]["attempts"] == 0
        assert b"secret" not in response.body


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_tool_call_response(streaming):
    tool = {
        "id": "call-001",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"Bonn"}'},
    }
    item = {"role": "assistant", "content": None, "tool_calls": [tool]}
    key = "delta" if streaming else "message"
    reply = {"choices": [{key: item, "finish_reason": "tool_calls"}]}

    def provider(request):
        if streaming:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(reply)}\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(200, json=reply)

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        response = await gateway.chat("opus", {**CHAT, "stream": streaming})
        if streaming:
            data = await consume(response)
            assert json.loads(data.split("\n")[0][6:]) == reply
        else:
            assert json.loads(response.body) == reply
        assert gateway.stats()["opus"]["completed"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"error": "secret", "choices": REPLY["choices"]},
        {"choices": [*REPLY["choices"], {"error": "secret"}]},
        {"choices": [{"message": {"content": "secret", "error": "oops"}}]},
        {"choices": [{"message": {"content": "secret"}, "finish_reason": "error"}]},
        {
            "choices": [{"message": {"content": None, "tool_calls": []}}],
            "unexpected": "secret",
        },
    ],
)
async def test_embedded_http_ok_errors(body):
    gateway = Gateway.from_env(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body))
    )
    async with gateway.transport:
        result = await gateway.chat("mini", CHAT)
        assert result.status_code == 502 and b"secret" not in result.body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        'event: error\ndata: {"choices":[{"delta":{"content":"secret"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"secret","error":"oops"}}]}\n\n',
        'data: {"error":"secret"}\n\n',
        "data: [DONE]\n\n",
    ],
)
async def test_early_sse_errors_are_sanitized(data):
    def provider(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=data
        )

    gateway = Gateway.from_env(transport=httpx.MockTransport(provider))
    async with gateway.transport:
        result = await gateway.chat("mini", {**CHAT, "stream": True})
        assert result.status_code == 502 and b"secret" not in result.body


@pytest.mark.asyncio
async def test_bounded_response(monkeypatch):
    monkeypatch.setattr("autorouter.upstream._MAX_RESPONSE_BYTES", 50)
    gateway = Gateway.from_env(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=REPLY))
    )
    async with gateway.transport:
        response = await gateway.chat("mini", CHAT)
        assert response.status_code == 502
        assert b"Hallo" not in response.body


@pytest.mark.asyncio
async def test_non_json_tool_arguments_never_sent(monkeypatch):
    monkeypatch.setenv("UPSTREAM_FALLBACK", "mini")
    gateway = Gateway.from_env(transport=httpx.MockTransport(lambda req: pytest.fail()))
    async with gateway.transport:
        response = await gateway.chat(
            "opus", {**CHAT, "tools": [{"secret": float("nan")}]}
        )
        assert response.status_code == 400
        assert b"secret" not in response.body
        assert gateway.stats()["mini"]["attempts"] == 0


@pytest.mark.asyncio
async def test_alias_fallback_same_destination_never_replayed(monkeypatch):
    monkeypatch.setenv("UPSTREAM_FALLBACK", "other")
    gateway = Gateway.from_env(
        transport=httpx.MockTransport(lambda req: httpx.Response(503)),
        aliases={"a": "shared", "other": "shared"},
    )
    async with gateway.transport:
        response = await gateway.chat("a", CHAT)
        assert response.status_code == 503
        assert gateway.stats()["other"]["attempts"] == 0
