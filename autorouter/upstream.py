"""Stateless pooled transport for Chat Completions and Anthropic Messages."""

import ipaddress
import json
import math
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import anyio
import httpx
from starlette.responses import JSONResponse, Response, StreamingResponse

from . import anthropic

_PREFIX = {"mini": "MINI", "chatgpt5.6": "STANDARD", "opus": "OPUS"}
_LOCAL = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "::1/128",
        "fc00::/7",
    )
)
_MAX_EVENT_BYTES = 1 << 20
_MAX_RESPONSE_BYTES = 16 << 20
_MAX_STREAM_BYTES = 64 << 20
_STREAM_DRAIN_GRACE = 2
_DONE = "[DONE]"


def _endpoint(base: str, remote: bool) -> str:
    if any(c.isspace() or c in "?#\\" for c in base):
        raise ValueError("Invalid upstream URL")
    try:
        url = httpx.URL(base)
    except (httpx.InvalidURL, ValueError):
        raise ValueError("Invalid upstream URL") from None
    if (
        url.scheme not in ("http", "https")
        or not url.host
        or "%" in url.host
        or (url.port is not None and not 1 <= url.port <= 65535)
        or url.userinfo
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "Use an http(s) upstream URL without credentials, query or fragment"
        )
    if url.host == "localhost":
        url = url.copy_with(host="127.0.0.1")
    try:
        address = ipaddress.ip_address(url.host)
    except ValueError:
        local = False
    else:
        local = any(address in net for net in _LOCAL)
        # Remote opt-in permits public HTTPS, never link-local or other
        # special-use IP literals. DNS destinations still need egress policy.
        if not local and (
            not address.is_global
            or address.is_multicast
            or getattr(address, "ipv4_mapped", None) is not None
        ):
            raise ValueError("Invalid upstream address")
    if not local and not (remote and url.scheme == "https"):
        raise ValueError(
            "Use a private IP or enable UPSTREAM_ALLOW_REMOTE=true with HTTPS"
        )
    return str(url).rstrip("/")


def _number(key: str, default: str = "") -> float | None:
    raw = os.getenv(key, default)
    if not raw:
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite and nonnegative")
    return value


def _positive(key: str, default: str) -> float:
    value = _number(key, default)
    if not value:
        raise ValueError(f"{key} must be positive")
    return value


def _limits() -> httpx.Limits:
    connections = int(os.getenv("UPSTREAM_MAX_CONNECTIONS", "256"))
    keepalive = int(os.getenv("UPSTREAM_MAX_KEEPALIVE", "64"))
    if connections < 1 or keepalive < 0:
        raise ValueError("Invalid upstream connection pool size")
    return httpx.Limits(
        max_connections=connections,
        max_keepalive_connections=min(keepalive, connections),
        keepalive_expiry=_positive("UPSTREAM_KEEPALIVE_EXPIRY", "30"),
    )


def _safe_header(value: str) -> bool:
    return bool(
        isinstance(value, str)
        and value
        and value.isascii()
        and value.isprintable()
        and value == value.strip()
    )


@dataclass(frozen=True)
class _Target:
    base: str
    model: str
    key: str = field(repr=False)
    input_price: float | None = None
    output_price: float | None = None

    def __post_init__(self):
        if not _safe_header(self.model):
            raise ValueError("Invalid upstream model ID")
        if self.key and not _safe_header(self.key):
            raise ValueError("Invalid upstream API key")


def _targets(aliases: dict[str, str] | None) -> dict[str, _Target]:
    remote = os.getenv("UPSTREAM_ALLOW_REMOTE", "false").lower() in {"true", "1"}
    base = os.getenv("UPSTREAM_BASE_URL", "http://127.0.0.1:8001/v1")
    key = os.getenv("UPSTREAM_API_KEY", "")
    direct = {
        a.strip()
        for a in os.getenv("UPSTREAM_ANTHROPIC_TARGETS", "").split(",")
        if a.strip()
    }
    provider, provider_key = "", ""
    if direct:
        if aliases is None or not direct.issubset(aliases):
            raise ValueError(
                "UPSTREAM_ANTHROPIC_TARGETS must reference configured aliases"
            )
        provider = _endpoint("https://api.anthropic.com/v1", remote)
        provider_key = os.getenv("ANTHROPIC_API_KEY")
        if not provider_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required for direct Anthropic aliases"
            )
    if aliases is not None:
        if not aliases or not all(_safe_header(name) for name in aliases):
            raise ValueError("Invalid upstream aliases")
        # Only explicitly selected aliases use the direct Claude endpoint.
        url = _endpoint(base, remote)
        return {
            name: _Target(provider, model, provider_key)
            if name in direct
            else _Target(url, model, key)
            for name, model in aliases.items()
        }

    targets = {}
    for tier, name in _PREFIX.items():
        prefix = f"UPSTREAM_{name}_"
        override = os.getenv(prefix + "BASE_URL")
        targets[tier] = _Target(
            _endpoint(override or base, remote),
            os.getenv(prefix + "MODEL", tier),
            os.getenv(prefix + "API_KEY", "" if override else key),
            _number(prefix + "INPUT_USD_PER_MILLION"),
            _number(prefix + "OUTPUT_USD_PER_MILLION"),
        )
    return targets


class _Failure(Exception):
    def __init__(self, status: int = 502, retryable: bool = True):
        self.status = status
        self.retryable = retryable

    @property
    def body(self) -> dict:
        return {
            "error": {
                "message": "Upstream chat request failed",
                "type": "upstream_error",
                "code": self.status,
            }
        }


async def _close(response: httpx.Response) -> None:
    with anyio.move_on_after(2, shield=True):
        try:
            await response.aclose()
        except httpx.HTTPError:
            pass  # Do not expose transport details while tearing down a response.


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise _Failure()
    return obj


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise _Failure()
    return number


def _parse(data):
    # Reject ambiguous JSON before validating and relaying the original SSE.
    return json.loads(
        data,
        object_pairs_hook=_unique_fields,
        parse_constant=_finite,
        parse_float=_finite,
    )


def _validate(obj: object, *, streaming: bool) -> None:
    # Providers sometimes report failures inside an HTTP 200 response.
    if not isinstance(obj, dict) or obj.get("error") is not None:
        raise _Failure()
    choices = obj.get("choices")
    if not isinstance(choices, list) or not (
        choices or (streaming and obj.get("usage"))
    ):
        raise _Failure()
    for choice in choices:
        if (
            not isinstance(choice, dict)
            or choice.get("error") is not None
            or choice.get("finish_reason") == "error"
        ):
            raise _Failure()
        message = choice.get("delta" if streaming else "message")
        if not isinstance(message, dict) or message.get("error") is not None:
            raise _Failure()
        if not streaming and not (
            isinstance(message.get("content"), str)
            or (isinstance(message.get("tool_calls"), list) and message["tool_calls"])
            or isinstance(message.get("function_call"), dict)
            or isinstance(message.get("refusal"), str)
        ):
            raise _Failure()


class _Stream(StreamingResponse):
    """Also clean up when the connection dies before the first body iteration."""

    def __init__(
        self,
        response: httpx.Response,
        body: AsyncIterator[str],
        headers: dict,
        deadline: float,
    ):
        super().__init__(body, headers=headers, media_type="text/event-stream")
        self.upstream = response
        self.deadline = deadline

    async def __call__(self, scope, receive, send):
        try:
            # A stalled downstream ASGI send also holds a pool slot. Allow
            # time to flush the sanitized error after an upstream deadline.
            remaining = self.deadline + _STREAM_DRAIN_GRACE - anyio.current_time()
            with anyio.fail_after(max(0, remaining)):
                await super().__call__(scope, receive, send)
        finally:
            await _close(self.upstream)


async def _lines(response: httpx.Response) -> AsyncIterator[str]:
    # Only split on actual SSE delimiters. Python splitlines also splits on
    # characters like U+2028 that are legal inside JSON string values.
    pending = bytearray()
    remaining = _MAX_STREAM_BYTES
    async for chunk in response.aiter_bytes():
        # Include comments, unknown fields, delimiters and incomplete events.
        remaining -= len(chunk)
        if remaining < 0:
            raise _Failure()
        pieces = chunk.split(b"\n")
        for piece in pieces[:-1]:
            pending.extend(piece)
            if len(pending) > _MAX_EVENT_BYTES:
                raise _Failure()
            yield pending.rstrip(b"\r").decode("utf-8")
            pending.clear()
        pending.extend(pieces[-1])
        if len(pending) > _MAX_EVENT_BYTES:
            raise _Failure()


@dataclass(frozen=True)
class _Event:
    wire: str
    usage: dict | None = None
    done: bool = False


async def _events(response: httpx.Response, native: bool) -> AsyncIterator[_Event]:
    """Read complete SSE records, ignoring keepalives and handling split UTF-8."""
    lines = []
    size = 0
    state = anthropic.StreamState() if native else None
    event = ""
    source = _lines(response)
    async for line in source:
        if "\r" in line or (line.startswith("event:") and line[6:].strip() == "error"):
            raise _Failure()
        if native and line.startswith("event:"):
            if event:
                raise _Failure()
            event = line[6:].strip()
        if line.startswith("data:"):
            size += len(line.encode("utf-8"))
            if size > _MAX_EVENT_BYTES:
                raise _Failure()
            lines.append(line[5:].lstrip(" "))
        elif not line and lines:
            data = "\n".join(lines)
            lines.clear()
            size = 0
            if state is not None:
                obj = _parse(data)
                kind = state.accept(event, obj)
                event = ""
                if kind == "ping" and not state.started:
                    continue
                # Reconstruct event names from a fixed protocol vocabulary.
                wire = (
                    f"event: {kind}\ndata: "
                    + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                    + "\n\n"
                )
                wire.encode("utf-8")
                if kind != "message_stop":
                    yield _Event(wire)
                    continue
                yield _Event(
                    wire,
                    {
                        "prompt_tokens": state.input_tokens,
                        "completion_tokens": state.output_tokens,
                    },
                    done=True,
                )
            elif data == _DONE:
                yield _Event(f"data: {_DONE}\n\n", done=True)
            else:
                obj = _parse(data)
                _validate(obj, streaming=True)
                yield _Event(
                    "data: " + data.replace("\n", "\ndata: ") + "\n\n", obj.get("usage")
                )
                continue
            # Return healthy connections to the pool without waiting for a stalled peer.
            with anyio.move_on_after(0.05):
                await anext(source, None)
            return
        elif not line:
            event = ""
    raise _Failure()  # EOF without [DONE] is not success.


class Gateway:
    def __init__(
        self,
        transport: httpx.AsyncBaseTransport,
        timeout: httpx.Timeout,
        targets: dict[str, _Target],
        fallback: str | None,
    ):
        self.transport = transport
        self.timeout = timeout
        self.total_timeout = _positive("UPSTREAM_TOTAL_TIMEOUT", "600")
        self.targets = targets
        self.fallback = fallback
        self._stats = {
            tier: {
                "attempts": 0,
                "completed": 0,
                "failed": 0,
                "metered": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
            for tier in targets
        }

    @classmethod
    def from_env(
        cls,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        aliases: dict[str, str] | None = None,
    ) -> "Gateway":
        targets = _targets(aliases)
        fallback = os.getenv("UPSTREAM_FALLBACK") or None
        if fallback and fallback not in targets:
            raise ValueError("UPSTREAM_FALLBACK must be a configured alias")
        timeout = httpx.Timeout(
            _positive("UPSTREAM_TIMEOUT", "120"),
            connect=_positive("UPSTREAM_CONNECT_TIMEOUT", "5"),
            pool=_positive("UPSTREAM_POOL_TIMEOUT", "2"),
        )
        limits = _limits()
        if transport is None:
            # Use the pool directly, without a client cookie jar, request
            # logging, redirects, proxy environment variables or retries.
            transport = httpx.AsyncHTTPTransport(
                limits=limits, trust_env=False, retries=0
            )
        return cls(transport, timeout, targets, fallback)

    async def aclose(self) -> None:
        await self.transport.aclose()

    def stats(self) -> dict:
        report = {}
        for tier, values in self._stats.items():
            target = self.targets[tier]
            cost = None
            if target.input_price is not None and target.output_price is not None:
                cost = (
                    values["prompt_tokens"] * target.input_price
                    + values["completion_tokens"] * target.output_price
                ) / 1_000_000
            report[tier] = {**values, "estimated_usd": cost}
        return report

    def _record(self, tier: str, usage: object) -> None:
        counts = self._stats[tier]
        counts["completed"] += 1
        fields = ("prompt_tokens", "completion_tokens")
        if isinstance(usage, dict) and all(
            type(usage.get(k)) is int and 0 <= usage[k] < 2**63 for k in fields
        ):
            counts["metered"] += 1
            for key in fields:
                counts[key] += usage[key]

    async def chat(
        self,
        tier: str,
        payload: dict,
        *,
        version: str | None = None,
        count: bool = False,
    ) -> Response:
        if version is not None and version not in anthropic.VERSIONS:
            raise ValueError("Unsupported API version")
        if count and (version is None or payload.get("stream")):
            raise ValueError("Counting requires a non-streaming Messages request")
        candidates = [tier]
        if (
            not count
            and self.fallback
            and self.targets[tier] != self.targets[self.fallback]
        ):
            candidates.append(self.fallback)
        deadline = anyio.current_time() + self.total_timeout
        for actual in candidates:
            if not count:
                self._stats[actual]["attempts"] += 1
            try:
                # A peer can keep a per-read timeout alive with heartbeats.
                # Share one absolute deadline with failover and stream reads.
                with anyio.fail_after(deadline - anyio.current_time()):
                    return await self._attempt(
                        actual, payload, deadline, version, count
                    )
            except TimeoutError:
                failure = _Failure(504, retryable=False)
            except _Failure as exc:
                failure = exc
            if not count:
                self._stats[actual]["failed"] += 1
            if not failure.retryable or actual == candidates[-1]:
                return JSONResponse(
                    anthropic.error_body(failure.status) if version else failure.body,
                    status_code=failure.status,
                    headers={"Cache-Control": "no-store"},
                )
        raise AssertionError("unreachable")

    async def _attempt(
        self,
        tier: str,
        payload: dict,
        deadline: float,
        version: str | None,
        count: bool,
    ) -> Response:
        target = self.targets[tier]
        streaming = payload.get("stream", False)
        headers = {
            "Accept": "text/event-stream" if streaming else "application/json",
            "Accept-Encoding": "identity",
        }
        path = "/chat/completions"
        if version:
            headers["anthropic-version"] = version
            path = "/messages/count_tokens" if count else "/messages"
        if target.key:
            if version == "2023-06-01":
                headers["x-api-key"] = target.key
            else:
                headers["Authorization"] = f"Bearer {target.key}"
        body = {**payload, "model": target.model}
        for name in ("store", "metadata", "user", "session_id"):
            body.pop(name, None)
        try:
            request = httpx.Request(
                "POST",
                target.base + path,
                json=body,
                headers=headers,
                extensions={"timeout": self.timeout.as_dict()},
            )
        except (ValueError, TypeError, RecursionError):
            raise _Failure(400, retryable=False) from None
        routed = {
            "X-Routed-Tier": tier,
            "X-Routed-Model": target.model,
            "Cache-Control": "no-store",
        }
        response = None
        try:
            response = await self.transport.handle_async_request(request)
            code = response.status_code
            if not response.is_success:
                public_code = code if code in (400, 413, 422, 429, 503, 504) else 502
                if version and code == 529:
                    public_code = 529
                raise _Failure(public_code, code in (408, 429) or code >= 500)
            if (
                response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                raise _Failure()  # Avoid decompression before applying size limits.
            if streaming:
                if (
                    response.headers.get("content-type", "")
                    .split(";")[0]
                    .strip()
                    .lower()
                    != "text/event-stream"
                ):
                    raise _Failure()
                events = _events(response, bool(version))
                first = await anext(events)
                if first.done:
                    raise _Failure()
                body = self._relay(tier, events, first, deadline, bool(version))
                routed["X-Accel-Buffering"] = "no"
                stream = _Stream(response, body, routed, deadline)
                response = None  # Ownership transfers to the ASGI response.
                return stream

            raw = bytearray()
            async for chunk in response.aiter_bytes():
                if len(raw) + len(chunk) > _MAX_RESPONSE_BYTES:
                    raise _Failure()
                raw.extend(chunk)
            obj = _parse(raw)
            if version:
                obj = anthropic.validate_response(obj, count=count)
            else:
                _validate(obj, streaming=False)
            result = JSONResponse(obj, headers=routed)
        except httpx.PoolTimeout:
            raise _Failure(503, retryable=False) from None
        except httpx.TimeoutException:
            raise _Failure(504) from None
        except (httpx.HTTPError, ValueError, RecursionError):
            raise _Failure() from None
        finally:
            if response is not None:
                await _close(response)
        if not count:
            self._record(
                tier,
                anthropic.token_usage(obj["usage"]) if version else obj.get("usage"),
            )
        return result

    async def _relay(
        self,
        tier: str,
        events: AsyncIterator,
        item: _Event,
        deadline: float,
        native: bool,
    ) -> AsyncIterator[str]:
        usage = None
        try:
            while not item.done:
                usage = item.usage or usage
                yield item.wire
                remaining = deadline - anyio.current_time()
                if remaining <= 0:
                    raise _Failure(504)
                with anyio.fail_after(remaining):
                    item = await anext(events)
        except (TimeoutError, httpx.HTTPError, ValueError, RecursionError, _Failure):
            self._stats[tier]["failed"] += 1
            if native:
                yield (
                    "event: error\ndata: "
                    + json.dumps(anthropic.error_body(502))
                    + "\n\n"
                )
            else:
                yield f"data: {json.dumps(_Failure().body)}\n\n"
            return
        self._record(tier, item.usage or usage)
        yield item.wire
        try:
            await anext(events, None)
        except (httpx.HTTPError, ValueError, _Failure):
            pass  # Trailing transport errors after [DONE] have no semantic effect.
