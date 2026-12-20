"""One pooled, asynchronous text-completions gateway per server process."""

import ipaddress
import json
import math
import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import anyio
import httpx
from starlette.responses import JSONResponse, Response, StreamingResponse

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
_MAX_CAPTURE = 128_000
_MAX_EVENT_BYTES = 1 << 20
_MAX_RESPONSE_BYTES = 16 << 20
_DONE = "[DONE]"
OnComplete = Callable[[str, str], None]


def _endpoint(base: str, remote: bool) -> str:
    try:
        url = httpx.URL(base)
    except httpx.InvalidURL:
        raise ValueError("Invalid upstream URL") from None
    if (
        url.scheme not in ("http", "https")
        or not url.host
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
    if not local and not (remote and url.scheme == "https"):
        raise ValueError(
            "Use a private IP or enable UPSTREAM_ALLOW_REMOTE=true with HTTPS"
        )
    return str(url).rstrip("/") + "/chat/completions"


def _number(key: str, default: str = "") -> float | None:
    raw = os.getenv(key, default)
    if not raw:
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite and nonnegative")
    return value


@dataclass(frozen=True)
class _Target:
    url: str
    model: str
    key: str = field(repr=False)
    input_price: float | None
    output_price: float | None

    @classmethod
    def load(cls, tier: str, remote: bool) -> "_Target":
        prefix = f"UPSTREAM_{_PREFIX[tier]}_"
        base = os.getenv("UPSTREAM_BASE_URL", "http://127.0.0.1:8001/v1")
        override = os.getenv(prefix + "BASE_URL")
        # Never pass the shared credential to an independently configured endpoint.
        key = os.getenv(
            prefix + "API_KEY", "" if override else os.getenv("UPSTREAM_API_KEY", "")
        )
        model = os.getenv(prefix + "MODEL", tier)
        if (
            not model
            or not model.isascii()
            or not model.isprintable()
            or model != model.strip()
        ):
            raise ValueError(f"Invalid {prefix}MODEL")
        if key and (not key.isascii() or not key.isprintable() or key != key.strip()):
            raise ValueError(f"Invalid {prefix}API_KEY")
        return cls(
            _endpoint(override or base, remote),
            model,
            key,
            _number(prefix + "INPUT_USD_PER_MILLION"),
            _number(prefix + "OUTPUT_USD_PER_MILLION"),
        )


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
    with anyio.CancelScope(shield=True):
        await response.aclose()


class _Stream(StreamingResponse):
    """Also clean up when the connection dies before the first body iteration."""

    def __init__(
        self, response: httpx.Response, body: AsyncIterator[str], headers: dict
    ):
        super().__init__(body, headers=headers, media_type="text/event-stream")
        self.upstream = response

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _close(self.upstream)


async def _lines(response: httpx.Response) -> AsyncIterator[str]:
    # Only split on actual SSE delimiters. Python splitlines also splits on
    # characters like U+2028 that are legal inside JSON string values.
    pending = bytearray()
    async for chunk in response.aiter_bytes():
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


async def _events(response: httpx.Response) -> AsyncIterator[tuple[str, dict]]:
    """Read complete SSE records, ignoring keepalives and handling split UTF-8."""
    lines = []
    size = 0
    async for line in _lines(response):
        if line.startswith("data:"):
            size += len(line.encode("utf-8"))
            if size > _MAX_EVENT_BYTES:
                raise _Failure()
            lines.append(line[5:].lstrip(" "))
        elif not line and lines:
            data = "\n".join(lines)
            lines.clear()
            size = 0
            if data == _DONE:
                yield data, {}
                return
            obj = json.loads(data)
            if (
                not isinstance(obj, dict)
                or obj.get("error")
                or not isinstance(obj.get("choices"), list)
            ):
                raise _Failure()
            for item in obj["choices"]:
                if (
                    not isinstance(item, dict)
                    or item.get("error")
                    or item.get("finish_reason") == "error"
                ):
                    raise _Failure()
                if not isinstance(item.get("delta", {}), dict):
                    raise _Failure()
            yield data.replace("\n", "\ndata: "), obj
    raise _Failure()  # EOF without [DONE] is not success.


class Gateway:
    def __init__(
        self,
        client: httpx.AsyncClient,
        targets: dict[str, _Target],
        fallback: str | None,
    ):
        self.client = client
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
        cls, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> "Gateway":
        remote = os.getenv("UPSTREAM_ALLOW_REMOTE", "false").lower() in {"true", "1"}
        fallback = os.getenv("UPSTREAM_FALLBACK") or None
        if fallback and fallback not in _PREFIX:
            raise ValueError("UPSTREAM_FALLBACK must be a tier")
        timeout = _number("UPSTREAM_TIMEOUT", "120")
        if not timeout:
            raise ValueError("UPSTREAM_TIMEOUT must be positive")
        targets = {tier: _Target.load(tier, remote) for tier in _PREFIX}
        client = httpx.AsyncClient(
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )
        return cls(client, targets, fallback)

    async def aclose(self) -> None:
        await self.client.aclose()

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
        self, tier: str, payload: dict, *, on_complete: OnComplete | None = None
    ) -> Response:
        candidates = [tier]
        if self.fallback and tier != self.fallback:
            candidates.append(self.fallback)
        for actual in candidates:
            self._stats[actual]["attempts"] += 1
            try:
                return await self._attempt(actual, payload, on_complete)
            except _Failure as exc:
                self._stats[actual]["failed"] += 1
                if not exc.retryable or actual == candidates[-1]:
                    return JSONResponse(exc.body, status_code=exc.status)
        raise AssertionError("unreachable")

    async def _attempt(
        self, tier: str, payload: dict, on_complete: OnComplete | None
    ) -> Response:
        target = self.targets[tier]
        streaming = payload.get("stream", False)
        headers = {"Accept": "text/event-stream" if streaming else "application/json"}
        if target.key:
            headers["Authorization"] = f"Bearer {target.key}"
        request = self.client.build_request(
            "POST", target.url, json={**payload, "model": target.model}, headers=headers
        )
        # No provider cookies shared between callers.
        request.headers.pop("cookie", None)
        routed = {"X-Routed-Tier": tier, "X-Routed-Model": target.model}
        response = None
        try:
            response = await self.client.send(request, stream=True)
            code = response.status_code
            if not response.is_success:
                public_code = code if code in (400, 413, 422, 429, 503, 504) else 502
                raise _Failure(public_code, code in (408, 429) or code >= 500)
            if streaming:
                if (
                    response.headers.get("content-type", "")
                    .split(";")[0]
                    .strip()
                    .lower()
                    != "text/event-stream"
                ):
                    raise _Failure()
                events = _events(response)
                first = await anext(events)
                if first[0] == _DONE:
                    raise _Failure()
                body = self._relay(tier, events, first, on_complete)
                routed.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
                stream = _Stream(response, body, routed)
                response = None  # Ownership transfers to the ASGI response.
                return stream

            raw = bytearray()
            async for chunk in response.aiter_bytes():
                if len(raw) + len(chunk) > _MAX_RESPONSE_BYTES:
                    raise _Failure()
                raw.extend(chunk)
            obj = json.loads(raw)
            if not isinstance(obj, dict) or obj.get("error"):
                raise _Failure()
            choices = obj.get("choices")
            if (
                not isinstance(choices, list)
                or not choices
                or not isinstance(choices[0], dict)
            ):
                raise _Failure()
            if choices[0].get("error") or choices[0].get("finish_reason") == "error":
                raise _Failure()
            message = choices[0].get("message")
            if not isinstance(message, dict) or not isinstance(
                message.get("content"), str
            ):
                raise _Failure()
            result = JSONResponse(obj, headers=routed)
        except httpx.TimeoutException:
            raise _Failure(504) from None
        except (httpx.HTTPError, ValueError, RecursionError):
            raise _Failure() from None
        finally:
            if response is not None:
                await _close(response)
        self._record(tier, obj.get("usage"))
        if on_complete and len(message["content"]) <= _MAX_CAPTURE:
            on_complete(tier, message["content"])
        return result

    async def _relay(
        self,
        tier: str,
        events: AsyncIterator,
        first: tuple[str, dict],
        on_complete: OnComplete | None,
    ) -> AsyncIterator[str]:
        data, obj = first
        chunks = []
        size = 0
        usage = None
        try:
            while data != _DONE:
                if obj.get("usage"):
                    usage = obj["usage"]
                if on_complete:
                    for choice in obj["choices"]:
                        content = choice.get("delta", {}).get("content")
                        if choice.get("index", 0) == 0 and isinstance(content, str):
                            size += len(content)
                            if content and size <= _MAX_CAPTURE:
                                chunks.append(content)
                yield f"data: {data}\n\n"
                data, obj = await anext(events)
        except (httpx.HTTPError, ValueError, RecursionError, _Failure):
            # Never restart generation after streaming has begun.
            self._stats[tier]["failed"] += 1
            yield f"data: {json.dumps(_Failure().body)}\n\n"
            return
        self._record(tier, usage)
        if on_complete and chunks and size <= _MAX_CAPTURE:
            on_complete(tier, "".join(chunks))
        yield f"data: {_DONE}\n\n"
