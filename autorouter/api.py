"""Stateless OpenAI and Anthropic text and tool gateway."""

import asyncio
import hmac
import json
import logging
import math
import os
import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from time import monotonic
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from . import anthropic
from .batching import Batcher
from .messages import CountTokens, Messages
from .policy import LEVELS, Alias, Policy
from .routing import Query, Router, setting
from .upstream import Gateway

Text = Annotated[str, Field(min_length=1, max_length=128000, pattern=r"\S")]
Name = Annotated[str, Field(min_length=1, max_length=128)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, cache_strings=False)


class Part(Body):
    type: Literal["text"]
    text: Text


class Function(Body):
    name: Name
    description: str | None = None
    parameters: dict | None = None
    strict: bool | None = None


class Tool(Body):
    type: Literal["function"]
    function: Function


class Arguments(Body):
    name: Name
    arguments: str


class Call(Body):
    id: Name
    type: Literal["function"]
    function: Arguments


class Message(Body):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Text | list[Part] | None = None
    name: Name | None = None
    tool_call_id: Name | None = None
    tool_calls: list[Call] | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def check_message(self):
        if not self.content and not self.tool_calls:
            raise ValueError("Missing content")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("Invalid tool calls")
        if (self.role == "tool") != bool(self.tool_call_id):
            raise ValueError("Invalid tool result")
        return self

    def text(self):
        if isinstance(self.content, list):
            return "\n".join(part.text for part in self.content)
        return self.content or ""


class StreamOptions(Body):
    include_usage: bool


class Options(Body):
    tools: list[Tool] | None = Field(default=None, max_length=128)
    response_format: dict | None = None


class Transcript(Options):
    messages: list[Message] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def check_turn(self):
        if self.messages[-1].role not in ("user", "tool") or not any(
            m.role == "user" for m in self.messages
        ):
            raise ValueError("End with a user message or tool result")
        if self.chars() > 128000:
            raise ValueError("Transcript too long")
        return self

    def chars(self):
        return sum(
            len(m.text()) + sum(len(c.function.arguments) for c in m.tool_calls or [])
            for m in self.messages
        )

    def query(self):
        users = [m.text() for m in self.messages if m.role == "user"]
        return Query(users[-1], prior_prompt=users[-2] if len(users) > 1 else None)

    def structured(self):
        return bool(self.response_format and self.response_format.get("type") != "text")

    def has_tools(self):
        return bool(self.tools) or any(
            m.role == "tool" or m.tool_calls for m in self.messages
        )


class Prompt(Options):
    prompt: Text


class Chat(Transcript):
    model: Alias = "auto"
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0, le=131072)
    max_completion_tokens: int | None = Field(default=None, gt=0, le=131072)
    stop: str | list[str] | None = None
    seed: int | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    n: Literal[1] = 1
    tool_choice: Literal["auto", "none", "required"] | dict | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None
    ) = None
    store: Literal[False] | None = Field(default=None, exclude=True)
    metadata: dict | None = Field(default=None, exclude=True)
    user: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def validate_options(self):
        if self.stream_options and not self.stream:
            raise ValueError("stream_options requires stream=true")
        if self.max_tokens and self.max_completion_tokens:
            raise ValueError("Specify only one token limit")
        return self


_MAX_BODY_BYTES = 1 << 20
_BODY_TIMEOUT = 15
_JSON_TYPE = re.compile(r"application/(?:[a-z0-9!#$&^_.+-]+\+)?json")
_MAX_JSON_DEPTH = 64
_MAX_JSON_VALUES = 16384
_ROUTE_BODY = TypeAdapter(Prompt | Transcript)
_CHAT_BODY = TypeAdapter(Chat)
_MESSAGES_BODY = TypeAdapter(Messages)
_COUNT_BODY = TypeAdapter(CountTokens)


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated JSON key")
    for key in obj:
        if not key.isascii():
            key.encode("utf-8")
    return obj


def _check_json(value, depth=0, remaining=_MAX_JSON_VALUES):
    # Bound work before model validation, including arbitrary tool/response schemas.
    if depth > _MAX_JSON_DEPTH or remaining < 1:
        raise ValueError("JSON too complex")
    remaining -= 1
    if isinstance(value, (list, dict)):
        if len(value) > remaining:
            raise ValueError("JSON too complex")
        for item in value.values() if isinstance(value, dict) else value:
            remaining = _check_json(item, depth + 1, remaining)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Invalid JSON number")
    elif isinstance(value, str) and not value.isascii():
        value.encode("utf-8")  # Reject unpaired surrogates in escaped strings.
    return remaining


async def _read_json(request: Request, adapter: TypeAdapter):
    """Read and decode exactly once, only after authentication and admission."""
    headers = request.headers
    transfers = headers.getlist("transfer-encoding")
    if transfers and [v.lower() for v in transfers] != ["chunked"]:
        raise HTTPException(400, "Invalid request framing")
    lengths = headers.getlist("content-length")
    expected = None
    if lengths:
        if (
            len(lengths) != 1
            or transfers
            or len(lengths[0]) > 20
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
        ):
            raise HTTPException(400, "Invalid request framing")
        expected = int(lengths[0])
        if expected > _MAX_BODY_BYTES:
            raise HTTPException(413, "Request too large")
    types = headers.getlist("content-type")
    media = types[0].partition(";")[0].strip().lower() if len(types) == 1 else ""
    encodings = headers.getlist("content-encoding")
    if not _JSON_TYPE.fullmatch(media) or (
        encodings and [v.lower() for v in encodings] != ["identity"]
    ):
        raise HTTPException(415, "Expected uncompressed JSON")

    body = bytearray()
    async with asyncio.timeout(_BODY_TIMEOUT):
        async for chunk in request.stream():
            if len(body) + len(chunk) > _MAX_BODY_BYTES:
                raise HTTPException(413, "Request too large")
            body.extend(chunk)
    if expected is not None and len(body) != expected:
        raise HTTPException(400, "Invalid request framing")
    try:
        value = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
        _check_json(value)
        return adapter.validate_python(value)
    except (ValueError, RecursionError):
        raise RequestValidationError([]) from None


class Guard:
    """Authenticate and bound concurrent work before buffering or parsing any body."""

    def __init__(self, app):
        self.app = app
        self.limit = setting("ROUTER_MAX_INFLIGHT", 256, 1, 8192, int)
        self.active = 0
        self.rate = setting("ROUTER_KEY_RPS", 0, 0, 1_000_000, int)
        self.burst = setting("ROUTER_KEY_BURST", self.rate or 1, 1, 1_000_000, int)
        # One token bucket per configured key index. No client-supplied map keys.
        self.buckets = {}

    def admit(self, index):
        now = monotonic()
        balance, last = self.buckets.get(index, (self.burst, now))
        balance = min(self.burst, balance + self.rate * (now - last))
        if balance < 1:
            return False
        self.buckets[index] = (balance - 1, now)
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        native = scope["path"] in anthropic.PATHS or (
            scope["method"] == "GET"
            and (
                scope["path"] == "/v1/models" or scope["path"].startswith("/v1/models/")
            )
            and any(
                k in (b"anthropic-version", b"x-api-key") for k, _ in scope["headers"]
            )
        )
        started = False

        async def private_send(event):
            nonlocal started
            if event["type"] == "http.response.start":
                started = True
                event["headers"] = [
                    (k, v) for k, v in event["headers"] if k.lower() != b"cache-control"
                ] + [
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(event)

        async def reject(status):
            headers = {"Retry-After": "1"} if status in (429, 503) else {}
            if status == 401:
                headers["WWW-Authenticate"] = "Bearer"
            await JSONResponse(
                anthropic.error_body(status)
                if native
                else {"error": {"message": "Request rejected", "code": status}},
                status,
                headers=headers,
            )(scope, receive, private_send)

        if scope["path"] in ("/healthz", "/readyz") and scope["method"] == "GET":
            return await self.app(scope, receive, private_send)
        auth = [v for k, v in scope["headers"] if k == b"authorization"]
        scheme, _, secret = (auth[0] if len(auth) == 1 else b"").partition(b" ")
        api_keys = [v for k, v in scope["headers"] if k == b"x-api-key"]
        if native and api_keys:
            if auth or len(api_keys) != 1:
                return await reject(401)
            scheme, secret = b"bearer", api_keys[0]
        matched = None
        for index, key in enumerate(scope["app"].state.keys):
            if hmac.compare_digest(secret, key):
                matched = index
        if scheme.lower() != b"bearer" or matched is None:
            return await reject(401)
        if native:
            versions = [v for k, v in scope["headers"] if k == b"anthropic-version"]
            if (
                len(versions) != 1
                or versions[0].decode("latin-1") not in anthropic.VERSIONS
                or any(k == b"anthropic-beta" for k, _ in scope["headers"])
            ):
                return await reject(400)
        if self.active >= self.limit:
            return await reject(503)
        if self.rate and not self.admit(matched):
            return await reject(429)
        self.active += 1
        try:
            await self.app(scope, receive, private_send)
        except Exception as exc:
            # No exception traceback from the provider or parser reaches the server logs.
            if not started:
                return await reject(408 if isinstance(exc, TimeoutError) else 500)
            # Never replay a request whose stream has started.
            return
        finally:
            self.active -= 1


async def decide(request: Request, body: Transcript | CountTokens):
    state = request.app.state
    query = body.query()
    try:
        decision = await state.batcher.route(query)
    except (asyncio.QueueFull, TimeoutError):
        raise HTTPException(503, "Router busy", headers={"Retry-After": "1"}) from None
    except Exception:
        raise HTTPException(503, "Inference unavailable") from None
    target, rule = state.policy.resolve(
        decision,
        query.prompt,
        body.chars(),
        body.has_tools(),
        body.structured(),
    )
    return decision, target, rule


def create_app(*, transport=None):
    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        for name in ("uvicorn.access", "httpcore", "httpx"):
            logging.getLogger(name).setLevel(logging.WARNING)
        state.keys = [
            k.strip().encode()
            for k in os.getenv("ROUTER_API_KEYS", "").split(",")
            if k.strip()
        ]
        if not state.keys:
            raise ValueError("ROUTER_API_KEYS is required")
        state.output_limit = setting("ROUTER_MAX_OUTPUT_TOKENS", 0, 0, 131072, int)
        state.policy = Policy.load()
        router = Router()
        if router.network:
            router.route("Warm up the router")
            router.counts.clear()
        aliases = state.policy.targets if os.getenv("ROUTER_CONFIG") else None
        state.gateway = Gateway.from_env(transport=transport, aliases=aliases)
        try:
            state.batcher = Batcher(router)
            try:
                yield
            finally:
                await state.batcher.close()
        finally:
            await state.gateway.aclose()

    app = FastAPI(
        title="LLM AutoRouter",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )
    app.add_middleware(Guard)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {"error": {"message": "Invalid request body", "code": 422}}, 422
        )

    async def resolve_target(request, body):
        if body.model == "auto":
            _, target, _ = await decide(request, body)
            return target
        if body.model not in request.app.state.policy.expose:
            raise HTTPException(404, "Unknown model")
        return body.model

    @app.post(anthropic.CREATE)
    @app.post(anthropic.COUNT)
    async def messages(request: Request):
        count = request.scope["path"] == anthropic.COUNT
        version = request.headers["anthropic-version"]
        state = request.app.state
        try:
            body = await _read_json(request, _COUNT_BODY if count else _MESSAGES_BODY)
            if (
                not count
                and state.output_limit
                and body.max_tokens > state.output_limit
            ):
                raise HTTPException(400)
            payload = body.model_dump(exclude_none=True, exclude_unset=True)
            if version == "2026-10-21" and payload.keys() & {
                "temperature",
                "top_p",
                "top_k",
            }:
                raise HTTPException(400)
            target = await resolve_target(request, body)
        except RequestValidationError:
            return JSONResponse(anthropic.error_body(400), 400)
        except HTTPException as exc:
            return JSONResponse(
                anthropic.error_body(exc.status_code),
                exc.status_code,
                headers=exc.headers,
            )
        return await state.gateway.chat(target, payload, version=version, count=count)

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready(request: Request):
        batcher = request.app.state.batcher
        if batcher.task.done() or batcher.queue.full():
            raise HTTPException(503, "Router unavailable")
        return {"backend": batcher.router.backend, "device": batcher.router.device}

    @app.get("/v1/models/{alias}")
    async def model(request: Request, alias: str):
        if "anthropic-version" not in request.headers:
            raise HTTPException(404)
        if alias not in ("auto", *request.app.state.policy.expose):
            return JSONResponse(anthropic.error_body(404), 404)
        return anthropic.model_info(alias)

    @app.get("/v1/models")
    async def models(request: Request):
        if "anthropic-version" in request.headers:
            try:
                return anthropic.model_list(
                    ("auto", *request.app.state.policy.expose), request.query_params
                )
            except ValueError:
                return JSONResponse(anthropic.error_body(400), 400)
        return {
            "object": "list",
            "data": [
                {"id": t, "object": "model", "created": 0, "owned_by": "router"}
                for t in ("auto", *request.app.state.policy.expose)
            ],
        }

    @app.get("/metrics")
    async def metrics(request: Request):
        state = request.app.state
        return {
            "routing": dict(state.batcher.router.counts),
            "queued": state.batcher.queue.qsize(),
            "batching": state.batcher.stats,
            "upstream": state.gateway.stats(),
        }

    @app.post("/v1/route")
    async def route(request: Request):
        body = await _read_json(request, _ROUTE_BODY)
        if isinstance(body, Prompt):
            body = Transcript(
                messages=[Message(role="user", content=body.prompt)],
                tools=body.tools,
                response_format=body.response_format,
            )
        decision, target, rule = await decide(request, body)
        result = asdict(decision)
        result.update(
            level=LEVELS[decision.model],
            model=target,
            rule=rule,
            probabilities={LEVELS[k]: v for k, v in decision.probabilities.items()},
        )
        return result

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await _read_json(request, _CHAT_BODY)
        state = request.app.state
        if state.output_limit:
            requested = body.max_tokens or body.max_completion_tokens
            if requested is None:
                body.max_tokens = state.output_limit
            elif requested > state.output_limit:
                raise HTTPException(422, "Output token limit exceeded")
        target = await resolve_target(request, body)
        payload = body.model_dump(exclude_none=True)
        for msg in payload["messages"]:
            if msg.get("tool_calls"):
                msg.setdefault("content", None)
        return await state.gateway.chat(target, payload)

    return app


app = create_app()
