"""Stateless OpenAI-compatible text and function-calling gateway."""

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .batching import Batcher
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


class Guard:
    """Authenticate and bound concurrent work before buffering or parsing any body."""

    def __init__(self, app):
        self.app = app
        self.limit = setting("ROUTER_MAX_INFLIGHT", 256, 1, 8192, int)
        self.active = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False

        async def private_send(event):
            nonlocal started
            if event["type"] == "http.response.start":
                started = True
                event["headers"] = [
                    (k, v) for k, v in event["headers"] if k.lower() != b"cache-control"
                ] + [(b"cache-control", b"no-store")]
            await send(event)

        async def reject(status):
            headers = {"Retry-After": "1"} if status == 503 else {}
            if status == 401:
                headers["WWW-Authenticate"] = "Bearer"
            await JSONResponse(
                {"error": {"message": "Request rejected", "code": status}},
                status,
                headers=headers,
            )(scope, receive, private_send)

        if scope["path"] in ("/healthz", "/readyz") and scope["method"] == "GET":
            return await self.app(scope, receive, private_send)
        auth = [v for k, v in scope["headers"] if k == b"authorization"]
        scheme, _, secret = (auth[0] if len(auth) == 1 else b"").partition(b" ")
        if scheme.lower() != b"bearer" or not any(
            hmac.compare_digest(secret, k) for k in scope["app"].state.keys
        ):
            return await reject(401)
        if self.active >= self.limit:
            return await reject(503)
        self.active += 1
        try:
            if scope["method"] != "POST":
                return await self.app(scope, receive, private_send)
            body = bytearray()
            async with asyncio.timeout(15):
                while True:
                    event = await receive()
                    if event["type"] != "http.request":
                        return
                    body.extend(event.get("body", b""))
                    if len(body) > 1048576:
                        return await reject(413)
                    if not event.get("more_body"):
                        break

            async def replay():
                nonlocal body
                if body is None:
                    return await receive()
                data = bytes(body)
                body = None
                return {"type": "http.request", "body": data}

            await self.app(scope, replay, private_send)
        except Exception as exc:
            # No exception traceback from the provider or parser reaches the server logs.
            if not started:
                return await reject(408 if isinstance(exc, TimeoutError) else 500)
            # Never replay a request whose stream has started.
            return
        finally:
            self.active -= 1


async def decide(request: Request, body: Transcript):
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
        bool(body.response_format and body.response_format.get("type") != "text"),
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

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready(request: Request):
        batcher = request.app.state.batcher
        if batcher.task.done() or batcher.queue.full():
            raise HTTPException(503, "Router unavailable")
        return {"backend": batcher.router.backend, "device": batcher.router.device}

    @app.get("/v1/models")
    async def models(request: Request):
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
    async def route(request: Request, body: Prompt | Transcript):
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
    async def chat(request: Request, body: Chat):
        state = request.app.state
        target = body.model
        if target == "auto":
            _, target, _ = await decide(request, body)
        elif target not in state.policy.expose:
            raise HTTPException(404, "Unknown model")
        payload = body.model_dump(exclude_none=True)
        for msg in payload["messages"]:
            if msg.get("tool_calls"):
                msg.setdefault("content", None)
        return await state.gateway.chat(target, payload)

    return app


app = create_app()
