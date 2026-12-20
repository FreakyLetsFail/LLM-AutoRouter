"""Router-only API and OpenAI-compatible text chat gateway."""

import asyncio
import hashlib
import hmac
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .batching import Batcher
from .model import TIERS
from .routing import Query, Router
from .sessions import SessionBusy, SessionStore, SessionUnavailable
from .upstream import Gateway

SessionID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._-]{1,128}$")]
Text = Annotated[str, Field(min_length=1, max_length=128000, pattern=r"\S")]


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Message(StrictBody):
    role: Literal["system", "developer", "user", "assistant"]
    content: Text


class Input(StrictBody):
    session_id: SessionID | None = None
    messages: list[Message] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def check_turn(self):
        if self.messages[-1].role != "user":
            raise ValueError("End with a user message")
        if sum(len(m.content) for m in self.messages) > 128000:
            raise ValueError("Transcript too long")
        return self


class Route(Input):
    prompt: Text | None = None

    @model_validator(mode="before")
    @classmethod
    def expand_prompt(cls, values):
        if isinstance(values, dict) and "prompt" in values:
            if "messages" in values:
                raise ValueError("Supply prompt or messages")
            values = {
                **values,
                "messages": [{"role": "user", "content": values["prompt"]}],
            }
        return values


class StreamOptions(StrictBody):
    include_usage: bool


class Chat(Input):
    model: Literal["auto", "mini", "chatgpt5.6", "opus"] = "auto"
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

    @model_validator(mode="after")
    def validate_options(self):
        if self.stream_options and not self.stream:
            raise ValueError("stream_options requires stream=true")
        if self.max_tokens and self.max_completion_tokens:
            raise ValueError("Specify only one token limit")
        return self


class BodyLimit:
    """Limit both chunked and fixed-length bodies before parsing JSON."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] != "http.request":
                return
            body.extend(event.get("body", b""))
            if len(body) > 1048576:
                return await JSONResponse({"detail": "Payload too large"}, 413)(
                    scope, receive, send
                )
            if not event.get("more_body"):
                break
        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": bytes(body)}
            return await receive()

        return await self.app(scope, replay, send)


async def authenticate(request: Request, authorization: str = Header("")):
    keys = request.app.state.keys
    if not keys:
        return "local"
    scheme, _, secret = authorization.partition(" ")
    if scheme.lower() == "bearer" and any(
        hmac.compare_digest(secret.encode(), key) for key in keys
    ):
        return hashlib.sha256(secret.encode()).hexdigest()
    raise HTTPException(
        401, "Invalid bearer key", headers={"WWW-Authenticate": "Bearer"}
    )


def session_key(owner, endpoint, sid):
    return f"{owner}:{endpoint}:{sid}" if sid else None


def open_turn(request, body, owner, sid, endpoint):
    if sid and body.session_id and sid != body.session_id:
        raise HTTPException(400, "Conflicting session IDs")
    key = session_key(owner, endpoint, sid or body.session_id)
    return request.app.state.sessions.context(
        key, [m.model_dump() for m in body.messages]
    )


async def chat_turn(
    request: Request,
    body: Chat,
    owner=Depends(authenticate),
    x_session_id: SessionID | None = Header(None),
):
    # Request-scope teardown runs after the final SSE event (also on disconnect).
    with open_turn(request, body, owner, x_session_id, "chat") as turn:
        yield body, turn, owner


async def decide(request, turn, owner):
    try:
        return await request.app.state.batcher.route(Query.from_turn(turn, owner))
    except asyncio.QueueFull:
        raise HTTPException(503, "Router busy", headers={"Retry-After": "1"}) from None


def create_app(*, transport=None):
    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.keys = [
            k.strip().encode()
            for k in os.getenv("ROUTER_API_KEYS", "").split(",")
            if k.strip()
        ]
        router = Router()
        if router.network:
            router.route("Warm up the router")
            router.cache.clear()
            router.counts.clear()
        state.gateway = Gateway.from_env(transport=transport)
        try:
            state.sessions = SessionStore.from_env()
            try:
                state.batcher = Batcher(router)
                try:
                    yield
                finally:
                    await state.batcher.close()
            finally:
                state.sessions.close()
        finally:
            await state.gateway.aclose()

    app = FastAPI(
        title="LLM AutoRouter", lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.add_middleware(BodyLimit)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {
                "detail": [
                    {"loc": err["loc"], "type": err["type"]} for err in exc.errors()
                ]
            },
            422,
        )

    @app.exception_handler(SessionBusy)
    async def busy(request, exc):
        return JSONResponse(
            {"detail": "Session busy"}, 409, headers={"Retry-After": "1"}
        )

    @app.exception_handler(SessionUnavailable)
    async def unavailable(request, exc):
        return JSONResponse({"detail": "Session storage unavailable"}, 503)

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
    async def models(owner=Depends(authenticate)):
        return {
            "object": "list",
            "data": [
                {"id": t, "object": "model", "created": 0, "owned_by": "router"}
                for t in ("auto", *TIERS)
            ],
        }

    @app.get("/metrics")
    async def metrics(request: Request, owner=Depends(authenticate)):
        state = request.app.state
        return {
            "routing": dict(state.batcher.router.counts),
            "queued": state.batcher.queue.qsize(),
            "upstream": state.gateway.stats(),
        }

    @app.post("/v1/route")
    async def route(
        request: Request,
        body: Route,
        owner=Depends(authenticate),
        x_session_id: SessionID | None = Header(None),
    ):
        with open_turn(request, body, owner, x_session_id, "route") as turn:
            decision = await decide(request, turn, owner)
            turn.commit(decision.model)
            return decision

    @app.post("/v1/chat/completions")
    async def chat(request: Request, data=Depends(chat_turn)):
        body, turn, owner = data
        tier = body.model
        if tier == "auto":
            tier = (await decide(request, turn, owner)).model
        payload = body.model_dump(exclude_none=True, exclude={"session_id", "messages"})
        payload["messages"] = turn.messages
        return await request.app.state.gateway.chat(
            tier, payload, on_complete=turn.commit
        )

    @app.delete("/v1/sessions/{session_id}")
    async def reset(
        request: Request, session_id: SessionID, owner=Depends(authenticate)
    ):
        for endpoint in ("route", "chat"):
            request.app.state.sessions.delete(session_key(owner, endpoint, session_id))
        return Response(status_code=204)

    return app


app = create_app()
