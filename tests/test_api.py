import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from autorouter.api import create_app
from autorouter.batching import Batcher
from autorouter.routing import Query, Router

ROUTE = "/v1/route"
CHAT = "/v1/chat/completions"
COMPLEX = "Design a distributed architecture with failover and replication."


@pytest.fixture(autouse=True)
def reset_env(monkeypatch):
    import os

    for key in list(os.environ):
        if key.startswith(("UPSTREAM_", "SESSION_", "ROUTER_")):
            monkeypatch.delenv(key)


def chat(prompt, **kwargs):
    return {"messages": [{"role": "user", "content": prompt}], **kwargs}


def test_startup_requires_key():
    with pytest.raises(ValueError, match="ROUTER_API_KEYS"), TestClient(create_app()):
        pass


AUTH = {"Authorization": "Bearer test-key"}


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("ROUTER_API_KEYS", "test-key,second")
    monkeypatch.setenv("ROUTER_CONFIG", "examples/routes.json")


def test_access_and_stateless_followups(configured):
    with TestClient(create_app()) as c:
        assert c.get("/readyz").status_code == 200
        assert c.get("/metrics").status_code == 401
        assert c.post(ROUTE, content=b"not even json").status_code == 401
        assert (
            c.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )
        c.headers.update(AUTH)
        assert [x["id"] for x in c.get("/v1/models").json()["data"]] == ["auto"]
        assert c.post(CHAT, json=chat("test", model="opus")).status_code == 404
        assert c.post(ROUTE, json={"prompt": "x", "session_id": "y"}).status_code == 422
        assert c.post(ROUTE, json={"prompt": COMPLEX}).json()["model"] == "opus"
        assert c.post(ROUTE, json={"prompt": "Warum?"}).json()["reason"] != "followup"
        data = {
            "messages": [
                {"role": "user", "content": COMPLEX},
                {"role": "assistant", "content": "..."},
                {"role": "user", "content": "Warum?"},
            ]
        }
        res = c.post(ROUTE, json=data).json()
        assert (res["model"], res["reason"]) == ("opus", "followup")
        assert "cached" not in res and not hasattr(c.app.state, "sessions")


@pytest.mark.parametrize("stream", [True, False])
def test_proxy_no_storage(configured, stream, tmp_path, monkeypatch, caplog):
    canary = "PRIVATE_MARKER_3891"
    seen = []

    def handler(req):
        assert "x-session-id" not in req.headers and "authorization" not in req.headers
        obj = json.loads(req.content)
        seen.append(obj)
        if obj["stream"]:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    for key in ["SESSION_DB", "ROUTER_CACHE_SIZE"]:
        monkeypatch.setenv(key, str(tmp_path / "forbidden"))
    with TestClient(
        create_app(transport=httpx.MockTransport(handler)), headers=AUTH
    ) as c:
        r = c.post(
            CHAT,
            headers={"X-Session-ID": "private"},
            json=chat(
                "Explain " + canary,
                stream=stream,
                metadata={"id": "hidden"},
                user="hidden",
            ),
        )
        assert (
            r.status_code == 200
            and "hi" in r.text
            and r.headers["cache-control"] == "no-store"
        )
        assert "metadata" not in seen[0] and "user" not in seen[0]
        assert c.post(CHAT, json=chat("Warum?")).status_code == 200
        assert len(seen[1]["messages"]) == 1
        assert canary not in c.get("/metrics").text
        assert not list(tmp_path.iterdir())
        assert canary not in caplog.text
        assert canary not in repr(vars(c.app.state.batcher.router))


def test_config_conditions(configured):
    with TestClient(create_app(), headers=AUTH) as c:
        for body, target in [
            ({"prompt": "2+2"}, "haiku"),
            ({"prompt": "Explain the water cycle"}, "sonnet"),
            ({"prompt": COMPLEX}, "opus"),
            ({"prompt": "Explain Python."}, "gpt-5.5"),
            ({"prompt": "2+2", "response_format": {"type": "json_object"}}, "gpt-5.5"),
            ({"prompt": "hi" * 17000}, "opus"),
        ]:
            result = c.post(ROUTE, json=body).json()
            assert result["model"] == target


def test_tools_and_client_history(configured):
    def handler(req):
        data = json.loads(req.content)
        assert data["model"] == "sonnet"
        assert data["messages"][1]["content"] is None
        assert data["messages"][2]["tool_call_id"] == "abc"
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    payload = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "2+2"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "abc",
                        "type": "function",
                        "function": {"name": "sum", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "abc", "content": "4"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "sum", "parameters": {"type": "object"}},
            }
        ],
    }
    with TestClient(
        create_app(transport=httpx.MockTransport(handler)), headers=AUTH
    ) as c:
        assert c.post(CHAT, json=payload).status_code == 200


def test_validation(configured):
    with TestClient(create_app(), headers=AUTH) as c:
        for body in (
            {},
            {"prompt": " "},
            {"messages": []},
            {"prompt": "a", "messages": []},
            chat("x", store=True),
            chat("x", api_base="private"),
            chat("x", session_id="id"),
        ):
            reply = c.post(CHAT, json=body)
            assert reply.status_code == 422 and "private" not in reply.text
        assert c.post(ROUTE, content=b" " * 1048577).status_code == 413


@pytest.mark.asyncio
async def test_batch_dedup_and_recovery(monkeypatch):
    monkeypatch.setenv("ROUTER_BATCH_MS", "5")
    r = Router()
    worker = Batcher(r)
    original = r._infer
    sizes = []

    def fail_once(texts):
        sizes.append(len(texts))
        if len(sizes) == 1:
            raise RuntimeError("offline test")
        return original(texts)

    monkeypatch.setattr(r, "_infer", fail_once)
    try:
        with pytest.raises(RuntimeError):
            await worker.route(Query("test"))
        out = await asyncio.gather(
            *(worker.route(Query(p)) for p in ("2+2", "2+2", COMPLEX))
        )
        assert [x.model for x in out] == ["mini", "mini", "opus"]
        assert sizes == [1, 2]
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_batch_drops_references_and_overload(monkeypatch):
    import gc
    import weakref

    monkeypatch.setenv("ROUTER_BATCH_MS", "20")
    monkeypatch.setenv("ROUTER_QUEUE_SIZE", "1")
    worker = Batcher(Router())
    try:
        msg = Query("synthetic-canary")
        reference = weakref.ref(msg)
        await worker.route(msg)
        del msg
        await asyncio.sleep(0)
        gc.collect()
        assert reference() is None
        tasks = [asyncio.create_task(worker.route(Query(str(i)))) for i in range(10)]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        assert any(isinstance(reply, asyncio.QueueFull) for reply in outcomes)
        assert worker.stats["rejected"] > 0
        worker.timeout = 0.001
        with pytest.raises(TimeoutError):
            await worker.route(Query("Timeout example"))
        assert worker.stats["timeouts"] == 1
    finally:
        await worker.close()


def test_manual_alias_is_opt_in(monkeypatch, tmp_path, configured):
    from pathlib import Path

    config = json.loads(Path("examples/routes.json").read_text())
    config.update(expose=["gpt-5.5"])
    config["targets"]["gpt-5.5"] = "legacy-gpt"
    p = tmp_path / "routing.json"
    p.write_text(json.dumps(config))
    monkeypatch.setenv("ROUTER_CONFIG", str(p))

    def handler(req):
        assert json.loads(req.content)["model"] == "legacy-gpt"
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    with TestClient(
        create_app(transport=httpx.MockTransport(handler)), headers=AUTH
    ) as c:
        assert [x["id"] for x in c.get("/v1/models").json()["data"]] == [
            "auto",
            "gpt-5.5",
        ]
        assert c.post(CHAT, json=chat("x", model="gpt-5.5")).status_code == 200
        assert c.post(CHAT, json=chat("x", model="legacy-gpt")).status_code == 404
