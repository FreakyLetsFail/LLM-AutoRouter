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


def test_session_and_keys(monkeypatch):
    monkeypatch.setenv("ROUTER_API_KEYS", "first,second")
    with TestClient(create_app()) as c:
        assert c.get("/readyz").json()["backend"] == "rules"
        assert c.get("/metrics").status_code == 401
        assert c.post(ROUTE, json={"prompt": "Hi"}).status_code == 401
        c.headers.update({"Authorization": "Bearer first", "X-Session-ID": "one"})
        assert c.get("/v1/models").json()["data"][0]["id"] == "auto"
        assert c.post(ROUTE, json={"prompt": COMPLEX}).json()["model"] == "opus"
        reply = c.post(ROUTE, json={"prompt": "Warum?"}).json()
        assert (reply["model"], reply["reason"]) == ("opus", "followup")
        c.headers["Authorization"] = "Bearer second"
        other = c.post(ROUTE, json={"prompt": "Warum?"}).json()
        assert other["model"] != "opus"
        assert not other["cached"]
        assert c.delete("/v1/sessions/one").status_code == 204
        c.headers["Authorization"] = "Bearer first"
        assert c.post(ROUTE, json={"prompt": "Warum?"}).json()["reason"] == "followup"
        assert c.delete("/v1/sessions/one").status_code == 204
        assert c.post(ROUTE, json={"prompt": "Warum?"}).json()["reason"] != "followup"


def test_supplied_history_and_busy():
    with TestClient(create_app()) as c:
        messages = [
            {"role": "user", "content": COMPLEX},
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "Und weiter?"},
        ]
        result = c.post(ROUTE, json={"messages": messages}).json()
        assert (result["model"], result["reason"]) == ("opus", "followup")
        with c.app.state.sessions.context("local:route:s", messages):
            assert (
                c.post(ROUTE, json={"session_id": "s", "prompt": "Hi"}).status_code
                == 409
            )


@pytest.mark.parametrize("stream", [True, False])
def test_real_session_lifecycle(stream, monkeypatch):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if body["messages"][-1]["content"] == "fail":
            return httpx.Response(500)
        if body["stream"]:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"choices":[{"index":0,"delta":{"content":"Hallo!"}}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Hallo!"}}]}
        )

    monkeypatch.setenv("UPSTREAM_OPUS_MODEL", "served-large")
    with TestClient(create_app(transport=httpx.MockTransport(handler))) as c:
        result = c.post(CHAT, json=chat(COMPLEX, session_id="abc", stream=stream))
        assert result.headers["X-Routed-Model"] == "served-large"
        assert "Hallo!" in result.text
        assert c.post(CHAT, json=chat("fail", session_id="abc")).status_code == 502
        reply = c.post(CHAT, json=chat("Warum?", session_id="abc"))
        assert reply.headers["X-Routed-Tier"] == "opus"
        assert seen[-1]["messages"] == [
            {"role": "user", "content": COMPLEX},
            {"role": "assistant", "content": "Hallo!"},
            {"role": "user", "content": "Warum?"},
        ]
        assert "session_id" not in seen[0]
        assert c.get("/metrics").json()["upstream"]["opus"]["completed"] == 2
        c.post(CHAT, json=chat("Why?", model="mini"))
        assert len(seen[-1]["messages"]) == 1
        assert seen[-1]["model"] == "mini"


def test_validation():
    with TestClient(create_app()) as c:
        for body in (
            {},
            {"prompt": " "},
            {"prompt": "a", "session_id": "../x"},
            {"messages": []},
            {"prompt": "secret", "messages": []},
            {"messages": [{"role": "assistant", "content": "x"}]},
        ):
            reply = c.post(ROUTE, json=body)
            assert reply.status_code == 422 and "secret" not in reply.text
        assert (
            c.post(
                CHAT, json=chat("x", session_id="y"), headers={"X-Session-ID": "z"}
            ).status_code
            == 400
        )
        assert c.post(ROUTE, content=b" " * 1048577).status_code == 413
        assert c.post(CHAT, json=chat("x", tools=[])).status_code == 422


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
