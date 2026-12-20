from concurrent.futures import ThreadPoolExecutor

import pytest

from autorouter.sessions import SessionBusy, SessionStore, SessionUnavailable


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def add(store, key, prompt="hi", answer="hello", tier="mini"):
    with store.context(key, [user(prompt)]) as turn:
        turn.commit(tier, answer)


@pytest.fixture
def store():
    db = SessionStore()
    yield db
    db.close()


def test_session_and_stateless_isolation(store):
    add(store, "alpha", "お元気ですか？", "元気です。", "opus")
    add(store, None)
    for key in ["beta", None]:
        with store.context(key, [user("next")]) as turn:
            assert turn.messages == [user("next")]
            assert turn.previous_tier is None
    with store.context("alpha", [user("und du?")]) as turn:
        assert turn.previous_tier == "opus"
        assert turn.messages == [
            user("お元気ですか？"),
            assistant("元気です。"),
            user("und du?"),
        ]
        turn.commit("mini")
    with store.context("alpha", [user("plus?")]) as turn:
        assert turn.messages[-2:] == [user("und du?"), user("plus?")]
        assert turn.previous_tier == "mini"


def test_full_transcript_and_edit(store):
    add(store, "a")
    full = [user("hi"), assistant("hello"), user("hi")]
    with store.context("a", full) as turn:
        assert turn.messages == full
        assert turn.previous_tier == "mini"
        turn.commit("opus", "again")
    assert len(full) == 3
    edited = [user("bye"), assistant("see you"), user("wait")]
    with store.context("a", edited) as turn:
        assert turn.messages == edited
        assert turn.previous_tier is None


def test_prefix_replacement_and_whole_turn_eviction():
    store = SessionStore(max_messages=4)
    first = {"role": "system", "content": "Answer in German."}
    second = {"role": "system", "content": "Answer in English."}
    with store.context("a", [first, user("hi")]) as turn:
        turn.commit("mini", "hallo")
    with store.context("a", [second, user("hi")]) as turn:
        assert turn.messages == [second, user("hi"), assistant("hallo"), user("hi")]
        turn.commit("mini", "hello")
    with store.context("a", [user("next")]) as turn:
        assert turn.messages == [second, user("hi"), assistant("hello"), user("next")]
    store.close()


def test_character_limit_never_cuts_new_input_or_orphans_answer():
    store = SessionStore(max_chars=5)
    add(store, "a", "あい", "你好")
    with store.context("a", [user("?")]) as turn:
        assert turn.messages == [user("あい"), assistant("你好"), user("?")]
    with store.context("a", [user("123456")]) as turn:
        assert turn.messages == [user("123456")]
        turn.commit("opus", "ok")
    with store.context("a", [user("ok")]) as turn:
        assert turn.messages == [user("ok")]
        assert turn.previous_tier == "opus"
    store.close()


def test_turn_rollback_and_delete(store):
    add(store, "a")
    with (
        pytest.raises(RuntimeError, match="abort"),
        store.context("a", [user("failed")]) as turn,
    ):
        turn.commit("opus", "partial")
        raise RuntimeError("abort")
    with store.context("a", [user("ignored")]):
        pass
    with store.context("a", [user("yes")]) as turn:
        assert turn.messages == [user("hi"), assistant("hello"), user("yes")]
        assert turn.previous_tier == "mini"
    assert store.delete("a")
    assert not store.delete("a")


def test_concurrent_turns_and_delete(store):
    with ThreadPoolExecutor(max_workers=2) as pool, store.context("a", [user("hi")]):
        with pytest.raises(SessionBusy):
            pool.submit(add, store, "a").result(timeout=2)
        with pytest.raises(SessionBusy):
            pool.submit(store.delete, "a").result(timeout=2)
        pool.submit(add, store, "b").result(timeout=2)
    assert store.delete("b")


def test_active_slots_and_eviction(monkeypatch):
    monkeypatch.setattr("autorouter.sessions.time.time", lambda: 100.0)
    store = SessionStore(max_count=2)
    add(store, "a")
    add(store, "b")
    with (
        store.context("a", [user("locked")]),
        store.context("c", [user("new")]) as turn,
    ):
        with pytest.raises(SessionUnavailable):
            add(store, "d")
        turn.commit("mini")
    assert not store.delete("b")
    assert store.delete("a")
    assert store.delete("c")
    store.close()


def test_optional_persistence_and_expiry(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite"
    now = 100.0
    monkeypatch.setattr("autorouter.sessions.time.time", lambda: now)
    monkeypatch.setenv("SESSION_DB", str(path))
    monkeypatch.setenv("SESSION_TTL_SECONDS", "5")
    store = SessionStore.from_env()
    add(store, "persistent")
    with pytest.raises(SessionUnavailable):
        SessionStore.from_env()
    store.close()
    store = SessionStore.from_env()
    now += 4
    with store.context("persistent", [user("next")]) as turn:
        assert turn.messages[0] == user("hi")
    now += 1
    with store.context("persistent", [user("next")]) as turn:
        assert turn.previous_tier is None
        assert turn.messages == [user("next")]
    assert not store.delete("persistent")
    store.close()


def test_bad_input_and_closed_store(store):
    with pytest.raises(ValueError):
        SessionStore(max_chars=0)
    with pytest.raises(ValueError):
        add(store, "")
    with pytest.raises(ValueError):
        add(store, "x" * 513)
    with pytest.raises(ValueError), store.context("a", []):
        pass
    store.close()
    with pytest.raises(SessionUnavailable):
        add(store, "a")
