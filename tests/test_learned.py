"""The neural smoke test runs only on hosts with staged weights."""

import os
from pathlib import Path

import pytest


def test_neural_offline(monkeypatch):
    folder = Path(os.getenv("ROUTER_MODEL_DIR", "models/multilingual"))
    if not (folder / "model.safetensors").exists():
        pytest.skip("No staged model")
    pytest.importorskip("laya")
    import socket

    from autorouter.routing import Query, Router

    def reject_network(*args):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket, "getaddrinfo", reject_network)
    r = Router("learned")
    sample = [
        "2+2",
        "Entwirf eine verteilte Architektur mit Failover und Transaktionen.",
        "東京はどこ？",
    ]
    results = r.route_many([Query(text) for text in sample])
    assert len(results) == 3
    assert all(
        s.source == "learned" and sum(s.probabilities.values()) == pytest.approx(1)
        for s in results
    )
    assert r.route(sample[0]).model == results[0].model
