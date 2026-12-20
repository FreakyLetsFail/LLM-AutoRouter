import json
from pathlib import Path

import pytest

from autorouter import routing
from autorouter.routing import Router
from classifier import Classifier
from evaluation import evaluate


def test_cache_no_sticky_topic():
    r = Router("rules", cache_size=1)
    assert r.route("Warum?", "opus").model == "opus"
    assert r.route("Warum?").cached
    assert r.route("Warum?").model != "opus"
    assert r.route("Translate into German: Happy birthday!", "opus").model == "mini"
    assert not r.route("Warum?").cached
    assert len(r.cache) == 1


def test_optional_model_and_gating(monkeypatch):
    class Stub:
        device = "cpu"

        def scores(self, prompts):
            assert prompts == ["xyz"]
            yield dict(zip(routing.TIERS, [0.01, 0.01, 0.98], strict=True))

    monkeypatch.setattr(routing, "Laya", Stub)
    r = Router("hybrid")
    assert r.route("1+2").source == "rules"
    result = r.route("xyz")
    assert result.source == "hybrid" and result.model == "opus"
    assert sum(result.probabilities.values()) == pytest.approx(1)


def test_missing_weights_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("ROUTER_MODEL_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        Router("laya")


def test_reports_and_compatibility():
    assert (
        Classifier("rules").predict("1 + 1")["answers"]["model_selection"]["choice"]
        == "mini"
    )
    report = evaluate("test_prompts.json", backend="rules", batch=8, fit=True)
    assert len(report["results"]) == 60
    assert report["summary"]["accuracy"] >= 0.85
    fit = report["summary"]["calibration"]
    assert fit["after"] <= fit["before"]
    for path in Path("tests/data").glob("*.json"):
        cases = json.loads(path.read_text())
        assert len({(c["language"], c["expected_model"]) for c in cases}) == 45
