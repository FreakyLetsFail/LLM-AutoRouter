import json

import pytest

from autorouter.policy import Policy
from autorouter.routing import Router


def config():
    return {
        "targets": {"internal": "chat-private", "other": "gpt-5.5"},
        "defaults": dict.fromkeys(("simple", "standard", "complex"), "internal"),
        "uncertain": "other",
        "expose": ["other"],
        "rules": [
            {"name": "german", "languages": ["de"], "target": "other"},
            {"name": "weak", "max_confidence": 0.4, "target": "internal"},
        ],
    }


def test_order_and_language():
    p = Policy.model_validate(config())
    answer = Router("rules").route("Erkläre die Architektur von Datenbanken.")
    assert p.resolve(answer, "", 100) == ("other", "german")
    answer = Router("rules").route("2+2")
    assert p.resolve(answer, "", 100) == ("internal", "default")


@pytest.mark.parametrize(
    "override",
    [
        {"targets": {"auto": "internal"}},
        {"expose": ["unknown"]},
        {"rules": [{"name": "none", "target": "other"}]},
        {"defaults": {"simple": "other"}},
        {"uncertain": "external"},
        {"rules": [{"name": "oops", "target": "other", "langauges": ["de"]}]},
    ],
)
def test_config_fails_closed(override):
    with pytest.raises(ValueError):
        Policy.model_validate({**config(), **override})


def test_duplicate_json_keys(monkeypatch, tmp_path):
    cfg = tmp_path / "policy.json"
    cfg.write_text('{"uncertain":"other",' + json.dumps(config())[1:])
    monkeypatch.setenv("ROUTER_CONFIG", str(cfg))
    with pytest.raises(ValueError, match="Duplicate"):
        Policy.load()
