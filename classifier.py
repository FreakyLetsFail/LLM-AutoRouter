"""Compatibility facade for callers of the original Classifier.predict()."""

from dataclasses import asdict

from autorouter.model import QUESTIONS as questions  # noqa: F401
from autorouter.routing import Router


class Classifier:
    def __init__(self, backend=None):
        self.router = Router(backend)

    def predict(self, prompt):
        selection = asdict(self.router.route(prompt))
        selection["choice"] = selection.pop("model")
        return {"answers": {"model_selection": selection}}
