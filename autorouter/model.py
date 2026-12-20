"""One local multilingual checkpoint. Loading never resolves a Hub model ID."""

import hashlib
import math
import os
from pathlib import Path

TIERS = ("mini", "chatgpt5.6", "opus")
QUESTIONS = {
    "model_selection": {
        "type": "choice",
        "instructions": "Choose the smallest capable model by task complexity, regardless of language.",
        "criteria": {
            "mini": "Simple factual question, calculation, translation, formatting, extraction, correction, brief summary or classification.",
            "chatgpt5.6": "Ordinary conversation, explanation, creative writing, planning, straightforward programming or basic debugging.",
            "opus": "Advanced multi-step reasoning, rigorous proof, complex design, systemic debugging, conflicting constraints or expert analysis.",
        },
    }
}
# SHA-256 of the exact snapshot staged by autorouter.prepare.
FILES = {
    "model.safetensors": "9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204",
    "rl_agent_config.json": "25061739243b617ad88d1219ba6f8a9c86c5881ca28df024fa2d9b3b2fcc30c6",
    "encoder/config.json": "83f6916d13ef0f556ac461f28308dc2bffa7ebeadee8ec9e2db5812020ea5bb4",
    "tokenizer/tokenizer.json": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
    "tokenizer/tokenizer_config.json": "6c6b2d8e3c84ce0e671c129cd6b374b235d6f9863042a5836358d00a89bbb5a1",
}


def verify_file(path, expected):
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Expected regular file {path}")
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Integrity check failed for {path.name}")


def verify_snapshot(folder):
    for item in folder.rglob("*"):
        if item.is_symlink() or (
            not item.is_dir() and item.relative_to(folder).as_posix() not in FILES
        ):
            raise ValueError("Unexpected file or symbolic link in classifier snapshot")
    for name, digest in FILES.items():
        verify_file(folder / name, digest)


class Laya:
    def __init__(self):
        folder = Path(os.getenv("ROUTER_MODEL_DIR", "models/multilingual")).resolve()
        verify_snapshot(folder)
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from laya import Agent

        device = os.getenv("ROUTER_DEVICE", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(int(os.getenv("ROUTER_CPU_THREADS", "4")))
        self.agent = Agent(str(folder), device=device, vegaml=False)
        # Do not let the fast BPE tokenizer retain pieces of user text.
        bpe = self.agent.tok.backend_tokenizer.model
        bpe._clear_cache()
        bpe._resize_cache(0)
        self.device = str(self.agent.device)
        if device.startswith("cuda") and not self.device.startswith("cuda"):
            raise RuntimeError(f"Requested {device} but Laya selected {self.device}")

    def scores(self, prompts):
        results = self.agent.predict_batch(prompts, QUESTIONS, sort_by_length=True)
        for result in results:
            scores = result["answers"]["model_selection"]["probabilities"]
            values = [float(scores[t]) for t in TIERS]
            if not all(math.isfinite(x) and x >= 0 for x in values) or not sum(values):
                raise ValueError("Invalid Laya scores")
            yield {t: x / sum(values) for t, x in zip(TIERS, values, strict=True)}
