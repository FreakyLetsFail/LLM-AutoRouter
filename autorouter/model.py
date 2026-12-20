"""One local multilingual checkpoint. Loading never resolves a Hub model ID."""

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
FILES = (
    "model.safetensors",
    "rl_agent_config.json",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)


class Laya:
    def __init__(self):
        folder = Path(os.getenv("ROUTER_MODEL_DIR", "models/multilingual")).resolve()
        for name in FILES:
            if not (folder / name).is_file():
                raise FileNotFoundError(
                    f"Missing {folder / name}. Run python -m autorouter.prepare on a connected host."
                )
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
