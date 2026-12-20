"""Fit a small regularized classifier on frozen multilingual Laya embeddings."""

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from .model import TIERS, Laya

VERSION = 1


def structure(text):
    # Bound the influence of pasted data on the complexity estimate.
    instruction = re.split(r"\n```|:\s*\n", text.strip(), maxsplit=1)[0][:2000]
    cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", instruction))
    size = len(instruction) + 1.8 * cjk
    pauses = len(re.findall(r"[,，、;؛،]", instruction))
    sentences = len(re.findall(r"[.।。!！?？؟](?!\d)", instruction))
    return [
        math.log1p(size),
        math.log1p(pauses),
        math.log1p(sentences),
        float(bool(re.search(r"[:：]", text))),
        float(bool(re.search(r"[?？؟]", instruction))),
        float(bool(re.search(r"\d", instruction))),
        float(bool(re.search(r"[\"“«「‘]", instruction))),
    ]


def path():
    return Path(os.getenv("ROUTER_HEAD", Path(__file__).with_name("router.npz")))


class Encoder(Laya):
    def __init__(self):
        super().__init__()
        from laya import embed_fn_from_agent

        self.embed = embed_fn_from_agent(self.agent, max_length=384, batch_size=8)

    def features(self, prompts):
        vectors = self.embed(prompts).astype("float64")
        return np.column_stack((vectors, [structure(p) for p in prompts]))


def fit(x, targets):
    """Standardize features, then optimize multinomial logistic loss with L2 penalty."""
    import torch

    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-5)
    n = len(structure(""))
    # Balance the aggregate contribution of dense semantic and structural features.
    scale[:-n] *= math.sqrt(x.shape[1] - n)
    scale[-n:] *= math.sqrt(n)
    inputs = torch.from_numpy((x - mean) / scale).double()
    labels = torch.tensor(targets)
    weights = torch.zeros(
        (x.shape[1], len(TIERS)), requires_grad=True, dtype=torch.float64
    )
    bias = torch.zeros(len(TIERS), requires_grad=True, dtype=torch.float64)
    optimizer = torch.optim.LBFGS(
        [weights, bias], max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            inputs @ weights + bias, labels, reduction="sum"
        )
        loss = loss + 0.25 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return dict(
        version=VERSION,
        mean=mean,
        scale=scale,
        weights=weights.detach().numpy(),
        bias=bias.detach().numpy(),
        samples=len(targets),
    )


class Learned(Encoder):
    def __init__(self):
        super().__init__()
        with np.load(path(), allow_pickle=False) as head:
            if int(head["version"]) != VERSION:
                raise ValueError(
                    "Retrain the routing head with python -m autorouter.learned"
                )
            self.mean = head["mean"]
            self.scale = head["scale"]
            self.weights = head["weights"]
            self.bias = head["bias"]

    def scores(self, prompts):
        x = self.features(prompts)
        logits = ((x - self.mean) / self.scale) @ self.weights + self.bias
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        for row in scores / scores.sum(axis=1, keepdims=True):
            yield dict(zip(TIERS, row.tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("models/custom.npz"))
    args = parser.parse_args()
    rows = [
        r
        for source in args.datasets
        for r in json.loads(source.read_text(encoding="utf-8"))
    ]
    prompts = [r["prompt"].strip() for r in rows]
    labels = [TIERS.index(r["expected_model"]) for r in rows]
    if len(set(labels)) != len(TIERS) or not all(prompts):
        parser.error("Provide non-empty examples of all three tiers")
    if len(set(prompts)) != len(prompts):
        parser.error("Remove duplicate prompts before training")
    data = fit(Encoder().features(prompts), labels)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as file:
        np.savez(file, **data)
    print(f"Fitted on {len(rows)} prompts. Saved {args.output}")


if __name__ == "__main__":
    main()
