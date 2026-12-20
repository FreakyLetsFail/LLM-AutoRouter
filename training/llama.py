"""Offline Llama Instruct routing recipe. Only the explicit 'train' command updates weights."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .corpus import LEVELS, ROOT, TRAIN, labeled, render


def evaluation_rows(split):
    path = ROOT / f"tests/data/{split}.json"
    return [labeled(row, split) for row in json.loads(path.read_text(encoding="utf-8"))]


def tokens(tokenizer, messages, *, generate):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=generate,
        date_string="01 Jan 2026",
    )
    return tokenizer.encode(text, add_special_tokens=False)


def encode(row, tokenizer, limit):
    """Match the chat template exactly and supervise only label + turn terminator."""
    messages = row["messages"]
    prefix = tokens(tokenizer, messages[:-1], generate=True)
    full = tokens(tokenizer, messages, generate=False)
    if full[: len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError(f"Incompatible chat template for {row['id']}")
    suffix = full[len(prefix) :]
    if (
        tokenizer.decode(suffix, skip_special_tokens=True).strip()
        != messages[-1]["content"]
    ):
        raise ValueError(f"Incorrect assistant label boundary for {row['id']}")
    if len(full) > limit:
        raise ValueError(
            f"{row['id']} needs {len(full)} tokens. Increase --max-length."
        )
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": [-100] * len(prefix) + suffix,
    }


def prepare(tokenizer, limit):
    if render() != TRAIN.read_bytes():
        raise ValueError("Run python -m training.corpus --check before tokenization")
    with TRAIN.open(encoding="utf-8") as file:
        train = [encode(json.loads(line), tokenizer, limit) for line in file]
    validation = [encode(row, tokenizer, limit) for row in evaluation_rows("holdout")]
    print(
        f"{len(train)} training and {len(validation)} validation examples. "
        f"Longest sequence: {max(len(x['input_ids']) for x in train + validation)} tokens."
    )
    return train, validation


def base_model(path):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The reference recipe requires one BF16-capable CUDA GPU.")
    # Local directories only, with network and remote imports disabled.
    return AutoModelForCausalLM.from_pretrained(  # nosec B615
        path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        use_safetensors=True,
    )


def train(args, tokenizer):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    if args.output.exists():
        raise FileExistsError("Use a new --output directory.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Launch this single-GPU recipe with python, not torchrun")
    set_seed(312)
    dataset, validation = prepare(tokenizer, args.max_length)
    model = get_peft_model(
        base_model(args.model),
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        ),
    )
    model.config.use_cache = False
    model.print_trainable_parameters()
    options = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        learning_rate=1e-4,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
        eval_strategy="epoch",
        prediction_loss_only=True,
        save_strategy="no",
        report_to="none",
        push_to_hub=False,
        seed=312,
    )

    # Each microbatch has one variable-length sequence, so no padding is needed.
    def collate(examples):
        return {
            k: torch.tensor([x[k] for x in examples], dtype=torch.long)
            for k in examples[0]
        }

    trainer = Trainer(
        model=model,
        args=options,
        train_dataset=dataset,
        eval_dataset=validation,
        data_collator=collate,
    )
    trainer.train()
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)


def score(args, tokenizer):
    import torch
    from peft import PeftModel

    model = base_model(args.model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model = model.to("cuda").eval()
    rows = evaluation_rows(args.split)
    confusion = {label: Counter() for label in LEVELS}
    with torch.inference_mode():
        for row in rows:
            messages = row["messages"]
            ids = tokens(tokenizer, messages[:-1], generate=True)
            data = torch.tensor([ids], device="cuda")
            output = model.generate(
                input_ids=data,
                attention_mask=torch.ones_like(data),
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            response = tokenizer.decode(
                output[0, len(ids) :], skip_special_tokens=True
            ).strip()
            confusion[messages[-1]["content"]][
                response if response in LEVELS else "invalid"
            ] += 1
    correct = sum(confusion[key][key] for key in LEVELS)
    print(
        json.dumps(
            {
                "split": args.split,
                "count": len(rows),
                "correct": correct,
                "accuracy": correct / len(rows),
                "confusion": confusion,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train", "score"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--model",
            type=Path,
            required=True,
            help="Local Instruct checkpoint directory",
        )
        if name != "score":
            sub.add_argument("--max-length", type=int, default=2048)
        if name == "train":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--epochs", type=int, choices=range(1, 11), default=1)
        if name == "score":
            sub.add_argument("--adapter", type=Path)
            sub.add_argument(
                "--split", choices=("holdout", "acceptance"), default="holdout"
            )
    args = parser.parse_args()
    if not args.model.is_dir() or (
        getattr(args, "adapter", None) and not args.adapter.is_dir()
    ):
        parser.error("Supply existing local directories")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from transformers import AutoTokenizer

    # Same offline restriction as base_model.
    tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
        args.model, local_files_only=True, trust_remote_code=False
    )
    if args.command == "check":
        prepare(tokenizer, args.max_length)
    elif args.command == "train":
        train(args, tokenizer)
    else:
        score(args, tokenizer)


if __name__ == "__main__":
    main()
