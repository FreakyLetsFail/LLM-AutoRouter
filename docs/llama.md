[Documentation](README.md)  /  [Project overview](../README.md)

# Train a Llama routing adapter offline

The [corpus](../data/README.md) contains classification examples. Given a user request, the model should emit exactly `simple`, `standard` or `complex`. For example, the expected response to “Return only the year in 2024-06-15” is `simple`. Use a separate policy to map labels to your own models.

This optional [LoRA recipe](../training/llama.py) uses [Hugging Face PEFT](https://huggingface.co/docs/peft/en/quicktour). It ships without Llama weights or trained adapters. The repository's default router uses a separate [Laya head](evaluation.md). No training runs when serving requests, building the corpus or running `check`.

## 1. Stage the dependencies and checkpoint

Run commands from the repository root. Use Python 3.12 and a dedicated environment on a Linux x86-64 host. The reference training and scoring commands expect a single visible NVIDIA GPU with BF16 support. Memory needs depend on the checkpoint and sequence lengths. Keep the existing router environment separate.

```sh
python3.12 -m venv .venv/llama
. .venv/llama/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r locks/llama.txt
python -m pip check
python -m training.corpus --check
```

For an air-gapped server, download the packages on a connected machine with the same OS, architecture, Python and CUDA requirements. Use `python -m pip download --only-binary=:all: --require-hashes -r locks/llama.txt -d reports/wheels`. Transfer the wheel directory, repository and checkpoint through your approved process. Inside the server's environment, replace the install command above with `python -m pip install --no-index --find-links reports/wheels --only-binary=:all: --require-hashes -r locks/llama.txt`.

Choose an Instruct checkpoint with a compatible chat template, for example [Meta Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct). Obtain access under its own license and review its supported languages and usage terms. The corpus covers languages beyond that model's officially supported set. Apache 2.0 applies to this project's code and data. Check model-specific terms before sharing adapters or weights.

Place the authorized Transformers snapshot in `models/Llama-3.2-3B-Instruct/`. Include config, tokenizer, chat template, generation config, safetensors shards and the shard index if applicable. Record the model revision, dependency versions, data checksum and GPU for reproducibility. Keep these files outside Git.

## 2. Validate before allocating GPU memory

```sh
export MODEL="$PWD/models/Llama-3.2-3B-Instruct"
export ADAPTER="$PWD/models/router-lora"
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
python -m training.llama check --model "$MODEL"
```

This loads only the local tokenizer. It checks the training file and encodes all training and validation rows. The prefix includes the system instruction, user request and assistant header. Only the assistant label and turn ending contribute to loss. The check stops on incompatible templates or sequences longer than 2,048 tokens. For longer examples, verify the model's context limit and GPU memory, then pass the same `--max-length` to both `check` and `train`. Never truncate the label.

## 3. Measure a baseline and train

```sh
python -m training.llama score --model "$MODEL" --split holdout
python -m training.llama train --model "$MODEL" --output "$ADAPTER" --epochs 1
python -m training.llama score --model "$MODEL" --adapter "$ADAPTER" --split holdout
```

Use a new output directory for each run. The starting settings are LoRA rank 16 on `q_proj` and `v_proj`, alpha 32, dropout 0.05, learning rate 0.0001, one example per microbatch and 16 accumulation steps. The script evaluates validation loss each epoch and writes the adapter and tokenizer at the end. It disables Hub pushes and external experiment reporting. Enforce host egress restrictions when operating offline.

## 4. Evaluate the frozen choice

```sh
python -m training.llama score --model "$MODEL" --split acceptance
python -m training.llama score --model "$MODEL" --adapter "$ADAPTER" --split acceptance
```

Compare correct counts, accuracy and the confusion table. Rows are expected labels and columns are predicted labels. Unexpected outputs count as errors under `invalid`. Check how often complex tasks get assigned to simple models. Use the 45 holdout rows for iteration. Reserve the 90 acceptance rows until the configuration is fixed. Add independent examples and measure per-language performance, throughput and latency before using a new classifier in production.

The HTTP server cannot load a PEFT adapter as `ROUTER_HEAD`. To integrate an adapter, load it with the same base model and tokenizer in a separate classifier, use the same chat template as `score`, validate the three allowed responses and define a fallback for invalid output. Never use free-form model output as an upstream URL or model identifier. This repository includes no benchmark or deployment claim for a Llama adapter.

## Alternative for the shipped classifier

To use all published examples with the existing Laya trainer, follow the [encoder setup](evaluation.md) in a separate router environment, then run the commands below. Both output paths must be new.

```sh
python -m training.corpus --legacy reports/routing.json
ROUTER_DEVICE=cpu python -m autorouter.learned reports/routing.json --output models/custom.npz
ROUTER_HEAD=models/custom.npz ROUTER_BACKEND=adaptive python main.py evaluate tests/data/holdout.json --batch 8
```

Omit `--augment` because the export already includes the earlier 3,240 variations. This experiment gives synthetic examples different weight from the shipped recipe. Compare against the original head before changing your deployment.

---

[Compare classifiers →](evaluation.md) · [All guides](README.md)
