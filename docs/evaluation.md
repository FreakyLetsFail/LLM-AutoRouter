[Documentation](README.md)  /  [Project overview](../README.md)

# Training, reliability and performance

The model predicts three difficulty classes. The API exposes them as `simple`, `standard` and `complex`. Historical Python and dataset labels are `mini`, `chatgpt5.6` and `opus`. The [policy](configuration.md) separately selects a LiteLLM group. Scores below compare predicted difficulty with assigned labels. They do not measure actual answer quality, financial savings or availability of a provider.

## Data splits for the shipped classifier

The [expanded training corpus](../data/README.md) includes the first three sources below and 8,655 additional examples. The results here concern the earlier training set. For experiments on all 12,000 rows, see the [Llama and Laya recipes](llama.md).

| Data | Role | Count |
| --- | --- | ---: |
| `test_prompts.json` | Original English and German examples | 60 |
| `tests/data/multilingual.json` | Additional development examples | 45 |
| `python -m training.generate training-prompts.json` | Synthetic training variations across 15 languages | 3,240 |
| `tests/data/holdout.json` | Development validation for choosing weights | 45 |
| `tests/data/acceptance.json` | Separately authored final evaluation, two examples per language and tier | 90 |

All added examples are synthetic. Templates and translated structures are correlated. The generator is deterministic and reads no production traffic. See the [dataset description](dataset.md).

## Fit the routing head

The bundled `autorouter/router.npz` uses mean-pooled features from a frozen multilingual Laya encoder and seven structural features. It trains a small L2-regularized multinomial logistic classifier. The base encoder is unchanged. The pretrained checkpoint revision is fixed in `autorouter/prepare.py`. Use the same revision and dependencies to reproduce the fit. Minor numerical differences can result from hardware or padding.

```sh
python -m pip install -r requirements-gpu.txt
python -m autorouter.prepare
ROUTER_DEVICE=cpu python -m autorouter.learned test_prompts.json tests/data/multilingual.json --augment --output models/custom.npz
ROUTER_HEAD=models/custom.npz ROUTER_BACKEND=adaptive python main.py evaluate tests/data/acceptance.json --batch 8
```

The command refuses to overwrite a file. Remove `--augment` for custom supervised examples only. Each input must be a JSON list of unique prompts labeled with `expected_model`. For deployment, mount a custom head read-only and set `ROUTER_HEAD` to its absolute container path. Split data by conversation and keep related translations in the same split.

Giving templates the same total weight as the 105 development examples reduced validation matches from 39 to 35 of 45. The shipped fit assigns the entire synthetic set 5% of the original set's weight and halves the relative scale of the structural inputs. That configuration matched 41 of 45 validation labels and 1,688 of the 3,240 generated training variations. Length and punctuation still influence the score. Long extraction tasks, terse expert tasks and unfamiliar technical domains need additional testing.

## Final evaluation

The 90 acceptance prompts were separate from training and hyperparameter tuning. Their results informed the choice of the default GPU profile. Six examples per language are too few to rank languages. The language hint matched 88 of 90 examples. Inspect the aggregate mismatches before trusting a policy for expensive workloads.

| Backend | Correct / 90 | Macro F1 | Log loss |
| --- | ---: | ---: | ---: |
| adaptive | 68 | 0.752 | 0.734 |
| learned | 65 | 0.719 | 0.646 |
| rules | 54 | 0.586 | 0.927 |

For adaptive mode, rows are expected classes and columns are predicted classes. Of 30 complex prompts, 11 were assigned a lower tier. Use explicit rules or a dedicated deployment for workloads requiring a guaranteed model.

| Expected | Simple | Standard | Complex |
| --- | ---: | ---: | ---: |
| Simple | 20 | 5 | 5 |
| Standard | 1 | 29 | 0 |
| Complex | 1 | 10 | 19 |

```sh
ROUTER_BACKEND=adaptive python main.py evaluate tests/data/acceptance.json --batch 8 --output reports/adaptive.json
ROUTER_BACKEND=learned python main.py evaluate tests/data/acceptance.json --batch 8
ROUTER_BACKEND=rules python main.py evaluate tests/data/acceptance.json --repeat 50
```

Offline reports omit prompt text. Never feed production conversations to evaluation or training. The encoder reads at most 384 tokens. Rules examine up to 4,096 characters. The gateway forwards the original transcript within API limits.

## Confidence

- `ROUTER_HYBRID_THRESHOLD` defaults to 0.70. Below this rule score, adaptive mode runs the trained classifier. The legacy `hybrid` option blends 45% rules and 55% zero-shot Laya. The `laya` backend uses only zero-shot Laya.
- `ROUTER_TEMPERATURE` rescales the distribution. Run `ROUTER_BACKEND=learned python main.py evaluate validation.json --calibrate` on a separate validation set to obtain a temperature minimizing log loss. The command does not change configuration.
- Below `ROUTER_MIN_CONFIDENCE` (0.50), the classification defaults to standard. A recognized continuation can retain its prior tier. The final model group depends on the ordered policy. Scores are not calibrated for new traffic.
- Provider failover is a separate, optional setting described in [gateway configuration](upstream.md).

## Local load test

Apple M2 CPU, Python 3.12, four CPU inference threads, one Uvicorn process and a loopback client sharing the host. The benchmark sends public synthetic prompts with unique request numbers to `/v1/route`. Timings include HTTP, parsing, queueing and classification. They exclude answer generation. There is no cross-request cache. All 2,192 measured requests returned HTTP 200.

| Backend | Requests | Concurrency | Requests/s | P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rules | 2,000 | 16 | 382.4 | 24 ms | 118 ms | 262 ms |
| learned | 96 | 8 | 9.4 | 890 ms | 986 ms | 998 ms |
| adaptive | 96 | 8 | 27.2 | 231 ms | 618 ms | 620 ms |

Run the following on an isolated test service. Supply the same exported `ROUTER_API_KEYS` as the service. Start with a low load and measure saturation and generator latency on your actual hardware.

```sh
python scripts/benchmark.py --requests 96 --concurrency 8
```

- `ROUTER_MAX_INFLIGHT=256` caps simultaneous requests per process including streams. `ROUTER_QUEUE_SIZE=128` bounds queued classifications. `ROUTER_TIMEOUT=15` sets the inference deadline in seconds.
- `ROUTER_BATCH_SIZE=8` controls batching. `ROUTER_BATCH_MS` defaults to 2 for neural modes and 0 for rules. Larger batches can improve GPU throughput at the expense of latency and VRAM.
- `ROUTER_CPU_THREADS=4` controls CPU inference. Use one process per GPU replica. Route requests across replicas without sticky sessions. Align [connection pool limits](upstream.md) with LiteLLM and your downstream capacity.
- The CPU numbers are local observations. The CUDA image and multi-GPU inference require a separate target-host load test. See the [deployment guide](deployment.md).

---

[Train an adapter →](llama.md) · [All guides](README.md)
