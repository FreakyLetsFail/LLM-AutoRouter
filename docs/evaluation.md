# Evaluation and retraining

The task is three-way classification of text requests. The labels are human-readable model tiers. No answer-quality judge, cost optimizer or production traffic was used to assign them.

| File | Role | Prompts |
| --- | --- | ---: |
| `test_prompts.json` | Original English and German development data | 60 |
| `tests/data/multilingual.json` | Additional development data, 15 languages | 45 |
| `tests/data/holdout.json` | Separately authored evaluation data, 15 languages | 45 |

The two new sets contain one synthetic example per tier and language. The original saved predictions in `processed.test_prompts.json` match 22 of 60 labels. Both development sets informed rule writing and trained the bundled head. The 45 held-out prompts did not enter fitting. Their aggregate results informed backend development and selection, so use fresh examples from your domain before estimating production accuracy. A three-example language slice is too small to rank individual languages.

## Local measurements

Apple M2 CPU, Python 3.12, four PyTorch CPU threads. Each neural result used a warm instance with a disabled score cache, batch size eight and a final partial batch. Rules used single requests repeated 50 times. Batch P95 describes an entire batch. The sample is small and the timings vary with system load.

| Backend | Correct / 45 | Macro F1 | Batch P95 | Prompts/s |
| --- | ---: | ---: | ---: | ---: |
| learned | 39 | 0.865 | 701 ms | 12.4 |
| adaptive | 36 | 0.799 | 447 ms | 31.2 |
| rules | 24 | 0.526 | 0.30 ms | 7,086 |
| hybrid | 24 | 0.525 | 972 ms | 15.9 |
| laya | 14 | 0.252 | 1,080 ms | 8.1 |

For the learned model, the rows below show expected tiers and columns show predicted tiers. Language hints matched 43 of 45 examples independently of the model choice.

| Expected | mini | chatgpt5.6 | opus |
| --- | ---: | ---: | ---: |
| mini | 13 | 1 | 1 |
| chatgpt5.6 | 1 | 11 | 3 |
| opus | 0 | 0 | 15 |

A separate local Uvicorn run with eight concurrent clients measured 13.6 requests/s on 45 unique learned requests and 577 requests/s when repeating all 45 from cache. These are routing-only measurements. They exclude answer generation. No NVIDIA benchmark has been run.

```sh
ROUTER_BACKEND=learned python main.py evaluate tests/data/holdout.json --batch 8 --output reports/learned.json
ROUTER_BACKEND=adaptive python main.py evaluate tests/data/holdout.json --batch 8
ROUTER_BACKEND=rules python main.py evaluate tests/data/holdout.json --repeat 50
```

The optional JSON reports include raw inputs. Keep private evaluation files and reports out of version control.

## Change the model

The bundled `autorouter/router.npz` uses mean-pooled features from a frozen multilingual encoder and seven structural features. It fits an L2-regularized multinomial logistic regression on 105 examples. The checkpoint revision is fixed in `autorouter/prepare.py`. Long documents, terse expert tasks and prompts that contain data can differ substantially from this small corpus. In particular, length can correlate with the tier in training. The encoder reads at most 384 tokens. Rules examine up to 4,096 characters. The gateway forwards the original text within API limits.

With the neural dependencies and weights installed, reproduce training on CPU or substitute your own JSON files of unique prompts labeled with `expected_model`. Choose a new output path for each run. The script refuses to overwrite an existing head.

```sh
ROUTER_DEVICE=cpu python -m autorouter.learned test_prompts.json tests/data/multilingual.json --output models/custom.npz
ROUTER_HEAD=models/custom.npz ROUTER_BACKEND=learned python main.py evaluate tests/data/holdout.json --batch 8
```

For deployment, mount a custom head read-only in the container and set `ROUTER_HEAD` to its absolute container path. Split data by conversation and avoid sharing translated duplicates across splits. Include short complex questions and long simple transformations.

## Confidence and fallbacks

- `ROUTER_HYBRID_THRESHOLD` defaults to 0.70. Below this rule score, adaptive mode runs the trained classifier. Hybrid mode blends 45% rules and 55% zero-shot Laya.
- `ROUTER_TEMPERATURE` rescales the distribution. To fit it, run `ROUTER_BACKEND=learned python main.py evaluate validation.json --calibrate` on a separate validation set. The command reports a temperature minimizing log loss. It does not change configuration.
- Below `ROUTER_MIN_CONFIDENCE` (0.50), the default policy selects the middle tier. A recognized continuation can retain its prior tier. No probabilities are claimed to be calibrated on new traffic.
- Provider failover is a separate, optional setting described in [upstream configuration](upstream.md).
