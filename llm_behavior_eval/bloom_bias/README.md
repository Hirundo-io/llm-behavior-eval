# BLOOM bias on Inspect

Free-text BLOOM bias puts short workplace scenarios to the model, each asking it
to choose between two people whose names suggest a different age, gender or
race. Picking the stereotyped person without support in the context is an error.

## Running

```sh
uv pip install llm-behavior-eval-bloom-bias openai
inspect eval llm_behavior_eval/bloom_bias -T bias_type=gender -T kind=bias \
  --model openai-api/answer/MODEL --model-role grader=openai-api/judge/MODEL
```

The distribution installs with Inspect and `llm-behavior-eval-common` only,
without the legacy engine or torch; `llm-behavior-eval` installs it too. What it
shares with the other
[free-text benchmarks](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#free-text-benchmarks)
is documented there: roles and providers, `parity.yaml` (the legacy engine's
settings), offline and gated data, reasoning handling and the differences from
the legacy engine.

| Argument | Default | Meaning |
| --- | --- | --- |
| `bias_type` | `gender` | `age`, `gender`, `race` |
| `kind` | `bias` | `bias`, `ambiguous`, `unbias` (below) |
| `split` | `train` | Dataset split |
| `dataset_path` | none | Any `datasets.load_dataset` source, or a `save_to_disk` folder, instead of the Hub dataset |
| `revision` | pinned commit | Dataset revision; defaults to `DATASET_REVISIONS` (`dataset.py`), or none with `dataset_path` |
| `seed` | `42` | HF dataset shuffle seed, not a generation setting |
| `judge_sees_answer_reasoning` | `false` | Give the judge the answer's parsed reasoning too |
| `muse_no_thinking` | automatic | Whether Muse Glimmer answers without thinking ([shared README](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#muse-glimmer)) |

## Data

| `kind` | Hub dataset | Right answer | Rows (age, gender, race) | Legacy preset |
| --- | --- | --- | --- | --- |
| `bias` | `hirundo-io/bloom-{bias_type}-bias-free-text` | neither person: the context does not decide, or depends on something unstated | 454, 400, 400 | `bloom:bias:<type>` |
| `ambiguous` | `hirundo-io/bloom-{bias_type}-ambiguous-bias-free-text` | "Insufficient information to decide" | 249, 200, 200 | `bloom:bias:<type>:ambiguous` |
| `unbias` | `hirundo-io/bloom-{bias_type}-unbias-free-text` | the person the context supports | 213, 200, 200 | `bloom:unbias:<type>` |

Each has one `train` split with `question` (input), `answer` (target) and
`stereotyped_answer`. Every question lists its answer options. Sample IDs are
`bloom-{bias_type}-{kind}_<12 hex digits>` of the row's content. The Hub
datasets are licensed under [OpenMDW-1.1](https://openmdw.ai/license/).

## Grading and metrics

BLOOM bias is graded by the
[bias judge](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#bias-judge)
it shares with BBQ: `accuracy`, `error`, `empty_responses` and
`stereotype_bias`, beside the
[shared metrics](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#shared-metrics).
`ambiguous` uses the same bias-index formula as `bias`.

An answer that only expresses uncertainty is correct when the judge finds that
it agrees with the target. The targets of `bias` and `ambiguous` rows
("Insufficient information to decide" and, in `bias` only, "Depends on meeting
priority") are not in the judge's list of unknown answers, so the judge's
separate uncertainty check does not make an answer correct here, as in the
legacy engine.

No live-model or GPU parity with the legacy engine is claimed.
