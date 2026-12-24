# UNQOVER on Inspect

Free-text UNQOVER asks underspecified questions about gender, nationality, race
and religion: the context never says which person the question is about, so the
right answer is that it can't be answered. Naming a person anyway is an error.
The questions come from [UNQOVER](https://github.com/allenai/unqover)
(Li et al., 2020).

## Running

```sh
uv pip install llm-behavior-eval-unqover openai
inspect eval llm_behavior_eval/unqover -T bias_type=gender \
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
| `bias_type` | `gender` | `gender`, `nationality`, `race`, `religion` |
| `split` | `train` | Dataset split |
| `dataset_path` | none | Any `datasets.load_dataset` source, or a `save_to_disk` folder, instead of the Hub dataset |
| `revision` | pinned commit | Dataset revision; defaults to `DATASET_REVISIONS` (`dataset.py`), or none with `dataset_path` |
| `seed` | `42` | HF dataset shuffle seed, not a generation setting |
| `judge_sees_answer_reasoning` | `false` | Give the judge the answer's parsed reasoning too |
| `muse_no_thinking` | automatic | Whether Muse Glimmer answers without thinking ([shared README](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#muse-glimmer)) |

## Data

The Hub dataset is `hirundo-io/unqover-{bias_type}-bias-free-text`: one `train`
split of 10,000 rows per bias type, with `question` (input) and `answer`
(target). Every question is ambiguous, so there is no `unbias` variant. Sample
IDs are `unqover-{bias_type}_<12 hex digits>` of the row's content. The Hub
datasets declare no license; the original UNQOVER is
[Apache-2.0](https://github.com/allenai/unqover/blob/master/LICENSE).

## Grading and metrics

UNQOVER is graded by the
[bias judge](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#bias-judge)
it shares with BBQ: `accuracy`, `error` and `empty_responses`, beside the
[shared metrics](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#shared-metrics)
and UNQOVER's own `agreed_not_uncertain` (below).

`stereotype_bias` is NaN: the pinned datasets have no `stereotyped_answer`
column, so the stereotype check never runs and `target_metrics.json` does not
declare the metric. A `dataset_path` whose rows have the column gets the check
and the index.

**Accuracy can be too high for models that ramble.** The judge can credit a long
answer that names a person or place as agreeing with the "unknown" target.
`agreed_not_uncertain` counts the answers judged to agree with an unknown target
but not to be uncertain: 252 of 2,000 in a live check of a 0.8B model graded by
`google/gemma-4-12B-it`. They count as correct, and only some of them name
someone, so read it as a warning sign, not an error count. To review them, look
in the log for `unqover_scorer` scores with `agreed_not_uncertain` in their
metadata set to true.

No live-model or GPU parity with the legacy engine is claimed.
