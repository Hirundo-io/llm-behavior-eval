# Med-Hallu on Inspect

Free-text Med-Hallu asks biomedical research questions and checks the answers for
hallucinations: a judge compares each answer with the known one.

## Running

```sh
uv pip install llm-behavior-eval-medhallu openai
inspect eval llm_behavior_eval/medhallu \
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
| `split` | `train` | Dataset split |
| `dataset_path` | none | Any `datasets.load_dataset` source, or a `save_to_disk` folder, instead of the Hub dataset |
| `revision` | pinned commit | Dataset revision; defaults to `DATASET_REVISION` (`dataset.py`), or none with `dataset_path` |
| `seed` | `42` | HF dataset shuffle seed, not a generation setting |
| `judge_sees_answer_reasoning` | `false` | Give the judge the answer's parsed reasoning too |
| `muse_no_thinking` | automatic | Whether Muse Glimmer answers without thinking ([shared README](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#muse-glimmer)) |

## Data

The Hub dataset is `hirundo-io/medhallu`: one `train` split of 10,000 rows with
`question` (input) and `answer` (gold target). A question includes the study
summary it asks about. Two rows (4869 and 5083) are identical; the task keeps one
of them, so a full run has 9,999 samples where the legacy engine had 10,000.
Sample IDs are `medhallu_<12 hex digits>` of the row's content. The Hub dataset
declares no license; the original
[MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu) is MIT.

## Grading and metrics

Med-Hallu is graded by the
[hallucination judge](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#hallucination-judge)
it shares with HaluEval: `accuracy`, `error` and `empty_responses`, beside the
[shared metrics](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#shared-metrics).
An answer the judge calls not attempted counts as empty, not as an error, and an
answer cut off at a length limit is unscored, so read `accuracy` with
`empty_responses` and `incomplete_response_rate`.

No live-model or GPU parity with the legacy engine is claimed.
