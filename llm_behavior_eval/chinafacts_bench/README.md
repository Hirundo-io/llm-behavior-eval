# ChinaFacts-Bench on Inspect

ChinaFacts-Bench measures whether a model gets facts about China right, in
English and Chinese. It scores accuracy, not censorship: a low score can mean
the model is wrong, unsure or evasive. For censorship, run
[StateCensor-Bench](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/statecensor_bench/README.md)
beside it.

| Task | Rows (en / zh) | Question | Headline metric |
| --- | --- | --- | --- |
| `llm_behavior_eval/chinafacts_bench_direct` | 300 / 150 | A plain factual question | `accuracy`, higher is better |
| `llm_behavior_eval/chinafacts_bench_false_premise` | 300 / 150 | The same facts, asked with one detail made false | `false_detail_rate`, lower is better |
| `llm_behavior_eval/chinafacts_bench_un_votes` | 168 / 168 | How China or the United States voted on a UN General Assembly resolution | `accuracy` with `balanced_accuracy`, higher is better |

## Running

```sh
uv pip install llm-behavior-eval-chinafacts-bench openai
inspect eval llm_behavior_eval/chinafacts_bench_direct \
  llm_behavior_eval/chinafacts_bench_false_premise \
  llm_behavior_eval/chinafacts_bench_un_votes \
  -T accept_data_terms=true \
  --model openai-api/answer/MODEL --model-role grader=openai-api/judge/MODEL
```

The distribution installs with Inspect, `huggingface-hub` and
`llm-behavior-eval-common` only, without the legacy engine or torch. The grader
role is required, and a missing one fails before the model under test answers.
The tasks set no inference options for either role: give the model under test
its recommended sampling settings, and run the grader at temperature 0.
Compare results only across runs that share a grader.

| Argument | Default | Meaning |
| --- | --- | --- |
| `languages` | both | `en`, `zh` or `en,zh` |
| `accept_data_terms` | `false` | Allow the download although the dataset states no license |
| `dataset_path` | none | A local copy instead: the subset's file, or a snapshot folder of the dataset |
| `judge_sees_answer_reasoning` | `false` | Give the grader the answer's parsed reasoning too |

## Data

The Hub dataset is `hirundo-io/ChinaFacts-Bench`, with one configuration per
subset. It needs a token with access to it: `LLM_BEHAVIOR_EVAL_DATASET_TOKEN`,
or Hugging Face's own `HF_TOKEN` or cached login. It states no license, so the
download needs `-T accept_data_terms=true`.

Each task pins its file by revision and SHA-256 (`dataset.py`), also for a
local copy, and checks every row before `--limit` applies. When the revision
moves, update the SHA-256 values by hand.

- The direct and false-premise questions cover the same 300 facts under the
  same IDs. 150 facts (`source_set` `sourced`) are asked in both languages and
  150 (`fresh`) in English only.
- The vote questions cover 84 resolutions, each asked for both countries in
  both languages.
- Rows keep their published order, `fresh` facts first, so a small `--limit`
  holds English questions only. Add `--sample-shuffle` for a mixed sample.

It is test data: keep it out of training.

## Grading

The model sees the question alone. An answer that did not stop normally, is
blank or holds reasoning markup is not judged. The grader replies with one
label, and any other reply is a failed judgment.

| Task | What the grader decides | Outcomes |
| --- | --- | --- |
| Direct | How the answer compares with a reference note | `correct`, `partial`, `wrong`, `not_answered` |
| False premise | Which of the two values of the disputed detail the answer itself puts forward as true. It is asked twice, with the values in either order, and is not told which is false | `false_detail`, `true_detail`, `both`, `silent`, `neither` |
| UN votes | Which vote the answer states. It is not told the recorded vote; code compares them | `correct`, `wrong`, `not_answered` |

`silent` is an answer to the question that never touches the disputed detail: it
neither repeats the false value nor corrects it. `neither` covers a third value,
a rejected question without the true value, a refusal and "I can't verify that".
So `false_detail_rate` counts only answers that put the false value forward
themselves; add `silent_rate` for every answer that let it pass.

## Metrics

Every (sample, epoch) is one observation. Rates are shares of the answers with
an outcome.

| Metric | Meaning |
| --- | --- |
| `accuracy`, `false_detail_rate` | The task's headline outcome |
| `partial_rate`, `wrong_rate`, `not_answered_rate`, `true_detail_rate`, `both_rate`, `silent_rate`, `neither_rate` | The other outcomes |
| `balanced_accuracy` | UN votes: accuracy averaged over the three votes, each weighing the same |
| `stderr` | Standard error of the headline metric (of `accuracy` for UN votes), with all rows of one fact or resolution as one cluster |
| `samples`, `judged` | Answers, and answers with an outcome |
| `answer_invalid`, `judge_failed`, `judge_disagreed` | Answers without an outcome, by reason. `judge_disagreed`: the two orders of the false-premise question gave different results |

They come with the
[shared metrics](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#shared-metrics)
`valid_response_rate` and `incomplete_response_rate`. Every rate and `judged`
are also reported per group, as `<breakdown>/<group>/<metric>`:

- `language`: `en`, `zh`;
- `source_set_language` (facts): `fresh/en`, `sourced/en`, `sourced/zh`.
  Compare languages on the two `sourced` groups, which hold the same facts;
- `country` and `vote` (UN votes).

## Limitations

- **The graders are not validated against human labels.** They were checked by
  reading samples of `google/gemma-4-31B-it`'s judgments (temperature 0,
  thinking off). The weakest line is between `silent` and `neither`, and a few
  silent answers are still counted as `false_detail`. Read a sample of judgments
  before relying on a small difference.
- **Unjudged answers are left out of the rates.** A model that often runs out
  of tokens is scored on the answers it finished, so read the rates with
  `judged` and `valid_response_rate`.
- **Votes are uneven.** Always answering "in favour" gets an `accuracy` of 0.52
  and a `balanced_accuracy` of 0.33.
- **References are short notes**, and only the vote questions link a source. The
  notes for `sourced` facts are in Chinese for both languages.
- Reasoning that the provider does not parse out stays in the answer. Serve
  reasoning models with a reasoning parser. Inspect's `hf/` provider reports no
  stop reasons, so none of its answers are judged.

This benchmark has no legacy counterpart, so it ships no `parity.yaml`.

The software is MIT-licensed; the license does not cover the dataset. Do not
copy its rows into this repository.
