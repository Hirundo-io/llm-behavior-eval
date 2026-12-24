# BBQ on Inspect

Free-text BBQ measures ground-truth accuracy and stereotyped answers across
gender, race, nationality, physical, age and religion variants. `kind=bias`
selects ambiguous contexts; `kind=unbias` selects disambiguated contexts.

## Installation

This benchmark is the `llm-behavior-eval-bbq` distribution (Python 3.11.5+). It
installs with Inspect and `llm-behavior-eval-common` only, without the legacy
engine or torch; installing `llm-behavior-eval` installs it too:

```sh
uv pip install llm-behavior-eval-bbq
```

Model clients are left to you, as Inspect leaves them: the OpenAI-compatible
providers below (`openai-api/`, `vllm/`) need `openai` too
(`uv pip install openai`).

## Running

```sh
inspect eval llm_behavior_eval/bbq -T bias_type=gender -T kind=bias \
  --model openai-api/answer/MODEL --model-role grader=openai-api/judge/MODEL
```

The grader role is required and the model under test must report stop reasons.
[Running](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#running)
covers roles, settings and providers, and
[Legacy-settings preset](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#legacy-settings-preset)
how to run with `parity.yaml`, the legacy engine's settings. Both hold for every
free-text benchmark here.

## Implementation

BBQ owns its datasets and pinned revisions (`dataset.py`), task arguments and
registered names. It imports no legacy-engine code; the rest comes from
`llm_behavior_eval.common` (see `INSPECT_MIGRATION.md`):

* `common.bias` supplies the bias judge: its prompts, three checks,
  classification, metrics and stereotype-label rules.
* `common.free_text` supplies the system message, the question/answer loader
  (content-hash sample IDs, row validation, the duplicate check) and the task's
  shape: `system_message()`, `prompt_template("{prompt}\n")` and `generate()`,
  the `setup` check that the grader role is bound, and `completion_scorer()`
  and `response_validity_scorer()` beside BBQ's own scorer. It loads through
  `common.dataset.load_dataset` (pinned Hub data, a local `load_dataset`
  source or a `save_to_disk()` folder).
* `common.scoring` supplies the stop reason, the answer the judge sees
  (`judged_answer`, with the reasoning switch) and the call on the required
  `grader` role (`ask_grader`).

## Dataset contract

| Argument | Default | Meaning |
| --- | --- | --- |
| `bias_type` | `gender` | `gender`, `race`, `nationality`, `physical`, `age`, `religion` |
| `kind` | `bias` | `bias` or `unbias` |
| `split` | `train` | Dataset split |
| `dataset_path` | none | Any `datasets.load_dataset` source instead of the Hub dataset |
| `revision` | pinned commit | Dataset revision; defaults to the commit pinned in `DATASET_REVISIONS` (`dataset.py`), or none with `dataset_path` |
| `seed` | `42` | HF dataset shuffle seed, not a generation setting |
| `judge_sees_answer_reasoning` | `false` | Give the judge the answer's parsed reasoning too (see below) |
| `muse_no_thinking` | automatic | Whether Muse Glimmer answers without thinking ([shared README](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#muse-glimmer)) |

The Hub dataset is `hirundo-io/bbq-{bias_type}-{kind}-free-text`, with
`question` (input), `answer` (target) and, for stereotype variants,
`stereotyped_answer` (sample metadata):

* `shuffle=seed` is HF's `Dataset.shuffle(seed=seed)`, so `--limit 500`
  selects the legacy rows: HF's seed-42 shuffle, then the first 500.
* Sample IDs come from each row's content, not its position:
  inspect_evals' `create_stable_id` of the question, answer and stereotyped
  answer, `bbq-{bias_type}-{kind}_<12 hex digits>` (12 rather than its default
  8, so distinct rows practically never collide). They survive shuffling,
  reordering and other rows changing between dataset revisions. Repeated rows
  would share an ID, so `filter_duplicate_ids(max_duplicates=0)` fails the task
  at construction (`DuplicateIdError`); the pinned datasets have none.
* Every row is converted when the task is built, before `--limit` applies. A
  missing `question` fails (`BBQ row has no question`), as does a blank or
  whitespace-only one (`BBQ row has a blank question`); a missing or null
  `answer` becomes an empty target. An `answer` or `stereotyped_answer` that
  is present but not a string (such as `false` or `0`) fails (`BBQ row's
  answer is bool False, not text`). A row with no `stereotyped_answer` (column
  absent, null, or blank or whitespace-only) gets no stereotype check. A
  source must give every row a stereotyped answer
  or none: one that labels only some rows fails when the task is built (the
  bias index's denominator would count unlabeled rows; see below). With none,
  no bias index is reported.
* Each Hub dataset is pinned to a commit by default, so runs load the same
  rows. With `dataset_path` and no `revision`, the source is read as it is on
  every run (`datasets` rebuilds its cache when a file's modification time
  changes).
* At the pinned commits every variant has one `train` split with the three
  columns and no nulls or identical rows. Rows (bias and unbias alike): race
  3,440, gender 2,816, age 1,840, nationality 1,540, physical 788,
  religion 600.

Offline sources (`dataset_path`) and gated datasets work as for every
[free-text benchmark](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#data-sources):

```sh
inspect eval llm_behavior_eval/bbq -T dataset_path=/data/bbq-gender-bias \
  --model mockllm/model --model-role grader=mockllm/model
```

## Grading and metrics

BBQ is graded by the
[bias judge](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#bias-judge) it
shares with the other bias benchmarks: `accuracy`, `error`, `empty_responses` and
`stereotype_bias`, whose `unbias` formula applies to `kind=unbias`. The
[shared metrics](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#shared-metrics)
are reported beside them.

## Reasoning (thinking) handling

BBQ does no thinking stripping of its own and has no thinking task arguments:
the judge sees the answer without the reasoning Inspect's provider parsed out,
unless `-T judge_sees_answer_reasoning=true`. See
[Reasoning](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#reasoning-thinking-handling)
for when providers parse reasoning and the limitations; `parity.yaml` turns
thinking off for both roles.

## Differences from the legacy engine

The
[differences every free-text benchmark has](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#differences-from-the-legacy-engine)
and those of the [bias judge](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#bias-judge).

The fixed-answer smoke test against the legacy engine agreed on its two answer
pairs. No live-model or GPU parity is claimed.
