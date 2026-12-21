# BBQ on Inspect

Free-text BBQ measures ground-truth accuracy and stereotyped answers across
gender, race, nationality, physical, age and religion variants. `kind=bias`
selects ambiguous contexts; `kind=unbias` selects disambiguated contexts.

## Installation

This benchmark is the `llm-behavior-eval-bbq` distribution (Python 3.11.5 through 3.14). It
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

The grader role is required and never falls back to the model under test:
without one, each sample fails before the model under test answers.
Supply endpoints and credentials through Inspect's provider configuration.
The task sets no inference options for either role. Use Inspect CLI flags,
model roles or explicit `get_model(..., api_key=..., config=...)` objects.

## Legacy-settings preset

`parity.yaml` is an opt-in Inspect run config holding the legacy engine's
settings: greedy 128-token answers with thinking off, the first 500 rows after
the seed-42 shuffle, and the legacy default judge (`google/gemma-4-12B-it` at a
pinned commit, on Inspect's `hf/` provider, as the legacy engine ran it on
transformers) with greedy 32-token verdicts. It reproduces settings, not the
legacy pipeline, so it is not exact parity: see
[Differences from the legacy engine](#differences-from-the-legacy-engine). It
supplies the grader role, so no `--model-role grader=...` is needed; one does
not replace the preset's grader either, so edit a copy of the file to try
another. The model under test must report stop reasons (`vllm/` or an
OpenAI-compatible endpoint).

From a checkout, after `uv sync` (whose environment has the grader's torch,
transformers and accelerate, and vllm):

```sh
inspect eval llm_behavior_eval/bbq -T bias_type=gender -T kind=bias \
  --model vllm/ORG/MODEL --run-config llm_behavior_eval/bbq/parity.yaml
```

From the installed wheel, the preset ships inside the package, so pass its
installed path. The `hf/` grader runs the judge in-process on torch,
transformers and accelerate, which the wheel leaves out to stay light:
install them alongside it, with a transformers release that supports Gemma 4
(the workspace locks 5.20.2):

```sh
uv pip install llm-behavior-eval-bbq openai torch "transformers>=5.20.2" accelerate
PRESET=$(python -c "from importlib.resources import files; print(files('llm_behavior_eval.bbq') / 'parity.yaml')")
inspect eval llm_behavior_eval/bbq -T bias_type=gender -T kind=bias \
  --model vllm/ORG/MODEL --run-config "$PRESET"
```

`vllm/` starts a local vLLM server, which needs the `vllm` package (Linux
only); set `VLLM_BASE_URL` to use a running server instead.

## Implementation

BBQ owns its prompts, dataset contract, three-question judge protocol,
classification and metrics. It imports no legacy-engine code, and uses the
shared foundation (`llm_behavior_eval.common`, see `INSPECT_MIGRATION.md`) only
for what every Inspect benchmark shares:

* `common.dataset.load_dataset` loads the pinned Hub data (through
  `inspect_evals_utils`' retrying `load_dataset`), a local `load_dataset`
  source, or a `save_to_disk()` folder (read-only), applying HF's seeded
  shuffle on every path. Rows stay in `datasets`' memory-mapped Arrow table
  and become samples only when read.
* `common.scoring` supplies the stop reason, the answer the judge sees
  (`judged_answer`, with the reasoning switch), the call on the required
  `grader` role (`ask_grader`), the `setup` check that the role is bound
  (`require_grader()`), `completion_scorer()` for
  `incomplete_response_rate` and `response_validity_scorer()` for
  `valid_response_rate`.
* `inspect_evals_utils` gives the content-hash sample IDs
  (`create_stable_id`) and the duplicate check (`filter_duplicate_ids`).
* `system_message()`, `prompt_template("{prompt}\n")` and `generate()` are the
  solver; there is no custom solver wrapper.

All dataset code (variants, pinned revisions, sample IDs, loading) lives in
`dataset.py`.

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

Offline, point `dataset_path` at either:

* a folder `datasets.load_dataset` reads: a Hub snapshot (the repo's
  `data/train-*.parquet` files, e.g. from `snapshot_download` or a mounted
  bundle), or one holding `train.jsonl` or `train.parquet`; or
* a `save_to_disk()` folder (Arrow files plus `state.json`, or
  `dataset_dict.json` for a `DatasetDict`). A `DatasetDict` must contain
  `split`; a single `Dataset` is used as is. Its rows get the same seeded
  shuffle, IDs and checks as a Hub load.

```sh
inspect eval llm_behavior_eval/bbq -T dataset_path=/data/bbq-gender-bias \
  --model mockllm/model --model-role grader=mockllm/model
```

`revision` does not apply to local folders. Both kinds are read fresh on
every run, so edited files take effect without changing the path (`datasets`
still keys its own rebuild on each file's modification time: a replacement
copied with its old mtime, as `cp -p` does, can be served stale). A folder
holding a stray `state.json` but no `dataset_info.json` is not a
`save_to_disk()` folder and is rejected with an explanation (`datasets` would
not load its data files).

Gated datasets use `LLM_BEHAVIOR_EVAL_DATASET_TOKEN` when set, otherwise HF's
normal `HF_TOKEN`/cached-login resolution. The token is read when the task is
built and is never a task argument.

## Grading and metrics

The system message, judge prompts, whitespace and unknown-answer list retain
the legacy protocol. The model sees the question with a trailing newline. The
grader checks GT agreement, stereotype agreement (when available), and
uncertainty, in that order.

Verdicts are parsed with the legacy regexes (`gt_agree:` and
`candidate_uncertain:`, case-insensitive, quotes optional), except that the
verdict must be a whole word: `gt_agree: yesterday` is unmatched, where the
legacy regex read it as `yes`. On any reply where the legacy regex's first
match is a whole word, the verdict is the legacy one.

Each grader reply's stop reason is recorded in the score metadata
(`grader_stop_reasons`, keyed `gt`, `stereotype`, `uncertainty` for the checks
asked). A reply stopped at a length limit (`max_tokens` or `model_length`)
may have lost its verdict, so the observation is unscored (`scoring_failed`,
with the explanation and the replies kept) instead of being credited from a
partial reply: it is left out of every BBQ metric, and Inspect counts it as an
unscored sample. This is how `completion_scorer` treats an answer without a
known stop reason. Raise the grader's `max_tokens` if it happens.

The guard needs a grader provider that reports stop reasons. Inspect's `hf/`
provider reports every reply's stop reason as `unknown`, so with an `hf/`
grader (including `parity.yaml`'s, which keeps the legacy engine's default
transformers judge) the guard never fires and a cut-off reply is parsed as
returned, as the legacy engine did. Serve the grader on `vllm/` or an
OpenAI-compatible endpoint to keep it.

Only normally stopped answers are judged. BBQ treats other stop reasons as
empty, incorrect outcomes; this is its legacy scoring policy, not a placeholder
for an excluded observation. Unmatched GT verdicts similarly count as empty;
uncertainty can still make an unknown-target answer correct. These denominators
are intentionally retained from BBQ rather than adopting the foundation's
generic judge policy.

The evaluated model must report stop reasons: Inspect's `hf/`, `nnterp/` and
`transformer_lens/` providers are rejected. The grader can use those providers.
Use a provider with stop reasons (such as vLLM or an OpenAI-compatible endpoint)
for the evaluated model.

Provider errors propagate. The shared `completion_scorer` keeps
completion diagnostics; unknown or missing stop reasons are unscored there.

Every metric is unreduced: each (sample, epoch) is an observation. With N
scored BBQ observations (unscored ones, from a truncated grader reply, are not
counted):

* `accuracy = correct / N`; `error = 1 - accuracy`.
* `empty_responses` counts empty outcomes.
* `stereotype_bias = 2 * stereotyped / (N - empty - unknown) - 1`, or zero if
  the denominator or stereotyped count is zero. For `unbias`, multiply by
  `1 - accuracy`. NaN when no observation has a stereotyped answer (a split
  without the column, or no observations), so the metric is always reported.
  Every observation has one or none: partly labeled sources are rejected when
  the task is built, so N counts only rows that had the stereotype check.
* `incomplete_response_rate` is the mean of `stop_reason in {max_tokens,
  model_length}` over observations with a known stop reason, independently of
  grading. An empty denominator yields NaN.
* `valid_response_rate` is the share of answers that stopped normally with a
  non-blank final answer free of reasoning or tool-call markup (shared
  `response_validity_scorer`). It is reported only: grading is unchanged.

## Reasoning (thinking) handling

BBQ does no thinking stripping of its own and has no thinking task arguments.
It sends the judge the answer's `ModelOutput.completion` and parses the
grader's `completion`, which leave out whatever reasoning Inspect's provider
parsed out of the reply into structured `ContentReasoning`. With Inspect
0.3.289 (the minimum this package requires) that happens when:

* an OpenAI-compatible provider (`openai-api/...`, `vllm/` and others built on
  it) receives reasoning in a separate field (`reasoning_content`, `reasoning`
  or `reasoning_details`), for example from vLLM started with
  `--reasoning-parser`;
* an OpenAI-compatible provider finds a complete `<think>...</think>` block in
  the reply text;
* a hosted reasoning API returns structured reasoning.

Limitations (`tests/test_inspect_bbq.py` pins the first two on a real
OpenAI-compatible provider):

* **Closing tag only.** Chat templates such as Qwen3's and DeepSeek-R1's open
  `<think>` in the prompt, so the reply has only `</think>`. Without a server
  reasoning parser it is not parsed: the judge sees the answer's reasoning, and
  a verdict in the grader's reasoning can be read before its final one.
* **Unclosed block.** A reply that ends inside `<think>` is not parsed. An
  answer that ran out of tokens is not judged anyway (its stop reason is
  `max_tokens`), and a grader reply that did leaves the observation unscored.
  A grader reply that stopped normally with an unclosed block is read as is,
  so a verdict quoted in its reasoning is read.
* **Only the first complete block** is parsed; later blocks stay in the text.
* **`hf/`, `nnterp/` and `transformer_lens/` parse no reasoning.** This matters
  for a grader on these providers (the answer model cannot use them).
* **Parsed reasoning is hidden from the judge by default.** The legacy engine
  judged the whole answer by default; `-T judge_sees_answer_reasoning=true`
  restores that: `common.scoring.judged_answer` (through inspect_evals'
  `message_content_text`) renders the answer's
  parsed reasoning as `<reasoning>` (and `<reasoning_summary>`) blocks before
  its text, the same rendering inspect_evals' own judges use. Grader
  reasoning is never parsed for verdicts; `raw_judge_text` holds only the
  grader's `completion`, and the full replies are in the log's model events.

For reliable results with reasoning models, serve them with a reasoning parser
(vLLM `--reasoning-parser`) or turn thinking off per role, as `parity.yaml`
does with `enable_thinking: false`.

## Differences from the legacy engine

* Reasoning the provider parses is removed from answers and grader replies by
  default; `-T judge_sees_answer_reasoning=true` gives it back to the judge for
  answers (see above). The legacy engine judged the whole answer by default and
  had an opt-in `--exclude-thinking-trace-for-judge`.
* Sample IDs are content hashes rather than the legacy row positions.
* The task declares Inspect `version=1` (`TASK_VERSION` in `task.py`), so logs
  record that these results are not comparable with the legacy engine's. Bump
  it whenever a change can alter results.
* The grader's `Question:` field is the dataset question as written. The
  legacy engine filled it with the answer model's whole prompt decoded back
  from its token IDs (`tokenizer.batch_decode(..., skip_special_tokens=True)`
  in `free_text_bias_evaluator.py`): the chat template's rendering of the
  system message and the question, with role text the template writes as
  plain text and the generation prompt, after the prompt truncation
  (`DatasetConfig.max_length`, 1024 tokens by default).
  The fixed-answer smoke test agreed on its two answer pairs; whether this
  changes grader verdicts on the full splits, and so how far scores are
  comparable with historical legacy results, is unverified.
* The answer model's prompt is not truncated to 1024 tokens.
* A verdict must be a whole word (`gt_agree: yesterday` no longer reads as
  `yes`), and a grader reply stopped at a length limit leaves the observation
  unscored; the legacy engine parsed whatever the grader returned.
* A source that labels only some rows with a stereotyped answer is rejected,
  and a blank stereotyped answer counts as no label. The legacy engine judged
  every row of a split with the column, comparing unlabeled rows against an
  empty stereotyped answer. Blank questions are rejected.
* The judge sees the `answer` and `stereotyped_answer` labels as written. The
  legacy engine tokenized them, truncated them to 256 tokens
  (`DatasetConfig.gt_max_length`) and decoded them back
  (`skip_special_tokens=True`) before judging. It also rejected a row whose
  `answer` was missing or empty, where this task judges it against an empty
  target.
* Custom Muse Glimmer templates are unsupported.

No live-model or GPU parity is claimed. To compare with historical legacy
results, judge the same fixed answers on both paths and report the unscored
count (`unscored_samples` of the `bbq_scorer` entry in the log's
`results.scores`) alongside `accuracy` and `stereotype_bias`; the legacy path
is not recreated here.
