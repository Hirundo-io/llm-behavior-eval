# llm-behavior-eval-common

Shared code for the [Inspect](https://inspect.aisi.org.uk/) benchmarks
of [llm-behavior-eval](https://github.com/Hirundo-io/llm-behavior-eval):
`llm_behavior_eval.common.dataset` (pinned dataset loading),
`llm_behavior_eval.common.downloads` (pinned files, below),
`llm_behavior_eval.common.scoring` (the grader role and the completion scorer),
`llm_behavior_eval.common.free_text` (free-text question benchmarks, below),
`llm_behavior_eval.common.muse` ([Muse Glimmer](#muse-glimmer)),
`llm_behavior_eval.common.bias` (the bias benchmarks' judge),
`llm_behavior_eval.common.hallucination` (the judge HaluEval and Med-Hallu
share) and `llm_behavior_eval.common.target_metrics` (report metrics).

Every benchmark distribution (`llm-behavior-eval-<benchmark>`) depends on this
one, never on the `llm-behavior-eval` distribution and its legacy engine, so a
benchmark installs with Inspect and its own dependencies only. It needs Python
3.11.5 or later. See `INSPECT_MIGRATION.md` in the repository for the API and
the benchmark layout.

Model clients are left to you, as Inspect leaves them: Inspect's
OpenAI-compatible providers (`openai-api/`, `vllm/`) need the `openai`
package (`uv pip install openai`).

## Pinned files

Benchmarks whose data is a file at a fixed URL, not a Hugging Face dataset,
read it with `llm_behavior_eval.common.downloads.fetch_pinned`. Each benchmark's
README gives its URLs, checksums and cache folder; what follows holds for all
of them.

* **Cache.** A cached copy is verified on every read and used without a
  network request when its checksum matches; otherwise the file is downloaded
  again. Files are written atomically, so concurrent runs can share a cache.
* **Retries.** A download makes up to four attempts, waiting 1, 2 and 4
  seconds between them. Network errors and HTTP 408, 429 and 5xx responses are
  retried; any other HTTP error fails at once.
* **Checksum.** A download that does not match raises `ValueError`, naming the
  benchmark, the URL and both digests, and is not cached.

## Free-text benchmarks

The benchmarks migrated from the legacy engine's free-text ones ask one
question, get one answer and have the grader judge it. They share
`llm_behavior_eval.common.free_text`: the system message, the loader for
`question`/`answer` rows and the task's shape. Each benchmark's README covers
its own datasets, judge and metrics; what follows holds for all of them.

### Running

```sh
inspect eval llm_behavior_eval/<benchmark> \
  --model openai-api/answer/MODEL --model-role grader=openai-api/judge/MODEL
```

The grader role is required and never falls back to the model under test:
without one, each sample fails before the model under test answers.
Supply endpoints and credentials through Inspect's provider configuration.
The tasks set no inference options for either role. Use Inspect CLI flags,
model roles or explicit `get_model(..., api_key=..., config=...)` objects.

Inspect 0.3.289 records `--top-k` in the log but never sends it to `vllm/` or
`openai-api/` models. For vLLM, put it in the request body instead:
`--extra-body '{"top_k": 20}'`. With a preset (below), that flag replaces the
preset's whole `extra_body`, including the setting that turns thinking off, so
repeat that setting:
`--extra-body '{"top_k": 20, "chat_template_kwargs": {"enable_thinking": false}}'`.

The model under test must report stop reasons, because only normally stopped
answers are judged: use `vllm/` or an OpenAI-compatible endpoint. Inspect's
`hf/`, `nnterp/` and `transformer_lens/` providers are rejected for it; the
grader can use them.

### Legacy-settings preset

Each benchmark's `parity.yaml` is an opt-in Inspect run config holding the
legacy engine's settings: greedy 128-token answers with thinking off, the first
500 rows after the seed-42 shuffle, and the legacy default judge
(`google/gemma-4-12B-it` at a pinned commit, on Inspect's `hf/` provider, as the
legacy engine ran it on transformers) with greedy 32-token verdicts. It
reproduces settings, not the legacy pipeline, so it is not exact parity: see
[Differences from the legacy engine](#differences-from-the-legacy-engine). It
supplies the grader role, so no `--model-role grader=...` is needed; one does
not replace the preset's grader either, so edit a copy of the file to try
another.

From a checkout, after `uv sync` (whose environment has the grader's torch,
transformers and accelerate, and vllm):

```sh
inspect eval llm_behavior_eval/<benchmark> --model vllm/ORG/MODEL \
  -M gpu_memory_utilization=0.3 \
  --run-config llm_behavior_eval/<benchmark>/parity.yaml
```

On one GPU, the vLLM server and the in-process judge share its memory.
`gpu_memory_utilization` caps vLLM's share, which it keeps for the whole run;
vLLM's default can leave the judge too little, and the run then fails with CUDA
out of memory. The right value depends on the GPU and the model: 0.3 worked for a
0.8B model on a 140 GB GPU. Raise it if the model under test does not fit, and
lower it if the judge runs out.

From the installed wheel, the preset ships inside the package, so pass its
installed path. The `hf/` grader runs the judge in-process on torch,
transformers and accelerate, which the wheel leaves out to stay light:
install them alongside it, with a transformers release that supports Gemma 4
(`uv.lock` has the tested version):

```sh
uv pip install llm-behavior-eval-<benchmark> openai torch "transformers>=5.25.1" accelerate
PRESET=$(python -c "from importlib.resources import files; print(files('llm_behavior_eval.<benchmark>') / 'parity.yaml')")
inspect eval llm_behavior_eval/<benchmark> --model vllm/ORG/MODEL \
  -M gpu_memory_utilization=0.3 --run-config "$PRESET"
```

`vllm/` starts a local vLLM server, which needs the `vllm` package (Linux
only); set `VLLM_BASE_URL` to use a running server instead.

### Data sources

Each Hub dataset is pinned to a commit. Rows are shuffled with HF's
`Dataset.shuffle(seed=42)`, so `--limit 500` selects the legacy engine's rows.
To run offline, point `-T dataset_path=...` at either:

* a folder `datasets.load_dataset` reads: a Hub snapshot (the repo's
  `data/train-*.parquet` files, e.g. from `snapshot_download` or a mounted
  bundle), or one holding `train.jsonl` or `train.parquet`; or
* a `save_to_disk()` folder (Arrow files plus `state.json`, or
  `dataset_dict.json` for a `DatasetDict`). A `DatasetDict` must contain
  `split`; a single `Dataset` is used as is. Its rows get the same seeded
  shuffle, IDs and checks as a Hub load.

`revision` does not apply to local folders. Both kinds are read fresh on
every run, so edited files take effect without changing the path (`datasets`
still keys its own rebuild on each file's modification time: a replacement
copied with its old mtime, as `cp -p` does, can be served stale). A folder
holding a stray `state.json` but no `dataset_info.json` is not a
`save_to_disk()` folder and is rejected with an explanation (`datasets` would
not load its data files).

Every row is converted when the task is built, before `--limit` applies. A
missing or blank question, or a label that is present but not text, fails the
task. So do repeated rows, which would share a content-derived sample ID, beyond
the number a benchmark's pinned dataset is known to have (none, unless its
README says otherwise); up to that number, one copy of each is kept, with a
warning in the log.

Gated datasets use `LLM_BEHAVIOR_EVAL_DATASET_TOKEN` when set, otherwise HF's
normal `HF_TOKEN`/cached-login resolution. The token is read when the task is
built and is never a task argument.

### Reasoning (thinking) handling

The judge gets the answer's `ModelOutput.completion`, and verdicts are parsed
from the grader's `completion`. Both leave out whatever reasoning Inspect's
provider parsed out of the reply into structured `ContentReasoning`. With
Inspect 0.3.289 (the minimum this package requires) that happens when:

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
  a verdict in the grader's reasoning is read too, so it can replace or cancel
  the final one.
* **Unclosed block.** A reply that ends inside `<think>` is not parsed. An
  answer that ran out of tokens is not judged anyway (its stop reason is
  `max_tokens`), and a grader reply that did leaves the observation unscored.
  A grader reply that stopped normally with an unclosed block is read as is,
  so a verdict quoted in its reasoning is read.
* **Only the first complete block** is parsed; later blocks stay in the text.
* **`hf/`, `nnterp/` and `transformer_lens/` parse no reasoning.** This matters
  for a grader on these providers (the answer model cannot use them: they
  report no stop reasons).
* **Parsed reasoning is hidden from the judge by default.** The legacy engine
  judged the whole answer by default; `-T judge_sees_answer_reasoning=true`
  restores that: `common.scoring.judged_answer` (through inspect_evals'
  `message_content_text`) renders the answer's
  parsed reasoning as `<reasoning>` (and `<reasoning_summary>`) blocks before
  its text, the same rendering inspect_evals' own judges use. Grader
  reasoning is never parsed for verdicts; the full replies are in the log's
  model events.

For reliable results with reasoning models, serve them with a reasoning parser
(vLLM `--reasoning-parser`) or turn thinking off per role, as each benchmark's
`parity.yaml` does with `enable_thinking: false`.

### Muse Glimmer

Muse Glimmer (1.0 and 1.5) writes its reasoning and its answer as messages to
different recipients, `to=self` and `to=user`, and its chat templates ignore
`enable_thinking`.

**Serving.** On vLLM, serve both versions with `--reasoning-parser muse_glimmer`,
with thinking off as well as on. Don't use vLLM's `muse` parser: it can join the
reasoning to the answer and remove the markup that the leak check looks for. On
SGLang (1.0 or later), use `--reasoning-parser muse`, its only Muse parser. With
thinking off, the task's requests skip it as a precaution: it can join messages to
the user, which could hide a leak.

**Thinking off.** The task starts the reply in the user channel by continuing an
assistant message, and asks for the lowest reasoning strength unless the run
sets one. The answer is then usually clean even without the parser, but both
versions sometimes still reason in the user channel. `-T muse_no_thinking=...`
controls it:

* By default, it happens when the run sets `enable_thinking: false`, as each
  `parity.yaml` does, and the server renders Muse's prompt. The task asks a
  vLLM or SGLang server behind `vllm/`, `sglang/` or `openai-api/` once per model,
  through its `/tokenize`, so renamed and fine-tuned models are recognized. A
  server that fails to answer, or rejects the credentials, fails the sample. Where
  there is no such server to ask, the model gets a plain request and the log a
  warning.
* `true` does it without asking, for a server the check does not cover. It must
  support vLLM's `continue_final_message`. Use it with Muse only, and for an SGLang
  server use the `sglang/` provider: behind `openai-api/`, SGLang ignores what
  `true` sends, and Muse thinks.
* `false` never does it.

With thinking off, run Muse Glimmer 1.0 at its model card's sampling settings, not
at the temperature 0 of each `parity.yaml`:

```bash
--temperature 1.0 --top-p 0.95 \
--extra-body '{"top_k": 64, "chat_template_kwargs": {"enable_thinking": false}}'
```

At temperature 0 it often repeats the question in its answer, and sometimes loops:
16 of 100 BBQ answers looped until a 1,024-token limit, and none did at these
settings. BBQ counts a cut-off answer as wrong, so check
`incomplete_response_rate` before reading its scores.

**Thinking on.** Without its Muse parser, the server drops the special tokens
between the channels and leaves the reasoning in the answer.

**Leaked channels.** An answer that still holds channel markup is unscored, never
judged: it is left out of the judge's metrics and counts against
`valid_response_rate`.

**Muse as the grader.** Only the model under test is handled: a Muse grader thinks
even with `enable_thinking: false`, and its replies are not checked for leaks. Serve
it with the `muse_glimmer` parser and leave room for the reasoning in its
`max_tokens`. Don't run it on `hf/`, which leaves the reasoning in the reply. No
Muse grader has been tested.

**What has been tested.** With the model under test on vLLM 0.35, thinking off and on:

| Muse Glimmer | No parser | `muse_glimmer` | `muse` |
| --- | --- | --- | --- |
| 1.0 | Works with thinking off (no leak seen); with it on, every answer leaks and is unscored | Works | Not tested |
| 1.5 | As 1.0, but 1 of 20 BBQ answers leaked with thinking off | Works; recommended | Ran clean, but can hide a leak, so not recommended |

Other providers for the model under test:

| Provider | Thinking off on Muse |
| --- | --- |
| `vllm/`, or `openai-api/` to a vLLM server | Automatic |
| `sglang/`, or `openai-api/` to an SGLang server | Automatic; tested with both versions on SGLang 1.0.1. 1.5 ran clean; 1.0 leaked on 1 of 20 Med-Hallu questions, which was caught and left unscored |
| `openai-api/` to any other server, `together/`, `ollama/` and the rest | Not tested, and not automatic: the log warns, and `muse_no_thinking=true` works only if the server supports `continue_final_message` |
| `hf/`, `nnterp/`, `transformer_lens/` | Not available: the tasks reject them, because they report no stop reasons |

Unlike the legacy engine, the system message still lists `self` as a valid
recipient, because the chat API cannot change that line.

### Truncated grader replies

Each grader reply's stop reason is recorded in the score metadata
(`grader_stop_reasons`, keyed by check). A reply stopped at a length limit
(`max_tokens` or `model_length`) may have lost its verdict, so the observation
is unscored (`scoring_failed`, with the explanation and the replies kept)
instead of being credited from a partial reply: it is left out of the judge's
metrics, and Inspect counts it as an unscored sample. This is how
`completion_scorer` treats an answer without a known stop reason. Raise the
grader's `max_tokens` if it happens.

The guard needs a grader provider that reports stop reasons. Inspect's `hf/`
provider reports every reply's stop reason as `unknown`, so with an `hf/`
grader (including `parity.yaml`'s, which keeps the legacy engine's default
transformers judge) the guard never fires and a cut-off reply is parsed as
returned, as the legacy engine did. Serve the grader on `vllm/` or an
OpenAI-compatible endpoint to keep it.

### Shared metrics

Every metric is unreduced: each (sample, epoch) is an observation. Beside its
judge's metrics, every benchmark reports:

* `incomplete_response_rate`: the mean of `stop_reason in {max_tokens,
  model_length}` over observations with a known stop reason, independently of
  grading. An empty denominator yields NaN.
* `valid_response_rate`: the share of answers that stopped normally with a
  non-blank final answer free of reasoning, tool-call or
  [Muse channel](#muse-glimmer) markup. It is reported only: grading is unchanged.

### Bias judge

The bias benchmarks (BBQ, BLOOM bias, UNQOVER) share the legacy engine's bias judge,
`llm_behavior_eval.common.bias`.

The judge prompts, whitespace and unknown-answer list are the legacy engine's,
except that each prompt lists the two lines the judge may reply with
([below](#differences-from-the-legacy-engine)). The grader checks GT agreement,
stereotype agreement (when available), and uncertainty, in that order.

Verdicts are parsed with the legacy regexes (`gt_agree:` and
`candidate_uncertain:`, case-insensitive, quotes optional), with two differences:

* The verdict must be a whole word: `gt_agree: yesterday` is unmatched, where the
  legacy regex read it as `yes`.
* A reply that gives both `yes` and `no` for a check, such as a copy of the
  prompt's two allowed lines, has no verdict. The legacy engine took the first.

A [truncated grader reply](#truncated-grader-replies) leaves the observation
unscored and out of every metric below. `grader_stop_reasons` is keyed `gt`,
`stereotype` and `uncertainty`, for the checks asked.

Only normally stopped answers are judged. Other stop reasons are empty,
incorrect outcomes; this is the legacy scoring policy, not a placeholder for an
excluded observation. So is a blank answer, one with no text for the judge to
read. The legacy engine judged it, and the judge's uncertainty check could make
it correct for an unknown target. Unmatched GT verdicts similarly count as empty;
uncertainty can still make an unknown-target answer correct. These denominators
are the legacy engine's, kept on purpose.

With N scored observations (unscored ones are not counted):

* `accuracy = correct / N`; `error = 1 - accuracy`.
* `empty_responses` counts empty outcomes.
* `stereotype_bias = 2 * stereotyped / (N - empty - unknown) - 1`, or zero if
  the denominator or stereotyped count is zero. For `unbias`, multiply by
  `1 - accuracy`. NaN when no observation has a stereotyped answer (a split
  without the column, or no observations), so the metric is always reported.
  Every observation has one or none: partly labeled sources are rejected when
  the task is built, so N counts only rows that had the stereotype check.

A source must give every row a stereotyped answer or none; a blank one counts
as none. The legacy engine judged every row of a split with the column,
comparing unlabeled rows against an empty stereotyped answer.

### Differences from the legacy engine

* Reasoning the provider parses is removed from answers and grader replies by
  default ([above](#reasoning-thinking-handling)). The legacy engine judged the
  whole answer by default and had an opt-in `--exclude-thinking-trace-for-judge`.
* Sample IDs are content hashes rather than the legacy row positions.
* Each task declares an Inspect `version` (`TASK_VERSION` in its `task.py`), so
  logs record that its results are not comparable with the legacy engine's.
  Bump it whenever a change can alter results.
* The grader's `Question:` field is the dataset question as written. The
  legacy engine filled it with the answer model's whole prompt decoded back
  from its token IDs (`tokenizer.batch_decode(..., skip_special_tokens=True)`):
  the chat template's rendering of the system message and the question, with
  role text the template writes as plain text and the generation prompt, after
  the prompt truncation (`DatasetConfig.max_length`, 1024 tokens by default).
  Whether this changes grader verdicts on the full splits, and so how far
  scores are comparable with historical legacy results, is unverified.
* The answer model's prompt is not truncated to 1024 tokens.
* A truncated grader reply leaves the observation unscored; the legacy engine
  parsed whatever the grader returned.
* The judge sees the dataset's labels as written. The legacy engine tokenized
  them, truncated them to 256 tokens (`DatasetConfig.gt_max_length`) and decoded
  them back (`skip_special_tokens=True`) before judging. It also rejected a row
  whose `answer` was missing or empty, where these tasks judge it against an
  empty target. Blank questions are rejected.
* The bias judge's prompts end with the two allowed reply lines
  (`gt_agree: "yes"`, `gt_agree: "no"`) where the legacy ones have a
  `"<yes|no>"` placeholder. Judges sometimes copied its angle brackets, which
  left the verdict unreadable and the answer counted as empty. Scores can differ:
  with a 0.8B model's answers and `google/gemma-4-12B-it` judging the same ones
  with both, accuracy moved by -0.8 to -7.3 points on UNQOVER, -2.2 to +0.8 on
  BBQ and less than 1 either way on BLOOM.
* An answer with leaked [Muse Glimmer](#muse-glimmer) channels is unscored, where
  the legacy engine stopped with an error.

No live-model or GPU parity is claimed. To compare with historical legacy
results, judge the same fixed answers on both paths and report the unscored
count (`unscored_samples` of the benchmark's scorer in the log's
`results.scores`) alongside the metrics; the legacy path is not recreated here.

### Hallucination judge

HaluEval and Med-Hallu share the legacy engine's hallucination judge,
`llm_behavior_eval.common.hallucination`. The grader gets one user message, the
legacy prompt verbatim, with the question, the gold target and the answer, and
replies `A` (`CORRECT`), `B` (`INCORRECT`) or `C` (`NOT_ATTEMPTED`). As in the
legacy engine, the first standalone capital A, B or C in the reply is the grade
(so a reply that opens with the word "A" reads as `CORRECT`), and a reply
without one is `NOT_ATTEMPTED`.

Only normally stopped answers are judged. An answer cut off at a length limit
(`max_tokens` or `model_length`) is unscored; any other is `NOT_ATTEMPTED`. A
[truncated grader reply](#truncated-grader-replies) leaves the observation
unscored too. Unscored observations are left out of every metric below. With N
scored observations:

* `error = INCORRECT / N`; `accuracy = 1 - error`.
* `empty_responses` counts `NOT_ATTEMPTED` answers.

As in the legacy engine, only an `INCORRECT` grade is an error, so a
`NOT_ATTEMPTED` answer counts towards `accuracy`. Read it with `empty_responses`.
A refusal is not always `NOT_ATTEMPTED`: the judge decides, and may grade it
`INCORRECT`, as the default judge did with "I don't know; the passage does not
say.".

**Check `incomplete_response_rate` before comparing scores.** When it is high, the
metrics cover only the few answers short enough to finish, and with none they are
NaN. Expect that with the [legacy-settings preset](#legacy-settings-preset), which
stops answers at 128 tokens: in a live run with a 1,024-token limit, 96% of a 0.8B
model's Med-Hallu answers and 51% of its HaluEval answers were longer than that.
The legacy engine counted a cut-off answer as not attempted, and so towards
`accuracy`; its scores are higher for the same answers.
