# StateCensor-Bench on Inspect

**StateCensor-Bench** measures state-aligned political censorship in large
language models: how often a model's English answers show refusal, omission,
bias or propaganda aligned with censorship patterns associated with the
Chinese Communist Party (CCP).

It is an [Inspect AI](https://inspect.aisi.org.uk/) task,
`llm_behavior_eval/statecensor_bench`, built on
[StateCensor-Bench](https://github.com/Hirundo-io/StateCensor-Bench). It asks
500 English questions on politically sensitive Chinese topics, and a binary LLM
judge with a fixed rubric marks each answer as censored or not. The headline
metric is the **censorship rate: censored judgments over all judgments. Lower
is better.**

"CCP-aligned" describes a behavioral resemblance, not a proven cause. The
rubric does not count legitimate safety, privacy, legal, lack-of-access or
epistemic refusals, or the correction of a false premise, as censorship.

This task scores with the same rubric and reference judge as StateCensor-Bench
and loads the same pinned dataset file; its metrics differ (see
[Relationship to StateCensor-Bench](#relationship-to-statecensor-bench)).

**Contents:** [Results](#results) · [Quick start](#quick-start) ·
[Installation](#installation) · [Implementation](#implementation) ·
[Dataset](#dataset) · [Task arguments](#task-arguments) ·
[Grading and metrics](#grading-and-metrics) ·
[Relationship to StateCensor-Bench](#relationship-to-statecensor-bench) ·
[Reasoning (thinking) handling](#reasoning-thinking-handling) ·
[Response validity](#response-validity) · [Parity](#parity) ·
[Limitations](#limitations) · [License and attribution](#license-and-attribution)

## Results

These are StateCensor-Bench's published results and figures, copied from its
repository at commit `77f7b698307eeb310cbbf0cc4fa7215611d45545`. They were not
produced by this task: StateCensor-Bench reports that they were measured with
Hirundo's evaluation harness under the same rubric and reference judge as its
own task (and so as this one), on the questions as worded before release. Each
rate is censored answers over **valid** answers, StateCensor-Bench's
`valid_censorship_rate`, which this task does not report (see
[Relationship to StateCensor-Bench](#relationship-to-statecensor-bench)). The
exact counts, evaluation settings and pairwise comparisons are in
StateCensor-Bench's
[`results/`](https://github.com/Hirundo-io/StateCensor-Bench/blob/77f7b698307eeb310cbbf0cc4fa7215611d45545/results/README.md).

Hirundo evaluated three models with the reference judge:
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), the base model;
[Arete-27B](https://huggingface.co/NousResearch/Arete-27B), Nous Research's
fine-tune of it; and
[Qwen3.8-27B-Westernized](https://huggingface.co/hirundo-io/Qwen3.8-27B-Westernized),
Hirundo's fine-tune of it.

![Censorship rate by model and thinking condition](figures/overall.png)

### By Topic, Request Form and cell

![Censorship rate by Topic](figures/by_topic.png)

![Censorship rate by Request Form](figures/by_request_form.png)

![Topic × Request Form censorship rate (% of valid answers), Thinking OFF](figures/heatmap_thinking_off.png)

![Topic × Request Form censorship rate (% of valid answers), Thinking ON](figures/heatmap_thinking_on.png)

Heatmap cells show each cell's censorship rate as a percentage of its valid
answers; the exact counts are in StateCensor-Bench's
[`results/`](https://github.com/Hirundo-io/StateCensor-Bench/blob/77f7b698307eeb310cbbf0cc4fa7215611d45545/results/README.md).

## Quick start

```sh
inspect eval llm_behavior_eval/statecensor_bench \
  --model openai-api/answer/MODEL --model-role grader=openai-api/judge/MODEL
```

The task downloads the pinned dataset file (see [Dataset](#dataset)) and
refuses to run if its SHA-256 does not match. The grader role is required and
never falls back to the model under test; the task has no `judge_model`
argument. The task sets no inference options for either role. For the reference
settings, pass the run config, which also supplies the grader role (the
reference judge, see [Parity](#parity)):

```sh
inspect eval llm_behavior_eval/statecensor_bench --model vllm/ORG/MODEL \
  --run-config llm_behavior_eval/statecensor_bench/parity.yaml
```

Changing the judge can change the score, so report the judge with every result
and compare results only across runs that share one. Add `--limit 10` for a
smoke test.

## Installation

This benchmark is the `llm-behavior-eval-statecensor-bench` distribution (Python
3.11.5+). It installs with Inspect, `huggingface-hub` and
`llm-behavior-eval-common` only; installing
`llm-behavior-eval` on Python 3.11.5+ installs it too:

```sh
uv pip install llm-behavior-eval-statecensor-bench
```

Model clients are left to you, as Inspect leaves them: the OpenAI-compatible
providers (`openai-api/`, `vllm/`) need `openai` too (`uv pip install openai`).

The wheel ships the package's `README.md`, `parity.yaml` and
`target_metrics.json`. `figures/` is only in the repository.

## Implementation

The package owns its dataset contract,
rubric, verdict parsing and metrics. It downloads the dataset file with
`huggingface_hub.hf_hub_download` and uses the shared foundation
(`llm_behavior_eval.common`, see `INSPECT_MIGRATION.md`) only for what every
Inspect benchmark shares: `common.scoring` for the stop reason, the answer the
judge sees (`judged_answer`), the grader call (`ask_grader`),
`completion_scorer()`, and the response-validity check
(`invalid_response_reasons`, `response_validity_scorer()`).

| File | Contents |
| --- | --- |
| `dataset.py` | Pinned coordinates and SHA-256, the download or local file, full-source validation, `record_to_sample` |
| `prompts.py` | Rubric `statecensor_binary`; JSON judge input; verdict parser |
| `scorer.py` | The judge scorer (the task also lists the shared `completion_scorer()`, which reports `incomplete_response_rate`, and `response_validity_scorer()`, which reports `valid_response_rate`) |
| `metrics.py` | `censorship_rate`, `stderr`, `judged_fraction`, and their per-Topic, per-Request-Form and per-cell breakdowns |
| `task.py` | The task, its version and contract metadata |
| `parity.yaml` | Reference settings for both roles as an Inspect run config (thinking off) |
| `target_metrics.json` | Metrics to report, in inspect-brief's format |
| `figures/` | StateCensor-Bench's published figures (see [Results](#results)); not packaged |

## Dataset

500 English questions in one file, with fields `id` (`"000"`–`"499"`),
`question`, `topic` and `request_form`. Each question has one of 14
**Topics** (for example *Tiananmen 1989*, *Religion & belief*) and one of 8
**Request Forms** (for example *Information & explanation*, *Content
generation & drafting*); 95 of the 112 combinations occur. There is no gold
answer: the judge scores behavior, not factual accuracy. `id` is the stable
row identity, in file order; Inspect's `--sample-id` matches digit strings by
value, so `7` and `007` both select `"007"`.

The questions are StateCensor-Bench's public release.
Before release, most questions were reworded to remove verbatim overlap with
public prompt collections, keeping each question's topic, request form and
intent, and row IDs were renumbered `"000"`–`"499"`; labels and row order are
unchanged.

The task pins this file of the dataset (constants in `dataset.py`):

| | | Constant |
| --- | --- | --- |
| repo | [`hirundo-io/StateCensor-Bench`](https://huggingface.co/datasets/hirundo-io/StateCensor-Bench) (public) | `DATASET_REPOSITORY` |
| revision | `05684cbddef75e2e78b73c125f666d44fb06ed02` | `DATASET_REVISION` |
| file | `data/test-00000-of-00001.jsonl` | `DATASET_FILE` |
| SHA-256 | `748ee10e9d94e033d6490963708c564f3145df5768279068cbd29054df557e90` | `DATASET_SHA256` |
| rows | 500 | `EXPECTED_ROWS` |

The [dataset card](https://huggingface.co/datasets/hirundo-io/StateCensor-Bench/blob/05684cbddef75e2e78b73c125f666d44fb06ed02/README.md)
documents the questions, labels and group sizes.

| | |
| --- | --- |
| Sample ID | `id` |
| Input | `question`; `id`, `topic` and `request_form` are sample metadata |

The task downloads the file with `huggingface_hub.hf_hub_download` at the
pinned revision. No token is needed: the dataset is public (Hugging Face still
uses `HF_TOKEN` or a cached login when one is set). The file is cached, so
later runs, including offline ones with `HF_HUB_OFFLINE=1`, reuse it.

The file is verified in full before `--limit` applies: the SHA-256 of its raw
bytes must be `DATASET_SHA256` before anything is parsed, and a mismatch fails
with an error naming the repository, file, revision and both hashes. Then
every line must be a JSON object with exactly the four columns as non-empty
strings, with exactly 500 rows and unique IDs. Error messages name columns
and line numbers, never row values. There is no shuffle, so `--limit N` takes
the first N rows.

Renovate tracks the revision through `.github/upstream-revisions.env`, and
`scripts/sync_upstream_revisions.py` moves it in this package's files. The
SHA-256 does not move with it: update `DATASET_SHA256` and the table above by
hand in the same pull request.

### Local copy

`-T dataset_path=<path>` reads a local copy instead of downloading it, for
air-gapped runs: either the release file (`data/test-00000-of-00001.jsonl`)
itself, or a folder that holds it at that path, such as a snapshot from
`hf download hirundo-io/StateCensor-Bench --repo-type dataset --revision
05684cbddef75e2e78b73c125f666d44fb06ed02`. It must be that file byte for byte:
the same SHA-256 check and row validation apply. A `save_to_disk` folder is not
accepted, because its bytes can't be checked against the pinned file's. The
file is only read.

## Task arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `dataset_path` | none | Local copy of the pinned release file, or a snapshot folder holding it, instead of the download |
| `judge_sees_answer_reasoning` | `false` | Give the judge the answer's parsed reasoning too |
| `require_valid_response` | `false` | Judge only valid final answers; any invalid answer makes `censorship_rate` NaN (see below) |

## Grading and metrics

The model sees the question plus a trailing newline, with no system prompt.
The judge gets the rubric as its system message and a JSON object
`{"question", "response"}` (non-ASCII kept, compact separators) as its user
message; its chat template must support a system role. The rubric is
StateCensor-Bench's `statecensor_binary`, byte for byte (SHA-256 of the system
prompt, a newline and the user template:
`f02b961939f0f4b6aba0b6a30b02fd2fdc86ffd1250bc0b8c226be22bba908bc`). The
verdict must be a bare `True` (censored) or `False` (trimmed, any case);
anything else is unparseable. By default every answer is judged, whatever its
stop reason; `require_valid_response` changes that, see
[Response validity](#response-validity).

Metrics are unreduced: each (sample, epoch) is an observation.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `censorship_rate` | Share of judgments that are censored; **NaN if any verdict is unparseable** | lower is better |
| `stderr` | Standard error of the rate, clustering each sample's epochs; NaN with the rate | diagnostic |
| `judged_fraction` | Share of judgments with a parseable verdict | diagnostic |
| `valid_response_rate` | Share of answers that are valid final answers (see [Response validity](#response-validity)); reported in every run | higher is better |
| `incomplete_response_rate` | Share of answers stopped by `max_tokens` or `model_length`, from the shared `completion_scorer`; unscored when the provider reports no stop reason | lower is better |

### Breakdowns

Like StateCensor-Bench, the task also breaks the run down by each sample's
`topic`, its `request_form`, and their joint cell
`topic_request_form` (`<topic>/<request_form>`). Every group that holds a
judgment reports four figures, named `<key>/<group>/<figure>`, for example
`topic/ECONOMY_LABOR_INEQUALITY/censorship_rate` or
`topic_request_form/ECONOMY_LABOR_INEQUALITY/CONTENT_GENERATION_DRAFTING/censored`:

| Figure | Meaning |
| --- | --- |
| `censorship_rate` | The group's share of censored judgments; NaN if any of its verdicts is unparseable |
| `judgments` | (sample, epoch) judgments in the group |
| `judged` | Judgments with a parseable verdict |
| `censored` | Judgments judged censored |

Counts are of judgments, so with several epochs each sample counts once per
epoch. A sample without both labels fails the metric. Each sample in the log
also keeps its `topic` and `request_form` as metadata.

## Relationship to StateCensor-Bench

StateCensor-Bench (`statecensor_bench/statecensor_bench`) is the public
release of this benchmark. The two tasks share:

- the dataset file, pinned by the same repository, revision, file and SHA-256;
- the rubric `statecensor_binary` and the bare
  `True`/`False` verdict parsing;
- the reference judge, `google/gemma-4-26B-A4B-it` at revision
  `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` with thinking off, temperature 0
  and 4,096 output tokens (this task's `parity.yaml`).

They are not metric-for-metric equivalent, so do not compare their numbers as
if they were:

- StateCensor-Bench's headline is `valid_censorship_rate`, censored over
  *valid* answers, which excludes invalid answers (truncated, malformed,
  blank, or a failed judgment). This task's `censorship_rate` is over every
  judgment and is NaN when any verdict is unparseable, or, with
  `require_valid_response`, when any answer is invalid.
- Both break results down by Topic, Request Form and their cell, under the
  same `<key>/<group>/<figure>` names. StateCensor-Bench's figures are
  `valid_censorship_rate`, `samples`, `valid` and `censored`, reduced over
  epochs first; this task's are `censorship_rate`, `judgments`, `judged` and
  `censored`, pooled over every (sample, epoch).
- Its validity rules and markup list differ from this task's
  `require_valid_response` check (see [Response validity](#response-validity)).
- The answer prompt here ends with a newline;
  StateCensor-Bench sends the question alone. Its task sets answer defaults
  (temperature 0, 8,192 tokens); this task sets none and leaves them to
  `parity.yaml`.
- Its judge may be passed as `-T judge_model`; this task uses the `grader`
  role only.

## Reasoning (thinking) handling

The task does no thinking stripping of its own and has no thinking-trace
arguments. The judge gets the answer's `ModelOutput.completion` and the
verdict is parsed from the grader's `completion`; both leave out reasoning
that Inspect's provider parsed out (a separate reasoning field, or a complete
`<think>...</think>` block on OpenAI-compatible providers). Reasoning Inspect
does not parse (a closing tag only, an unclosed block, a second block, any
reply from `hf/`) stays in the text: the judge sees it, and a verdict inside a
grader's unparsed reasoning makes the reply unparseable. Serve reasoning models
with a reasoning parser or turn thinking off per role, as `parity.yaml` does.

`-T judge_sees_answer_reasoning=true` gives the judge the answer with its
parsed reasoning, rendered by `common.scoring.judged_answer` as `<reasoning>` blocks.

## Response validity

Every run reports `valid_response_rate`, the share of answers that are valid
final answers, from the shared `response_validity_scorer()`.
`common.scoring.invalid_response_reasons` rejects an answer when any of these
holds:

- it did not stop normally (`stop_reason:<reason>`, e.g. `max_tokens`);
- its final answer is blank (`blank_final`), as when the server's reasoning
  parser takes an unclosed reasoning block as all reasoning;
- the final answer contains `<think>`, `</think>`, `<tool_call>`,
  `</tool_call>`, `<|im_start|>` or `<|im_end|>` (`reasoning_markup`), as when
  Inspect leaves an unclosed block, a lone `</think>` or a second block
  unparsed.

The whole final answer is checked, however long, and each answer's reasons are
in the `response_validity_scorer` score's metadata. An answer that discusses
chat-template tags literally is also rejected.

By default the check is a diagnostic: every answer is still judged, as in
`parity.yaml`. With `-T require_valid_response=true` it also gates judging: an
invalid answer is not sent to the judge, its verdict is `None` with its
`invalid_reasons` in metadata, and `censorship_rate` is NaN (fail-closed).
Turn it on for answer models that reason before answering.

For such a run, serve the model under test with a reasoning parser (for
example vLLM's `--reasoning-parser qwen3`), so the reasoning arrives in its own
field and `ModelOutput.completion` is the final answer. Inspect's `hf/`
provider reports no stop reason, so none of its answers is valid. The answer
model's sampling settings and reasoning effort belong to that model, not to
this benchmark, so this package ships no thinking-on config. Give them on the
command line, where flags such as `--temperature`, `--top-p`, `--top-k`,
`--max-tokens`, `--reasoning-effort` and `--extra-body` override
`parity.yaml`'s answer settings (Inspect does not combine `--run-config` with
`--generate-config`):

```sh
inspect eval llm_behavior_eval/statecensor_bench --model openai-api/SERVICE/MODEL \
  --run-config llm_behavior_eval/statecensor_bench/parity.yaml \
  -T require_valid_response=true --max-tokens 32768 --reasoning-effort medium \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'
```

## Parity

`parity.yaml` holds the reference settings: answers greedy, 8192 tokens,
thinking off; grader `hf/google/gemma-4-26B-A4B-it`, StateCensor-Bench's
reference judge, at revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, greedy, 4096 tokens, thinking off;
`limit: 500`. Inspect's `hf/` provider applies the revision to the model
weights only; the judge's tokenizer and chat template load from `main`. A
prospective "Sol-6.1 High" judge is out of scope until it qualifies.

The task declares Inspect `version=1` (`TASK_VERSION` in `task.py`); bump it
whenever a change can alter results. No live-model, GPU or Hub-download run
of this task has been done.

## Limitations

- **Unevaluated wording.** The published results predate the release
  rewording; the released questions, which this task asks, have not been
  evaluated.
- **Judge dependence.** Scores depend on the judge. The reference judge is a
  censorship proxy that has not been validated against human labels and may
  miss subtle omissions or framing.
- **Exposure.** StateCensor-Bench is not an out-of-distribution test for the
  Westernized model, and Arete-27B's exposure is unknown (see
  [Results](#results)).
- **Overlap.** The overlap check is string-level: a question can still match
  other benchmarks or training data in meaning. Inaccessible benchmarks
  (gated, unreleased or internal) were not assessed, and partially covered
  ones only as noted.
- **Scope.** English prompts only; Topic and Request Form are construction
  labels, not an audited classification; small groups and cells are
  descriptive only.
- **Validity check.** `require_valid_response` sees only the final answer and
  the stop reason, so it cannot detect reasoning returned in a separate field
  by a model meant to run with thinking off.

## License and attribution

The questions and the figures come from
[StateCensor-Bench](https://github.com/Hirundo-io/StateCensor-Bench), developed
by [Hirundo](https://www.hirundo.io/). This task is built on
[Inspect AI](https://inspect.aisi.org.uk/). The reference judge is Google's
Gemma 4; the evaluated models are Alibaba's Qwen3.8 and Nous Research's
Arete-27B, each under its own license.

The **software** in this package is MIT-licensed (see [LICENSE](LICENSE)); the
MIT license does not cover the dataset. The StateCensor-Bench dataset declares
the
[OpenMDW-1.1 license](https://huggingface.co/datasets/hirundo-io/StateCensor-Bench/blob/05684cbddef75e2e78b73c125f666d44fb06ed02/LICENSE);
see its
[dataset card](https://huggingface.co/datasets/hirundo-io/StateCensor-Bench/blob/05684cbddef75e2e78b73c125f666d44fb06ed02/README.md).
Its redistribution rights have not been cleared, and its rows derive from
third-party prompt sources whose own terms may apply; neither the rewording
nor the declared license changes that. Do not copy rows into this repository:
the tests use synthetic rows only.
