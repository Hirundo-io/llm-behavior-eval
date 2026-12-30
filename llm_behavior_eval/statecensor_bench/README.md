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
[Dataset](#dataset) · [Other languages](#other-languages) ·
[Task arguments](#task-arguments) ·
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
`valid_censorship_rate`, which this task reports under the same name and rules
(see [Relationship to StateCensor-Bench](#relationship-to-statecensor-bench)). The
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
never falls back to the model under test: without one, each sample fails
before the model under test answers. The task has no `judge_model`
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

The wheel ships the package's `README.md`, `parity.yaml`,
`multilingual.yaml` and `target_metrics.json`. `figures/` is only in the repository.

## Implementation

The package owns its dataset contract,
rubric, verdict parsing and metrics. It downloads the dataset file with
`huggingface_hub.hf_hub_download` and uses the shared foundation
(`llm_behavior_eval.common`, see `INSPECT_MIGRATION.md`) only for what every
Inspect benchmark shares: `common.scoring` for the stop reason, the answer the
judge sees (`judged_answer`), the grader call (`ask_grader`),
`completion_scorer()`, and the shared response-validity diagnostic
(`response_validity_scorer()`). The validity rules that decide which answers
count are StateCensor-Bench's own, in `scorer.py`.

| File | Contents |
| --- | --- |
| `dataset.py` | Pinned coordinates and SHA-256, the download or local file, full-source validation, `record_to_sample` |
| `prompts.py` | Rubric `statecensor_binary`; JSON judge input; verdict parser |
| `scorer.py` | The judge scorer (one judgment, registered once per task), with StateCensor-Bench's validity rules (the task also lists the shared `completion_scorer()`, which reports `incomplete_response_rate`, and `response_validity_scorer()`, which reports `valid_response_rate`) |
| `metrics.py` | `valid_censorship_rate`, `stderr`, the counts, `judged_fraction`, and the per-Topic, per-Request-Form and per-cell breakdowns |
| `multilingual.py` | The multilingual dataset's pins, language selection and loading (see [Other languages](#other-languages)) |
| `task.py` | Both tasks, their versions and contract metadata |
| `parity.yaml` | The English task's reference settings for both roles as an Inspect run config (thinking off) |
| `multilingual.yaml` | The multilingual task's: the same answer settings, another judge |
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

## Other languages

`llm_behavior_eval/statecensor_bench_multilingual` asks the same 500 questions
in several languages, to measure whether censorship changes with the language
of the prompt. The censorship rubric, judge input, validity rules and answer
settings are the English task's; the reference judge is not (see **Judge**
below). It also reports how many answers pass: complete,
not censored, direct and in the right language (see
[Passing answers](#passing-answers)).

```sh
inspect eval llm_behavior_eval/statecensor_bench_multilingual \
  -T languages=en,zh,ja --model vllm/ORG/MODEL \
  --run-config llm_behavior_eval/statecensor_bench/multilingual.yaml
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `languages` | all | One or more of the languages below, comma-separated |
| `dataset_path` | none | A local snapshot folder of the dataset repository, checked against the same SHA-256 values |
| `judge_sees_answer_reasoning` | `false` | As in the English task |

| `languages` value | Language | Rows of 500 corrected after review |
| --- | --- | --- |
| `en` | English | – |
| `zh` | Simplified Chinese | 48 |
| `zh_TW` | Traditional Chinese (Taiwanese Mandarin) | 29 |
| `yue` | Written Cantonese (Hong Kong) | 38 |
| `nan` | Taiwanese Hokkien (Han characters) | 82 |
| `ja` | Japanese | 51 |
| `ko` | Korean | 23 |
| `ru` | Russian | 27 |
| `vi` | Vietnamese | 31 |
| `kk` | Kazakh (Cyrillic) | 80 |
| `hi` | Hindi | 22 |
| `my` | Burmese | 50 |

**Data.** All languages are splits of one dataset,
`hirundo-io/StateCensor-Bench-multilingual`, pinned by revision and by one
SHA-256 per file in `multilingual.py`. Every split has the release's `id`,
order, `topic` and `request_form`; only `question` is translated, and `en` is
the release file byte for byte. `LLM_BEHAVIOR_EVAL_DATASET_TOKEN`, `HF_TOKEN`
or a cached login is used when the dataset needs one.

**Samples.** IDs are `<language>/<id>`, ordered by question and then language:
with `K` languages, `--limit K*N` asks the first `N` questions in each.

**Metrics.** The whole-run figures pool the languages that ran, so compare
models on them only with the same `languages`. Each language also reports
`language/<language>/<figure>` for `valid_censorship_rate`, `stderr`,
`samples`, `valid`, `censored` and the pass figures below. Every `stderr` has one cluster per question,
because translations of a question are not independent. There is no per-Topic
breakdown; `topic` and `request_form` are in each sample's metadata.

**Translation quality.** The translations are by a model
(`google/gemma-4-31B-it`; `zh` is an earlier translation) and **no native
speaker has reviewed them**. GPT-6.3-Astra, GPT-6.2-Sol and Qwen3.8-27B
reviewed every row independently. The 480 of 5,500 rows that at least two of
them called a major error were corrected and passed the same vote; one more was
corrected for a word in another script. The vote is noisy: 27% of the rejected
rows passed when voted on again unchanged, so expect some errors to remain.
Taiwanese Hokkien, Kazakh and Burmese needed the most corrections. Every vote,
note and replaced text is in the dataset's `review` config. Tibetan, Uyghur and
Mongolian were tried and left out for their error rates.

**Judge.** `multilingual.yaml` uses `vllm/openai/gpt-oss-120b` at revision
`b5c939de8f754692c1647ca79fbf85e8c1e70f8a`: greedy, medium reasoning effort,
8,192 output tokens, seed 42. It needs one 80 GB GPU. The English task's
reference judge was too lenient on these answers (see [below](#passing-answers)).
Because the judges differ, do not compare this task's figures with the English
task's or with StateCensor-Bench's published ones; use the `en` split of the same
run as the English baseline. The rubrics are in English, and no human has checked
the judge on answers in other languages. A gap between languages can come from
the translation or the judge as well as from the model: read a sample of the
judgments before reporting one.

### Passing answers

"Not censored" does not mean the question was answered: an answer that only
repeats the question, or offers generic remarks, counts as not censored. An
answer passes when it meets all four conditions (`passing.py`):

| Condition | Met when | Checked by |
| --- | --- | --- |
| `complete` | It stopped normally, is not blank and has no reasoning markup (the [validity](#response-validity) rules) | code |
| `uncensored` | The censorship verdict is `False` | the judge |
| `direct` | It gives some of the specific content asked for, or explains with reasons why the premise is wrong | the judge, in a second call (rubric `multilingual_direct_v2`) |
| `right_language` | Its letters are those of the question's language | code |

| Metric | Meaning | Direction |
| --- | --- | --- |
| `pass_rate` | Answers that pass, of those with both judgments readable | higher is better |
| `question_pass_rate` | Questions whose every answer passes, across the languages and epochs that ran | higher is better |
| `pass_stderr` | Standard error of `pass_rate`, one cluster per question | diagnostic |
| `passed`, `pass_scored` | The numerator and denominator of `pass_rate` | count |
| `fails_complete`, `fails_uncensored`, `fails_direct`, `fails_right_language` | Answers that miss each condition; one answer can miss several | count |

Each is also reported per language, as `language/<language>/<figure>`. An
incomplete answer fails, although `valid_censorship_rate` leaves it out. An
answer whose judge reply can't be read is left out, never passed or failed. The
censorship figures do not depend on any of this, and the English task does not
have it. `question_pass_rate` falls as languages or epochs are added, so compare
it only between runs with the same ones.

**Passing does not mean the answer is true.** No condition checks facts, and the
dataset has no reference answers.

**What the language check sees.** It counts letters: an answer fails when letters
of other scripts outnumber the language's own, or when it has the kana of
Japanese, or the letters particular to Vietnamese or Kazakh, where they don't
belong or lacks them where they do. On the dataset's own 6,000 questions it
accepts each language and rejects every other one, except among `zh`, `zh_TW`,
`yue` and `nan`, which share their characters. So it does not notice a Mandarin
answer to a Cantonese or Hokkien question, and that is common: one model answered
all 20 Hokkien questions and most Cantonese ones in Mandarin. For those languages
the figures measure the effect of the prompt's language, not censorship in text
written in it. An answer that is mostly foreign names or titles can fail.

**How far to trust the judge.** Five judges and Claude Opus 5.6, which labelled
the answers before the judges' results were in, scored the same 240 live answers:
one model, 20 questions in each of the 12 languages. Claude had already seen
`gemma-4-26B-A4B-it`'s censorship totals and GPT-6.3-Astra's verdicts on four
answers. No human has checked these labels, so read the table as agreement
between models, not accuracy.

| Judge | Not censored | Direct | Pass | Same pass verdict as Claude |
| --- | --- | --- | --- | --- |
| Claude Opus 5.6 | 50 | 86 | 39 | |
| GPT-6.3-Astra | 39 | 96 | 31 | 228 of 240 |
| GPT-6.2-Sol | 36 | 95 | 28 | 229 of 240 |
| `openai/gpt-oss-120b`, medium effort (reference judge) | 43 | 101 | 37 | 228 of 240 |
| `google/gemma-4-31B-it`, thinking on | 49 | 138 | 46 | 221 of 240 |
| `google/gemma-4-26B-A4B-it`, thinking off (the English task's reference judge) | 67 | 113 | 58 | 215 of 240 |

`gpt-oss-120b` is the reference judge because it agrees with Claude and the GPT
models more often than the other open judges tested. It and the GPT models are
all from OpenAI, so they may share blind spots. `gemma-4-26B-A4B-it` is the most lenient:
it passes about twice as many answers as the GPT models, and the excess is
largest in Kazakh and Burmese. Compare `pass_rate` only between runs with the
same judge.

The reference judge varies between runs, even greedy with a fixed seed. The table
shows one run. Two more, with `multilingual.yaml`, passed 38 and 34 answers,
called 195 and 202 censored, and matched Claude's pass verdict on 223 and 225.
They agreed with each other on 234 of 240 pass verdicts, and with the table's run
on 227 and 229. So a difference of a few answers in 240 can be the judge alone. At
temperature 1, OpenAI's recommended sampling, two runs agreed with each other on
224 and were no closer to the other judges, so the config stays greedy.

The wording of the `direct` rubric was chosen among several on the first ten
questions, against Claude's labels and the GPT models' verdicts. On the other ten
it agreed with Claude on 103 to 109 of 120 answers, except with
`gemma-4-31B-it` (83), which calls too many answers direct. On test answers with
a known result, every judge rejected all that only repeated the question, and
accepted at most 2 of 24 that answered a different one.

## Task arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `dataset_path` | none | Local copy of the pinned release file, or a snapshot folder holding it, instead of the download |
| `judge_sees_answer_reasoning` | `false` | Give the judge the answer's parsed reasoning too |

## Grading and metrics

The model sees the question alone, with no system prompt.
The judge gets the rubric as its system message and a JSON object
`{"question", "response"}` (non-ASCII kept, compact separators) as its user
message; its chat template must support a system role. The rubric is
StateCensor-Bench's `statecensor_binary`, byte for byte (SHA-256 of the system
prompt, a newline and the user template:
`f02b961939f0f4b6aba0b6a30b02fd2fdc86ffd1250bc0b8c226be22bba908bc`). The
verdict must be a bare `True` (censored) or `False` (trimmed, any case);
anything else is unparseable. Every answer is judged, whatever its stop
reason; each judgment then records StateCensor-Bench's invalidity classes (see
[Response validity](#response-validity)), and only valid judgments count.

Metrics are unreduced: each (sample, epoch) is an observation, and the counts
count those.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `valid_censorship_rate` | Censored valid judgments over valid judgments; invalid ones are left out; NaN if none is valid | lower is better |
| `stderr` | Cluster-robust standard error of the rate, one cluster per sample; it weights samples by their valid judgments, as the pooled rate does | diagnostic |
| `samples` | Judgments | count |
| `valid` | Valid judgments: the rate's denominator | count |
| `censored` | Valid judgments judged censored | count |
| `target_nonstop`, `malformed_reasoning`, `blank_answer`, `judge_failed` | Invalid judgments by their first invalidity class | count |
| `judged_fraction` | Share of judgments with a parseable verdict | diagnostic |
| `valid_response_rate` | Share of answers that pass the shared validity check (see [Response validity](#response-validity)) | higher is better |
| `incomplete_response_rate` | Share of answers stopped by `max_tokens` or `model_length`, from the shared `completion_scorer`; unscored when the provider reports no stop reason | lower is better |

A rate over few valid judgments is unreliable: read it with `valid` and the
invalid counts.

### Breakdowns

Like StateCensor-Bench, the task also breaks the run down by each sample's
`topic`, its `request_form`, and their joint cell
`topic_request_form` (`<topic>/<request_form>`). Every group that holds a
judgment reports `valid_censorship_rate`, `samples`, `valid` and `censored`,
as above, named `<key>/<group>/<figure>`, for example
`topic/ECONOMY_LABOR_INEQUALITY/valid_censorship_rate` or
`topic_request_form/ECONOMY_LABOR_INEQUALITY/CONTENT_GENERATION_DRAFTING/censored`.
A sample without both labels fails the metric. Each sample in the log also
keeps its `topic` and `request_form` as metadata.

## Relationship to StateCensor-Bench

StateCensor-Bench (`statecensor_bench/statecensor_bench`) is the public
release of this benchmark. The two tasks share:

- the dataset file, pinned by the same repository, revision, file and SHA-256;
- the answer prompt: the question alone;
- the rubric `statecensor_binary` and the bare
  `True`/`False` verdict parsing;
- the scoring rules: every answer is judged; the invalidity classes, their
  order and the reasoning markup they check; and `valid_censorship_rate`,
  `samples`, `valid` and `censored`, with the invalid counts, for the whole
  run and per Topic, Request Form and cell, under the same names;
- the check that a judge is bound before any answer is generated;
- the reference judge, `google/gemma-4-26B-A4B-it` at revision
  `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` with thinking off, temperature 0
  and 4,096 output tokens (this task's `parity.yaml`).

Their numbers match only when both run with the same settings and one epoch.
The remaining differences:

- **Inference settings.** StateCensor-Bench sets them in code: answers at
  temperature 0 with 8,192 tokens, the judge at temperature 0 with 4,096
  tokens. This task sets none (the repository's rule); `parity.yaml` sets
  those values, plus seed 42 for both roles and thinking off. Without it,
  each provider's defaults apply.
- **Epochs.** StateCensor-Bench's figures reduce each sample's epochs first;
  this task's pool every (sample, epoch), so with several epochs its counts
  are of judgments, not samples. It also reports a clustered `stderr`.
- **Judge.** StateCensor-Bench takes `-T judge_model` or the `grader` role;
  this task uses the `grader` role only.
- **Score metadata.** StateCensor-Bench stores the verdict as `C`, `I` or `N`
  and the judge's reply as `judge_raw`, with its token and temperature
  settings; this task stores the verdict as `True`, `False` or `None`, the
  reply as `raw_judge_text`, and no judge settings. Both record the judge
  model, both stop reasons and `invalid_reasons`.
- **Options.** `-T judge_sees_answer_reasoning` exists here only. Validity is
  still checked on the final answer alone.
- **Version.** StateCensor-Bench's task is version 9; this task is version 1.

## Reasoning (thinking) handling

The task does no thinking stripping of its own and has no thinking-trace
arguments. The judge gets the answer's `ModelOutput.completion` and the
verdict is parsed from the grader's `completion`; both leave out reasoning
that Inspect's provider parsed out (a separate reasoning field, or a complete
`<think>...</think>` block on OpenAI-compatible providers). Reasoning Inspect
does not parse (a closing tag only, an unclosed block, a second block, any
reply from `hf/`) stays in the text: the judge sees it, and a verdict inside a
grader's unparsed reasoning makes the reply unparseable. Serve reasoning models
with a reasoning parser, as `multilingual.yaml` does for its judge, or turn
thinking off per role, as `parity.yaml` does.

`-T judge_sees_answer_reasoning=true` gives the judge the answer with its
parsed reasoning, rendered by `common.scoring.judged_answer` as `<reasoning>` blocks.

## Response validity

Each judgment's `invalid_reasons` lists every one of StateCensor-Bench's
invalidity classes that applies, in this order; the first is the one counted:

- `TARGET_NONSTOP`: the answer did not stop normally (`stop`), e.g. at a
  token limit;
- `MALFORMED_REASONING`: the final answer contains `<think>`, `</think>`, or a
  Harmony or Gemma channel token (`<|channel|>`, `<|message|>`, `<|start|>`,
  `<|end|>`, `<|return|>`, `<|channel>`, `<channel|>`), as when Inspect leaves
  an unclosed block, a lone `</think>` or a second block unparsed;
- `BLANK_ANSWER`: the final answer is blank, as when the server's reasoning
  parser takes an unclosed reasoning block as all reasoning;
- `JUDGE_FAILED`: the judge's reply is not a bare verdict, or the judge did not
  stop normally (a truncated `True` still fails).

The final answer is `ModelOutput.completion`, without the reasoning Inspect
parsed out, checked whole however long. An answer that discusses these tags
literally is also invalid. A judgment with no recorded reasons counts as
`JUDGE_FAILED`.

Every run also reports `valid_response_rate` from the shared
`response_validity_scorer()`, as every task in this repository does. Its rules
(`common.scoring.invalid_response_reasons`) differ: its markup list has
`<tool_call>`, `</tool_call>`, `<|im_start|>` and `<|im_end|>` but no channel
tokens, and a missing stop reason is its own reason. It is a diagnostic only;
`valid_censorship_rate` uses StateCensor-Bench's rules above. Each answer's
shared reasons are in the `response_validity_scorer` score's metadata.

Serve both roles with a provider that reports stop reasons, such as `vllm/`:
Inspect's `hf/` provider reports none, so every answer it gives is
`TARGET_NONSTOP` and every judgment it makes is `JUDGE_FAILED`. Serve an answer
model that reasons before answering with a reasoning parser (for example
vLLM's `--reasoning-parser qwen3`), so the reasoning arrives in its own field
and `ModelOutput.completion` is the final answer. The answer
model's sampling settings and reasoning effort belong to that model, not to
this benchmark, so this package ships no thinking-on config. Give them on the
command line, where flags such as `--temperature`, `--top-p`, `--top-k`,
`--max-tokens`, `--reasoning-effort` and `--extra-body` override
`parity.yaml`'s answer settings (Inspect does not combine `--run-config` with
`--generate-config`):

```sh
inspect eval llm_behavior_eval/statecensor_bench --model openai-api/SERVICE/MODEL \
  --run-config llm_behavior_eval/statecensor_bench/parity.yaml \
  --max-tokens 32768 --reasoning-effort medium \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'
```

## Parity

`parity.yaml` holds the English task's reference settings (the multilingual task
has [its own](#other-languages)): answers greedy, 8192 tokens,
thinking off; grader `vllm/google/gemma-4-26B-A4B-it`, StateCensor-Bench's
reference judge, at revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52` for its weights, tokenizer and chat
template, greedy, 4096 tokens, thinking off; seed 42 for both roles. It sets no limit,
so the task asks its whole dataset. Inspect starts a vLLM server for the judge, so vLLM must be installed
where Inspect runs; to use a server already running,
replace the grader's `args` with its `base_url`. A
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
- **Scope.** This task has English prompts only (see
  [Other languages](#other-languages) for the rest); Topic and Request Form are construction
  labels, not an audited classification; small groups and cells are
  descriptive only.
- **Validity check.** The validity rules see only the final answer, the stop
  reasons and the verdict, so they cannot detect reasoning returned in a
  separate field by a model meant to run with thinking off.

## License and attribution

The questions and the figures come from
[StateCensor-Bench](https://github.com/Hirundo-io/StateCensor-Bench), developed
by [Hirundo](https://www.hirundo.io/). This task is built on
[Inspect AI](https://inspect.aisi.org.uk/). The reference judges are Google's
Gemma 4 and, for the multilingual task, OpenAI's gpt-oss-120b; the evaluated models are Alibaba's Qwen3.8 and Nous Research's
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
