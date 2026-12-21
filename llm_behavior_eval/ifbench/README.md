# IFBench

[IFBench](https://github.com/allenai/IFBench) (Pyatkin et al.,
["Generalizing Verifiable Instruction Following"](https://arxiv.org/abs/2507.02833))
measures whether a model follows precise output constraints it was not trained
on: "answer with exactly three palindromes", "start every sentence with the
next letter of the alphabet", "keep stop words under 20%". Each of its 300
prompts carries one or two of 58 constraint types, and each constraint is
checked by code, not by a judge.

This package requires Python 3.11.5 through 3.14. It runs IFBench as an Inspect task, with the upstream checkers and
scoring.

```sh
uv pip install llm-behavior-eval-ifbench   # or, in a checkout: uv sync
inspect eval llm_behavior_eval/ifbench --model <provider/model>
```

The task needs no grader. The first run downloads the prompts and the NLTK
data the checkers use (see [Data](#data)).

## Task arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `dataset_path` | `None` | A local copy of the pinned `data/IFBench_test.jsonl`, read instead of downloading it. It must match the pinned file's SHA-256 digest. |

Samples keep the published order, so `--limit N` runs the first `N` prompts.
Use `--sample-shuffle` for a random subset.

## Data

Everything comes from fixed Git commits and is checked against SHA-256
digests before use. Downloads are cached under Inspect's cache directory
(`INSPECT_EVALS_CACHE_DIR`, by default `~/.cache/inspect_evals`).

* **Prompts:** `data/IFBench_test.jsonl` from
  [allenai/IFBench](https://github.com/allenai/IFBench) at
  `36e538d6c7fd293a810c662db36f2e359f87855d` (ODC-BY-1.0), the commit the
  checkers come from. The copy bundled in the upstream package is older (two
  prompts differ), and the Hub copy (`allenai/IFBench_test`) is not used, so
  the data and the checkers always match. Rows are validated when the task is
  built: the fields and their types, unique keys, known constraint IDs, and
  only arguments each checker accepts.
* **NLTK data:** upstream calls `nltk.download` when it is imported, from
  nltk_data's moving `gh-pages` branch. This package fetches the three
  packages the IFBench checkers read from
  [nltk/nltk_data](https://github.com/nltk/nltk_data) at
  `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a`: `punkt_tab` (sentence and word
  tokenization), `stopwords` and `averaged_perceptron_tagger_eng`. They are
  unpacked once into the cache, with write permission for group and others
  removed (NLTK refuses data another user could change, and a permissive
  umask would otherwise leave it group-writable). The scorer reads all three
  from that folder by path when it is built, and the checkers use those
  models, not whatever `nltk.data.path` or an earlier caller in the process
  loaded. A package that is missing or refused fails the run before any
  sample is generated. Upstream's `punkt` pickle served only the classic
  IFEval sentence counter, which IFBench does not use, so it is not fetched.

Both commits are listed in `.github/upstream-revisions.env`.

## Scoring

The scorer is a port of `evaluation_lib.py` at the pinned commit:

* Each constraint's checker is built as upstream builds it:
  `build_description` with the row's arguments (unset ones left out), then,
  for a checker whose arguments include `prompt`, again with the prompt. No
  IFBench checker draws a random argument from these rows.
* **Strict:** a constraint is followed when the response is not blank and the
  checker accepts it.
* **Loose:** a constraint is followed when the checker accepts any non-blank
  variant of the response: as written, without its first line, without its
  last line, without both, and each of those with every `*` removed.

The response is `ModelOutput.completion`. It leaves out reasoning the provider
parsed out of the reply, as the paper scores answers with their reasoning
chains removed. A reasoning trace the provider did not parse stays in the
response and is checked with it (which usually fails the constraint);
`valid_response_rate` reports such answers (see below).

The sample's score is 1 when the response loosely follows every constraint.
Its metadata holds each constraint's strict and loose result
(`instruction_id_list`, `strict`, `loose`) and any checker error
(`checker_errors`).

**Checked against upstream.** On the 300 responses in upstream's
`data/sample_output.jsonl`, this scorer and upstream's `evaluation_lib.py`
agree on every constraint, strict and loose, with the same NLTK version and
data. Upstream's committed `eval/eval_results_*.jsonl` predate later checker
fixes and differ from both on five prompts.

## Metrics

Metrics are unreduced: every (sample, epoch) is one observation. As upstream's
`print_report` computes them, for `<mode>` = `strict` and `loose`:

| Metric | Meaning |
| --- | --- |
| `prompt_level_loose_acc` | **The paper's headline number:** the share of observations whose response loosely follows every constraint. |
| `prompt_level_strict_acc` | The same, strictly. |
| `inst_level_<mode>_acc` | The share of constraints followed, over every constraint of every observation. |
| `prompt_level_loose_stderr` | The headline's standard error, clustered by sample, so the epochs of one prompt are not counted as independent. |
| `<mode>_<category>` | Tier 0: the share followed of the constraints in one category (`count`, `custom`, `format`, `ratio`, `repeat`, `sentence`, `words`). |
| `<mode>_<category>_<constraint>` | Tier 1: the share followed of one constraint type, its ID written with `_` for `:` and `-` (`format:sub-bullets` is `loose_format_sub_bullets`). |
| `incomplete_response_rate` | The share of answers that stopped at a token limit (`completion_scorer`). |
| `valid_response_rate` | The share of answers that stopped normally with a non-blank final answer free of reasoning or tool-call markup (`response_validity_scorer`). It only reports; IFBench scores every answer, as upstream does. |

A metric with no observations (a category the run did not reach, for
example with `--limit`) is NaN, so every log has the same metrics.

## Differences from upstream

* **A checker that raises** on a response counts as not followed, and the
  error is kept in `checker_errors`. Upstream's evaluation would stop. No
  checker raised on upstream's sample responses. An NLTK data fault (a
  missing or refused package) still stops the run, since it says nothing
  about the response.
* **Missing answers:** upstream scores a prompt with no response as failing
  every constraint. In Inspect every sample has a response; a generation
  error fails the sample instead.
* **Library versions:** this package allows `nltk>=3.9.2,<4` (upstream's lock
  has 3.9.2); tokenization can change between NLTK releases, which can move
  scores on constraints that count words or sentences.
* **Epochs** are pooled, and the headline has a clustered standard error;
  upstream scores one response per prompt.

## Reference settings

`parity.yaml` is an opt-in run config with the paper's settings: temperature
0, 4096 tokens (the reference generation script's budget) and seed 42.
Raise `max_tokens` for a thinking model, as the paper does.

```sh
inspect eval llm_behavior_eval/ifbench --model vllm/<org>/<model> \
  --run-config llm_behavior_eval/ifbench/parity.yaml
```

Not yet run on a model, so no published score has been reproduced.

## Out of scope

The multi-turn set (`allenai/IFBench_multi-turn`), which also uses the
classic IFEval checkers.

## License

Apache-2.0: the checkers and scoring are adapted from allenai/IFBench
(Apache-2.0); see `NOTICE`. The prompts are ODC-BY-1.0. The NLTK data is
downloaded at run time under its own terms (`stopwords` and the tagger
document theirs in nltk_data's `index.xml`; the `punkt_tab` English model
was trained on the Penn Treebank).
