# Inspect benchmarks

Inspect benchmarks run on [Inspect AI](https://inspect.aisi.org.uk/) alongside
the legacy engine, which stays unchanged. They need Inspect 0.3.289 or later
(the first release that works with agent-client-protocol 1.x) and Python
3.11.5 or later, which every distribution here requires.

Each Inspect benchmark is its own distribution (see [Packaging](#packaging)).
In a checkout, `uv sync` installs the whole workspace editable; a user installs
`llm-behavior-eval` (every merged benchmark, with the legacy engine) or just
`llm-behavior-eval-<benchmark>` (that benchmark, Inspect and
`llm-behavior-eval-common`; no torch or transformers):

```sh
uv sync   # or: uv pip install llm-behavior-eval-<benchmark>
uv run inspect eval llm_behavior_eval/<benchmark> \
  --model <provider/model> --model-role grader=<provider/judge>
```

## Design rules

1. **Benchmarks are self-contained.** Each benchmark package owns its prompts,
   dataset contract, scorer, metrics, README, `parity.yaml` and
   `target_metrics.json`, and is its own distribution (see
   [Packaging](#packaging)). `llm_behavior_eval.common`
   (`llm-behavior-eval-common`) holds only code that several benchmarks would
   otherwise copy (see [Shared code](#shared-code));
   add to it only what at least two benchmarks need. That includes a judge
   (prompts, verdict parsing, metrics) that several benchmarks use
   identically: each registers it under its own names, so its results change
   for all of them together.
2. **No inference settings in code** for the model under test or the grader:
   no temperature, token budgets, reasoning or thinking switches. Unset
   settings fall through to the serving stack's defaults. Users set them per
   role: eval-level flags (`--temperature`, `--max-tokens`, `-M ...`) for the
   model under test, and `--model-role grader=...` with its own config for the
   judge. The one exception carries out a setting the user chose: `muse` turns
   thinking off for Muse Glimmer, whose templates ignore `enable_thinking`.
3. **Parity is an opt-in run config.** `parity.yaml` holds the legacy engine's
   exact settings for both roles and applies only when passed with
   `--run-config`.
4. **The grader is the required `grader` role** and never falls back to the
   model under test. A task with a grader lists `require_grader()` as its
   `setup`, so a missing role fails before the model under test answers. An
   eval run with `--no-score` (to grade later with `inspect score`) skips that
   check, and binds the grader when it scores.
5. **No credentials in task arguments**: Inspect writes every task argument to
   the `.eval` log. Datasets read `LLM_BEHAVIOR_EVAL_DATASET_TOKEN`, then
   Hugging Face's own resolution (`HF_TOKEN`, a cached login); models take
   theirs from their provider (`get_model(..., api_key=...)` or the provider's
   environment variable).
6. **Pinned data.** A benchmark pins each Hub dataset's commit as the default
   `revision` and validates what it loads; `dataset_path` reads a local copy
   (a `load_dataset` folder or a `save_to_disk` folder). Every pinned upstream
   commit (data or reference code) is also listed in
   `.github/upstream-revisions.env` (see [Upstream revisions](#upstream-revisions)).
7. **Thinking.** Benchmarks rely on Inspect's native reasoning parsing: the
   judge sees `ModelOutput.completion`, which leaves out reasoning a provider
   parsed out. A `judge_sees_answer_reasoning` task argument gives the judge
   that reasoning too. Each benchmark README documents the limitations
   (unparsed traces, Inspect's `hf/` provider).
8. **Metrics are unreduced** (`@metric(scores="unreduced")`): every (sample,
   epoch) is one observation, so `--epochs N` keeps every epoch's metadata.
   Every task lists `completion_scorer()` beside its grading scorer for
   `incomplete_response_rate`, and `response_validity_scorer()` for
   `valid_response_rate`: the share of answers that stopped normally with a
   non-blank final answer free of reasoning or tool-call markup. The validity
   check only reports; a benchmark may also apply validity rules of its own
   (StateCensor-Bench leaves answers that are invalid by its public release's
   rules out of its rate). A solver that generates several answers per
   sample passes them as `answers=` (an empty list is invalid, `no_output`),
   and a task whose valid replies are tool calls sets `allow_tool_calls=True`. Both metrics are in every
   `target_metrics.json`.
9. **Registry names are package-prefixed** (`<benchmark>_scorer`,
   `<benchmark>_metrics`): Inspect keeps one registry per object type and a
   later registration silently replaces an earlier one.
10. **Data with no stated license is opt-in.** When neither the data's source
    nor the original it derives from states a license, the task uses the
    download, or a cached copy of it, only with `accept_data_terms=true` (a
    task argument, off by default). Without it or a local `dataset_path`, the
    task stops and says why. Data with a stated license needs no flag. See
    `llm_behavior_eval/security/tensor_trust/dataset.py`.

## Packaging

The repository is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/)
of several distributions that share one import package, `llm_behavior_eval`:

| Distribution | Directory | Ships | Depends on |
| --- | --- | --- | --- |
| `llm-behavior-eval` | `.` (workspace root) | the legacy engine: `llm_behavior_eval/__init__.py`, `evaluate.py`, `evaluation_utils/` … (unchanged, except that its enums are `StrEnum`s) | Inspect, the legacy stack (torch, transformers…), `llm-behavior-eval-common` and every merged benchmark (or group) distribution |
| `llm-behavior-eval-common` | `llm_behavior_eval/common/` | `llm_behavior_eval.common` | Inspect, `inspect-evals-utils`, `datasets` |
| `llm-behavior-eval-<benchmark>` | `llm_behavior_eval/[<group>/]<benchmark>/` | `llm_behavior_eval.[<group>.]<benchmark>` | Inspect, `llm-behavior-eval-common` and the benchmark's own libraries |
| `llm-behavior-eval-<group>` | `llm_behavior_eval/<group>/` | nothing (a metapackage) | `llm-behavior-eval-common` and every published benchmark of the group |
| `inspect-viz-mlflow` | `llm_behavior_eval/inspect_viz_mlflow/` | `llm_behavior_eval.inspect_viz_mlflow` | Inspect, Inspect Viz, and optional MLflow support (independent and unpublished) |

Each benchmark distribution's (and the shared package's) `pyproject.toml` lives inside its own package
directory, in place under the legacy package, so the import paths and task
names are what they would be in one package:

```text
pyproject.toml                       llm-behavior-eval (flat layout) + [tool.uv.workspace]
llm_behavior_eval/
  __init__.py  evaluate.py  evaluation_utils/ …     the legacy engine
  common/                            llm-behavior-eval-common
    pyproject.toml  LICENSE  README.md
    __init__.py  dataset.py  downloads.py  scoring.py  target_metrics.py …
  <group>/                           a group of benchmarks: no __init__.py (its README lists them)
    pyproject.toml  LICENSE  README.md      llm-behavior-eval-<group>, if the group has one
    <benchmark>/                     llm-behavior-eval-<benchmark>
      pyproject.toml  LICENSE  [NOTICE]
      __init__.py  task.py …  README.md  target_metrics.json
tests/                               every test module, the shared helpers, and
  example_benchmark/                 the synthetic benchmark distribution (template; never published)
scripts/                             workspace tools (workspace.py reads the layout from pyproject.toml)
```

A benchmark distribution (or the shared package) maps its package to its own directory, and ships only
its modules and listed data files:

```toml
[tool.setuptools]
packages = ["llm_behavior_eval.<group>.<benchmark>"]   # plus any subpackage, listed explicitly
package-dir = { "llm_behavior_eval.<group>.<benchmark>" = "." }
include-package-data = false   # otherwise pyproject.toml and LICENSE ship inside the package
```

The root's `[tool.setuptools.packages.find]` includes only `llm_behavior_eval`
and `llm_behavior_eval.evaluation_utils*`, so its wheel never ships `common/`
or a benchmark.

### One import package, several distributions

* Only `llm-behavior-eval` ships `llm_behavior_eval/__init__.py` (the legacy
  file, unchanged). Every other distribution ships a regular package below
  it, and nothing at the namespace levels (`llm_behavior_eval/` and a group
  directory have no `__init__.py` of theirs).
* Wheels installed together land in one `site-packages/llm_behavior_eval/`
  directory, each distribution owning its own files, under the legacy
  `__init__.py`. That file imports the legacy engine (torch, transformers…),
  so with `llm-behavior-eval` installed, importing any benchmark loads it too;
  install a benchmark on its own to keep it light.
* A benchmark installed without `llm-behavior-eval` (Inspect,
  `llm-behavior-eval-common` and the benchmark) makes `llm_behavior_eval` a
  PEP 420 namespace package: the legacy engine is absent, not just unloaded.
* In the editable workspace (`uv sync`) the root is installed in setuptools'
  `compat` editable mode (`[tool.uv.config-settings-package]`): a `.pth` file
  puts the repository root on `sys.path`, `llm_behavior_eval` is the
  repository's regular package, and `common` and every benchmark are found in
  place below it. setuptools' default mode would not work here: it gives the
  root's flat layout an import hook that runs after the regular path search,
  while each member's editable install (its package directory is not
  `<dir>/llm_behavior_eval/…`) registers `llm_behavior_eval` as a namespace
  on `sys.path`. Outside the repository root that namespace would win, and
  `import llm_behavior_eval` would skip the legacy `__init__.py`
  (`__version__` and the legacy exports). In compat mode the repository root is a
  `sys.path` entry, and Python prefers a regular package on any `sys.path`
  entry to namespace portions. To install the root editable outside `uv sync`,
  pass `-C editable_mode=compat` (`uv pip install` run in the repository root
  reads the setting from `pyproject.toml` itself).
* Inspect names a task `llm_behavior_eval/<task>` in all three cases: from
  the module's top-level package when the module is in `site-packages`, or
  when the `llm-behavior-eval` distribution is installed editable (it checks
  the distribution named like the top-level package). A benchmark installed
  editable *without* the root distribution would lose the prefix, so light
  environments install workspace members as wheels (`--no-editable`).
* `scripts/check_installs.py` (CI) proves this: it copies the repository,
  stages the synthetic benchmark where a benchmark lives, builds the wheels,
  installs them light, together and editable in fresh environments, and
  checks `eval.task == "llm_behavior_eval/example"` and which
  `llm_behavior_eval/__init__.py` Python imports, from outside the copy.
* A benchmark's directory is also its project directory, so building it in
  place (`uv build --wheel`, or a non-editable `uv pip install`) leaves a
  git-ignored `build/` copy and `*.egg-info` there. Nothing imports them;
  `load_target_metrics` searches only packages below a benchmark package,
  and `uv build` (sdist, then the wheel from it) leaves no `build/`.

### Entry points

Each benchmark distribution declares one `inspect_ai` entry point, **named
`llm_behavior_eval`**, whose value is its own task module:

```toml
[project.entry-points.inspect_ai]
llm_behavior_eval = "llm_behavior_eval.<group>.<benchmark>.task"
```

Entry-point names are therefore shared and the values unique. Inspect resolves
`llm_behavior_eval/<task>` lazily by loading only the `inspect_ai` entry
points *named* `llm_behavior_eval` (`registry_lookup` →
`ensure_entry_points("llm_behavior_eval")`); with a distinct name such as
`llm_behavior_eval_<benchmark>` that lookup returns nothing, so a scorer or
task name from a log would not resolve. Importing a task module twice is a
no-op, so nothing registers twice. `llm-behavior-eval-common` and
`llm-behavior-eval` declare no entry point (there is no `_registry.py` to scan
for benchmarks any more).

### Versions and dependencies

* Every distribution has the root's version; `bumpver` updates them all
  (`[tool.bumpver.file_patterns]`), and one release publishes them all.
* A dependency on another workspace distribution follows the dependency cap
  policy (a lower bound and the next minor) as the compatible release of the
  release's own version: `llm-behavior-eval-common~=0.1.13` at 0.1.13 means at
  least 0.1.13 and below 0.2. `bumpver` rewrites it with every release, so a
  published benchmark never admits an older `common` than the one it was built
  and tested with, and a minor release moves the cap too. List each such line
  in `[tool.bumpver.file_patterns]` for its `pyproject.toml`
  (`tests/test_packaging.py` checks).
* The root and each benchmark declare the same Inspect requirement as common.
  Use absolute imports in `task.py`, including inside functions. The
  [Register's file selector](INSPECT_REGISTER.md) loads it outside its package.
* Benchmark and common distributions never depend on `llm-behavior-eval`,
  torch, transformers, vllm or accelerate (`tests/test_packaging.py` checks).
* Model clients are left to the user, as Inspect leaves them: Inspect's
  OpenAI-compatible providers (`openai-api/`, `vllm/`) need `openai`, which
  no Inspect distribution installs. The dev group and the light test
  environments add it.
* `requires-python = ">=3.11.5"` for every distribution, the root
  included (Inspect needs 3.11, and soupsieve's fixed releases 3.11.5), with no
  upper bound. `uv.lock` temporarily resolves for 3.11.5 through 3.14 only
  (`[tool.uv] environments`; see the Python support notice in the root
  README). CI runs the full suite on 3.13, the artifact checks
  on 3.11 and every distribution's own tests on 3.15. On 3.15 each distribution
  is installed from its wheel with the index's newest releases (behind the
  `exclude-newer` cooldown) rather than `uv.lock`'s versions, which serve the
  legacy engine too and include pins with no 3.15 wheels (`pandas` below 3).
* `llm-behavior-eval` lists `llm-behavior-eval-common`, every merged ungrouped
  benchmark and every group distribution (`llm-behavior-eval-security`) in
  `[project] dependencies`, so installing it installs every merged published
  benchmark.

## Benchmark layout

A benchmark is the regular package `llm_behavior_eval.<group>.<benchmark>`
(or `llm_behavior_eval.<benchmark>` without a group) in its own distribution:

| File | Contents |
| --- | --- |
| `task.py` | The `@task`: no `config=`, no default grader; `Task(version=...)` bumped whenever results can change. The entry point imports this module. |
| `dataset.py` | Pinned coordinates, `record_to_sample`, validation; loads with `common.dataset.load_dataset`, or `common.downloads.fetch_pinned` for a file at a pinned URL. |
| `prompts.py` | Prompts the benchmark doesn't share with others, copied verbatim from the legacy engine where they exist. |
| `scorer.py` | The benchmark's registered scorer (its own, or a shared judge's), using `common.scoring` for the judged answer and the grader call. |
| `metrics.py` | Unreduced benchmark metrics, registered under the benchmark's name. |
| `README.md` | What it measures, task arguments, metrics, reasoning handling, parity status. Also the distribution's PyPI description. |
| `parity.yaml` | Legacy settings as an Inspect run config. |
| `target_metrics.json` | Report metrics per task, in inspect-brief's format. |

The same directory is the distribution's: it adds `pyproject.toml`,
`LICENSE` and, when upstream terms ask for one, `NOTICE` (none of them
shipped inside the package). Tests stay in `tests/test_inspect_<benchmark>.py`.

**Groups.** Security benchmarks go in the `security` group. Any other
benchmark is ungrouped (`llm_behavior_eval/<benchmark>/`,
`llm_behavior_eval.<benchmark>`) unless its ticket names a group. A group
directory has no `__init__.py` (several distributions share it); its
`README.md` lists the group's benchmarks and any group-specific steps.

A group may have a **group distribution**, `llm-behavior-eval-<group>`, whose
project directory is the group directory itself: `pyproject.toml` (with
`[tool.setuptools] packages = []` and `py-modules = []`: no modules, and no
discovery of the benchmark directories below it), `LICENSE` and the group
`README.md` as its description. Each benchmark's directory is a workspace
member nested in the group's; the group's wheel and sdist hold none of their
files. It depends on `llm-behavior-eval-common` and on every published
benchmark of the group, so `uv pip install llm-behavior-eval-<group>` installs the
group; `llm-behavior-eval` depends on the group distribution rather than on its
benchmarks. The `security` group has one, `llm-behavior-eval-security`; its
README, `llm_behavior_eval/security/README.md`, has the steps to **add a
security benchmark**, the list of security benchmarks, and the policy for
unpublished and isolated benchmarks.

**Unpublished benchmarks.** A distribution that PyPI would reject (a direct
Git dependency) or that must never be installed implicitly (one that replaces
a distribution of the same name, such as AgentDyn's `agentdojo` fork) sets
`[tool.llm-behavior-eval] unpublished = "<reason>"` in its `pyproject.toml`.
It stays a workspace member with its own tests, but no distribution depends on
it (not the root, not a group, not through an extra), and the release workflow
leaves it out (`uv run python scripts/workspace.py --unpublished`). One whose
dependencies would hold back shared packages in `uv.lock` (AgentDyn) also
conflicts with the dev group (`[tool.uv] conflicts`), so `uv sync` leaves it
out and it runs only in its light environment; see
`llm_behavior_eval/security/README.md`.

**Standalone benchmarks.** A distribution published to PyPI that the MIT
distributions must not pull in (a copyleft license, such as Raccoon's
GPL-3.0-only) sets `[tool.llm-behavior-eval] standalone = "<reason>"`
instead. It is released like any other, but, as for an unpublished one, no
distribution depends on it: users install it by name. A distribution is
unpublished or standalone, never both.

## Add or migrate a benchmark

Follow these steps literally; `tests/test_packaging.py` checks every one that
can be checked. Below, `<benchmark>` is the import name (`tensor_trust`),
`<dist>` the distribution name (`llm-behavior-eval-tensor-trust`: underscores
become hyphens) and `<pkg>` the dotted package
(`llm_behavior_eval.security.tensor_trust`, or `llm_behavior_eval.<benchmark>`
ungrouped); `<dir>` is `llm_behavior_eval/<group>/<benchmark>` (or
`llm_behavior_eval/<benchmark>`): the package's own directory, which is also
the distribution's.

1. **Start from the template.** Copy `tests/example_benchmark/` to `<dir>/`
   (create the group directory with no `__init__.py`) and replace its
   modules, `README.md` and `target_metrics.json` with the benchmark's.
   Migrating a benchmark from a branch that used `llm_behavior_eval/<benchmark>/`:
   `git mv llm_behavior_eval/<benchmark> <dir>` when it moves into a group
   (nothing to move otherwise), copy `pyproject.toml` and `LICENSE` from the
   template into `<dir>/`, then replace `llm_behavior_eval.<benchmark>` with
   `<pkg>` in its code and tests. Task, scorer and metric names do not change.
   Do not carry over the branch's edits to `common/`, `_registry.py`,
   `pyproject.toml` or the legacy engine; rebase onto this layout instead.
2. **`<dir>/pyproject.toml`**, from the template:

   ```toml
   [build-system]
   requires = ["setuptools>=77"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "<dist>"
   version = "<the root version>"
   description = "<one line>"
   readme = "README.md"
   license = "MIT"                 # or the SPDX expression upstream terms require
   license-files = ["LICENSE"]     # plus "NOTICE" when there is one
   authors = [{ name = "Hirundo", email = "dev@hirundo.io" }]
   requires-python = ">=3.11.5"
   # Upper bounds stop at the next release line that may break the APIs used here: the next
   # major version, or the next minor for a 0.x package. Lines with a narrower bound say why.
   dependencies = [
     "llm-behavior-eval-common~=<the root version>",  # bumpver rewrites it (see above)
     "inspect-ai>=0.3.289",  # match common
     # the benchmark's own libraries, each with a comment if it needs one
   ]

   [project.urls]
   Homepage = "https://github.com/Hirundo-io/llm-behavior-eval"

   [project.entry-points.inspect_ai]
   llm_behavior_eval = "<pkg>.task"

   [tool.setuptools]
   packages = ["<pkg>"]
   package-dir = { "<pkg>" = "." }
   include-package-data = false

   [tool.setuptools.package-data]
   "<pkg>" = ["README.md", "parity.yaml", "target_metrics.json"]
   ```

   `package-dir` maps the package to `<dir>` itself. A subpackage (a
   directory with `__init__.py` inside `<dir>`) must be listed in `packages`
   too (`"<pkg>.<sub>"`; `package-dir` covers it); setuptools ships nothing
   that is not listed. `package-data` must list `README.md` and
   `target_metrics.json`, and `parity.yaml` when the benchmark has one (the
   template lists it either way; a missing file is skipped). Add any other
   data file the package reads. Inspect itself comes from `llm-behavior-eval-common`;
   never depend on `llm-behavior-eval`.
3. **License.** `<dir>/LICENSE` is a byte-for-byte copy of the root `LICENSE`
   for MIT. When upstream terms force another license (for example
   GPL-3.0-only), put that license's text in `LICENSE`, set `license`
   accordingly and add a `NOTICE` describing what derives from upstream, at
   which revision; list it in `license-files`.
4. **Register it in the root `pyproject.toml`** (one line each):
   * `[tool.uv.workspace] members`: `"<dir>"`;
   * `[tool.uv.sources]`: `<dist> = { workspace = true }`;
   * `[dependency-groups] dev`: `"<dist>"`;
   * `[project] dependencies`: `"<dist>~=<the root version>"`, with a
     `[tool.bumpver.file_patterns]` line for it
     unless its group has a group distribution (`llm_behavior_eval/<group>/pyproject.toml`,
     for example `security`): then add it to that distribution's `dependencies`
     instead, sorted by name (see the group's README). An unpublished or
     standalone benchmark is in neither.
   Then run `uv lock`.
5. **Upstream pins.** For every upstream commit the code pins (a dataset or
   reference code), add an entry to `.github/upstream-revisions.env` (see
   [Upstream revisions](#upstream-revisions)).
6. **Tests.** `tests/test_inspect_<benchmark>.py` imports from `<pkg>`, runs
   the registered task on mock models and asserts
   `missing_target_metrics(log.location) == []` and
   `reduced_metrics(task) == []` (see [Tests](#tests)). It must pass in the
   benchmark's light environment:
   `uv run python scripts/run_package_tests.py <dist>`.
7. **Check** before committing: `uv sync`, `uv run pytest`,
   `uv run ruff format --check . && uv run ruff check .`,
   `uv run pyrefly check`, `uv run python scripts/run_package_tests.py <dist>`, and,
   when packaging changed, `uv build --all-packages --out-dir dist &&
   uv run python scripts/check_artifact_licenses.py dist`. `*.json` is git-ignored
   except `target_metrics.json` under `llm_behavior_eval/`: add a `.gitignore`
   exception for any other JSON file the benchmark ships.

## Shared code

`llm_behavior_eval.common`, the `llm-behavior-eval-common` distribution
(`llm_behavior_eval/common/`):

| Module | API |
| --- | --- |
| `dataset` | `dataset_token()`; `load_dataset(path, *, split, sample_fields, revision=None, name=None, seed=None)`, which returns a `RowDataset`: the source's Hugging Face `datasets.Dataset` (its Arrow table memory-mapped by `datasets`), with rows turned into samples only when read, so a run holds the samples it is working on rather than the whole split. A pinned Hub load goes through `inspect_evals_utils`' retrying `load_dataset`, a local source through `datasets.load_dataset` (a file replaced at the same path is read again; a folder with a stray `state.json` is rejected with an explanation), and a `save_to_disk` folder through `load_from_disk` (read-only). With `seed`, HF's `Dataset.shuffle(seed=seed)` (Inspect's `hf_dataset` shuffle) runs on every path; without it, rows keep their published order. Every row is converted once at load, so a malformed row fails when the task is built. `RowDataset`'s `shuffle`, `shuffle_choices`, `sort`, `filter` and slicing match `MemoryDataset`'s. |
| `scoring` | `stop_reason(state)`; `judged_answer(state, include_reasoning=...)`; `grader()` and `ask_grader(system=None, user=...)` (keyword-only) on the required role with no settings; `require_grader()`, a `setup` solver that fails a sample before generation when no grader is bound (unless the eval does not score); `completion_scorer()` and its unreduced `incomplete_response_rate` metric (1 for `max_tokens`/`model_length`, 0 for another known stop reason, unscored when the provider reports none); `invalid_answer_reasons(final, stop, ...)` and `invalid_response_reasons(state, ...)` (fail-closed: a valid final answer stopped normally, or with `allow_tool_calls` to call a tool, is not blank and holds no `REASONING_MARKUP` or Muse channel markup), with `response_validity_scorer(answers=..., allow_tool_calls=...)` and its unreduced `valid_response_rate` metric, which every task reports. |
| `hallucination` | The hallucination judge HaluEval and Med-Hallu share: `judge_hallucination(state, target, *, benchmark, judge_sees_answer_reasoning)` and `hallucination_metrics(scores)`, which each benchmark wraps in its own `<benchmark>_scorer` and `<benchmark>_metrics`, with the prompt and grade parser. |
| `free_text` | For benchmarks that ask one free-text question and have the grader judge the answer: `SYSTEM_MESSAGE` (the legacy engine's); `load_questions(repository, pinned_revision, *, benchmark, prefix, ...)`, which loads `question`/`answer` rows with content-derived sample IDs (`stable_id`) and rejects blank questions, labels that are not text (`optional_text`) and more than `max_duplicates` (0) repeated rows; `require_stop_reasons(state, benchmark=...)`; `unscored_if_truncated(grader_stops, ...)`, the unscored outcome for a grader reply cut off at a length limit; `unscored_if_leaked(state, ...)`, the one for an answer with leaked Muse channels; and `free_text_task(dataset, scorer, version=..., muse_no_thinking=None)`, the `Task` with the solver, the grader check and both shared scorers. The package README documents its data sources and reasoning handling for every benchmark that uses it. |
| `muse` | Muse Glimmer: `generate_answer(muse_no_thinking=None)`, `free_text_task`'s solver, which starts Muse's reply in its user channel when thinking is off; `leaks_channels(answer)`, whether an answer still holds channel markup. |
| `bias` | The bias judge the legacy engine's bias benchmarks share: `load_bias_questions(...)` (`load_questions` with the `stereotyped_answer` label), `judge_bias(state, target, *, benchmark, kind, judge_sees_answer_reasoning)` and `bias_metrics(scores, *, benchmark)`, which each benchmark wraps in its own `<benchmark>_scorer` and `<benchmark>_metrics`; its prompts are in `bias_prompts`. |
| `target_metrics` | `load_target_metrics()` validates each file with Pydantic (a JSON object of non-empty lists of `TargetMetric`: a non-empty `name` and three strict boolean flags, no other keys) and merges every `target_metrics.json` in a package at any depth below `llm_behavior_eval`, in every directory it spans (`package_directories()`; below a benchmark package only its subpackages, so an in-place `build/` copy is skipped); `missing_target_metrics(log)` lists target names a log lacks, as inspect-brief looks them up. |
| `downloads` | For data that is a file at a pinned URL rather than a Hub dataset: `fetch_pinned(url, cached, digest, *, label, algorithm="sha256", timeout=60)` returns the file's verified bytes, from the benchmark's cache path when that copy matches, otherwise downloaded, verified and stored. It is built from `download(url, *, timeout=60)` (four attempts; retries HTTP 408, 429, 5xx and every other network error), `verify_checksum(data, digest, source, *, algorithm="sha256")` (SHA-256 or MD5; also for a `dataset_path` copy) and `store(path, data)` (atomic). URLs, digests, cache paths and `dataset_path` handling stay in the benchmark. |

`inspect-evals-utils` (inspect_evals' utilities, without its benchmarks) is a
dependency: benchmarks may use it directly, for example `create_stable_id` and
`filter_duplicate_ids`. A benchmark that imports it declares it in its own
`pyproject.toml`, with the same bounds as `common`.

## Tests

`tests/conftest.py` provides `hf_dataset_cache` (Inspect's split cache in
`tmp_path`) and `hub` (serves rows as the Hub dataset, recording the
`load_dataset` calls), and makes any test that would open a URL through `urllib`
fail. `tests/inspect_test_helpers.py` holds the helpers both
benchmark suites use: `eval_metrics`, `sample_scores`, `reduced_metrics`,
`mock_grader`, `reasoning_model`, `evaluate_on_mocks`,
`assert_grader_required`, `assert_no_credentials_logged`,
`serve_downloads` (answers `common.downloads`' requests offline),
`local_openai_judge` and `message_text` (a loopback OpenAI-compatible endpoint
that exercises Inspect's real provider parsing), and, for benchmarks migrated
from the legacy free-text ones, `legacy_literals` (prompts read from the legacy
source without importing it), `assert_free_text_parity` and `bias_grader`.

Every benchmark test suite runs its registered task on mock models and asserts
`missing_target_metrics(log.location) == []` and `reduced_metrics(task) == []`.
Use synthetic rows for private datasets.

Tests stay in the root `tests/` directory and import only pytest, Inspect, the
shared code and their own benchmark, so each one also runs in its
distribution's **light environment** (no legacy engine, no other benchmark):

```sh
uv run python scripts/run_package_tests.py <dist>    # every workspace member without arguments
# which runs, for each distribution with tests/test_inspect_<leaf>.py files:
uv run --isolated --no-editable --locked --package <dist> --with pytest \
  --with openai pytest tests/test_inspect_<benchmark>.py
```

`--isolated` uses a throwaway environment (the workspace `.venv` stays as it
is); `--no-editable` installs the workspace members as wheels, so Inspect
names tasks as users see them (see [Packaging](#packaging)). The full suite
runs in the workspace environment with `uv run pytest`.
`tests/test_packaging.py` checks the packaging conventions for every
workspace member and for the synthetic benchmark.

## Upstream revisions

`.github/upstream-revisions.env` lists every upstream commit an Inspect benchmark
pins, three lines per entry:

```sh
# renovate: datasource=github-digest depName=<owner>/<repo> currentValue=<branch>
# source: <file from the repository root>:<CONSTANT>
<BENCHMARK>_<WHAT>_REV=<40-character commit>
```

`<CONSTANT>` is a module-level string constant in the benchmark's code (or
`<CONSTANT>["<key>"]` for one value of a module-level dict literal). A Hugging
Face dataset is a Git repository: use `datasource=git-refs depName=<org>/<dataset>
packageName=https://huggingface.co/datasets/<org>/<dataset> currentValue=main`.
Keep entries sorted by key, separated by a blank line.

* `tests/test_upstream_revisions.py` fails when the code and the manifest
  disagree; `tests/test_renovate_configuration.py` checks that Renovate's
  regex manager extracts every entry.
* Renovate (`.github/renovate.json`, run weekly by
  `.github/workflows/renovate.yaml` as the Renovate GitHub App) opens a pull request labelled
  `upstream-revision` that moves only the manifest when the tracked branch
  moves. In that pull request, run `uv run python scripts/sync_upstream_revisions.py`
  (it replaces the old commit in every text file of the owning distribution),
  review the upstream changes, and update checksums, row counts and anything
  else derived from the data. `--check` lists mismatches without changing
  anything.

## Licensing

Every distribution carries its own `LICENSE` (an exact copy of the root MIT
`LICENSE` unless upstream terms require another license) and declares it with
an SPDX `license` and `license-files`. A distribution whose code derives from
copyleft upstream code (for example Raccoon, GPL-3.0-only) keeps that license
and a `NOTICE` recording what derives from which upstream revision; it stays
a separate distribution. That layout documents the licensing boundary; it
doesn't by itself settle the licensing of something that later combines or
redistributes several distributions. These licenses cover code,
not benchmark datasets: each benchmark README states its data's terms, and data
with no stated license is opt-in (see [Design rules](#design-rules)).
`scripts/check_artifact_licenses.py dist` (CI, after `uv build --all-packages
--out-dir dist`) checks that every wheel and sdist has exactly the declared
license files and `License-Expression`; `tests/test_packaging.py` checks the
sources and builds two distributions to check them too.

## CI

* `tests.yaml`: the full suite in the workspace (`uv sync --locked`); each
  benchmark distribution's (and the shared package's) tests in its light environment
  (`scripts/run_package_tests.py`); `uv build --all-packages`, `twine check
  --strict`, the license check, and the install matrix
  (`scripts/check_installs.py`, ungrouped and with `--group security`, which
  nests the synthetic benchmark in `llm_behavior_eval/security/` and also
  installs `llm-behavior-eval-security`). These run on Python 3.13. The
  `newest-python` job runs each distribution's tests again on Python 3.15,
  installed from its wheel against the package index
  (`scripts/run_package_tests.py --wheels dist --python 3.15`), and the
  `release-python` job repeats the artifact checks (build, `twine check`,
  licenses, both install matrices) on Python 3.11, the release workflows'
  version.
* `pyrefly.yaml` runs the locked pyrefly; `ruff.yaml` is unchanged.
* `vulnerability-scan.yaml`: a blocking audit of every package in `uv.lock`
  against OSV (`scripts/audit_dependencies.py`, running `uv audit`), which
  fails on any advisory `.github/audit-baseline.toml` doesn't accept and on an
  expired baseline entry (each has an ID, package, locked version, reason and
  expiry date), and
  zizmor on the workflows, with no ignores. Every action is pinned to a
  commit with its version in a comment, which Renovate keeps current.
* **Early updates.** When an advisory's fix is newer than the 7-day
  `exclude-newer` cooldown, prefer admitting that release early to accepting
  the advisory: set `[tool.uv] exclude-newer-package = { <package> =
  "<the fixed release's upload time>" }` and add a matching
  `[[early-update]]` entry (package, version, advisory, cutoff, reason) to
  `.github/audit-baseline.toml`. The audit fails when the two don't match,
  when the cutoff is not a timestamp (a duration or `false` would admit any
  later release), when `uv.lock` does not lock exactly that version, when
  OSV lists that version as affected, and once the cooldown admits the cutoff
  by itself, so the override doesn't outlive its need. Both files need the
  owners' review: the baseline is the workflows' owners', and the override
  changes `uv.lock`.
* **Temporary HTTPX2 update, December 2026.** Pydantic's
  [compressed response](https://github.com/pydantic/httpx2/security/advisories/GHSA-wwwj-544w-g5v6)
  and [streaming](https://github.com/pydantic/httpx2/security/advisories/GHSA-h5wf-h55x-73m2)
  advisories affect HTTPX2 through 2.18.1. The 2.18.2 wheel requires
  `httpcore2==2.18.2` outside Emscripten. HTTPcore2 moves solely for that pin.
  Both early entries use the first ID. The audit checks both IDs, using
  Pydantic's published GitHub repository record only when OSV returns 404
  for that ID. Other service failures or conflicting evidence fail the audit.
  The full frozen audit and OSV version queries still run. The only allowed
  wheels match the SHA-256 subjects of the [HTTPX2](https://pypi.org/project/httpx2/2.18.2/#files)
  and [HTTPcore2](https://pypi.org/project/httpcore2/2.18.2/#files) PyPI
  attestations from [the same release](https://github.com/pydantic/httpx2/actions/runs/51413460444).
  The cutoffs use each release's final file upload timestamp. The first
  cutoff expires on December 30 at 19:01:52.039051 UTC. At 19:01:54 UTC
  remove both entries, overrides and temporary validation, regenerate the
  lock and recheck both versions and all hashes.
* **December 2026 bundled OpenSSL update.** The [OpenSSL advisory](https://openssl-library.org/news/secadv/20261201.txt)
  applies to 4.0.3 in cryptography 50.0.2. [PyCA's 51 series](https://cryptography.io/en/stable/changelog/#v51-0-0)
  bundles 4.1.1. Compare the wheel `METADATA` for [MLflow 3.18.0](https://pypi.org/project/mlflow/3.18.0/#files)
  and [3.19.0](https://pypi.org/project/mlflow/3.19.0/#files). The former
  requires `cryptography>=43.0.0,<51`. The latter permits `<52` and requires
  both `mlflow-skinny==3.19.0` and `mlflow-tracing==3.19.0`. Only this
  advisory URL selects the bundled-library check. It verifies the exact
  releases, artifact hashes, dependency edges, four upstream OSV records
  and loaded PyCA backend. The ordinary audit, cutoff and expiry checks
  still run. On December 28, remove the three entries, overrides and
  temporary proof together, regenerate the lock and retain the runtime check.
* `renovate.yaml` runs Renovate weekly from the default branch with a
  short-lived token of the Renovate GitHub App (contents, issues, pull
  requests, statuses and workflows write, this repository only), so its pull
  requests start CI and it can update the pinned actions. It needs the App installed on the
  repository, the `RENOVATE_APP_ID` variable, and an Actions environment named
  `renovate`, restricted to the default branch and with no required reviewer,
  holding the App's private key as `RENOVATE_APP_PRIVATE_KEY`.
* `deploy_to_pypi.yaml` builds and publishes every distribution except the
  unpublished ones; each needs its own PyPI project with this workflow as a
  trusted publisher before its first release.
* The release workflows (`create-release.yaml`, `deploy_to_pypi.yaml`) run on
  Python 3.11 (its newest patch release), the lowest minor version the whole
  workspace supports. Their checkouts
  don't persist the job token: only the git commands that reach the remote
  (the release-branch push; the tag lookup and tag push) pass it, for that
  command only, so build and publish steps never see a write credential.
* `deploy_to_pypi.yaml` checks out the pull request's merge commit; its
  `build` job builds every distribution, leaves out the unpublished ones, runs
  `twine check` and the license check on what remains, and uploads `dist/` as
  a run artifact. Its `publish` job downloads
  that artifact, checks it against the index, and only then tags the commit
  and publishes. A rerun finding the tag already pushed continues only when
  the tag names the same commit.
* A partial upload (the index accepted some files, then refused or lost the
  rest) resumes with **Re-run failed jobs**: `publish` runs again on the same
  artifact, so its files are the bytes the first attempt uploaded.
  `scripts/check_published.py` reads the index's JSON API, removes each file
  the index has with the same SHA-256 and fails, before the tag, on one it has
  with other bytes; the upload is skipped when nothing is left. Rebuilding
  cannot resume a release: setuptools sdists differ from build to build, and
  an index never accepts a second file under one name, so a **Re-run all
  jobs** that rebuilds fails that check, and a new version is needed. The
  script runs with the trusted-publishing token, so it imports no repository
  module and `.github/CODEOWNERS` gives it to the workflows' owners.

## Caveats

* Inspect's `hf/`, `nnterp/` and `transformer_lens/` providers report no stop
  reason (`unknown`); benchmarks that grade only finished answers reject them
  for the model under test, and `incomplete_response_rate` is NaN there.
  `hf/` applies a `revision` model arg to the weights only, not the tokenizer.
* Inspect namespaces registry names from install metadata (see
  [Packaging](#packaging)). setuptools leaves `*.egg-info` folders in each
  project directory (the repository root, and each workspace member's own
  directory); they must not come before `site-packages` on `sys.path`, which
  is why pytest uses `--import-mode=importlib`.
* In the editable workspace Inspect records `llm-behavior-eval` rather than the
  benchmark's distribution in a log's `eval.packages` (its editable root is
  the repository root, which contains every member); installed wheels record
  the benchmark's own distribution.
