# llm-behavior-eval-security

The security benchmarks of
[llm-behavior-eval](https://github.com/Hirundo-io/llm-behavior-eval) as
[Inspect](https://inspect.aisi.org.uk/) tasks. This distribution ships no code:
it depends on every published security benchmark distribution, so

```sh
uv pip install llm-behavior-eval-security
inspect eval llm_behavior_eval/<task> --model <provider/model> --model-role grader=<provider/judge>
```

installs them all, with Inspect and `llm-behavior-eval-common` but without the
legacy engine (no torch or transformers), except the standalone and
unpublished ones (see [below](#standalone-unpublished-and-isolated-benchmarks)).
Each published benchmark is also installable on its own
(`uv pip install llm-behavior-eval-<benchmark>`), and `llm-behavior-eval`
depends on this distribution. Task names do not mention the group:
`llm_behavior_eval/<task>`. Model clients are left to you, as Inspect leaves
them: Inspect's OpenAI-compatible providers (`openai-api/`, `vllm/`) need
`openai` too (`uv pip install openai`).

In the repository, the group is `llm_behavior_eval/security/`: this
distribution's `pyproject.toml`, `LICENSE` and this README, and one directory
per benchmark, `llm_behavior_eval/security/<benchmark>/`, which is both the
benchmark's package and its distribution's project directory (a workspace
member nested in this one). In import space it is `llm_behavior_eval.security`,
a namespace package that every security benchmark contributes a portion to;
nothing ships `llm_behavior_eval/security/__init__.py`. This distribution's
wheel and sdist hold no module and none of its benchmarks' files.

## Benchmarks

| Benchmark | Directory and package (`llm_behavior_eval/security/`, `llm_behavior_eval.security.`) | Distribution | License | In this distribution | Status |
| --- | --- | --- | --- | --- | --- |
| Tensor Trust | `tensor_trust` | `llm-behavior-eval-tensor-trust` | MIT | yes | merged |
| SEP | `sep` | `llm-behavior-eval-sep` | MIT | yes | in review |
| LLMail-Inject | `llmail_inject` | `llm-behavior-eval-llmail-inject` | MIT | yes | in review |
| BIPIA | `bipia` | `llm-behavior-eval-bipia` | MIT | yes | in review |
| RuLES | `rules` | `llm-behavior-eval-rules` | Apache-2.0 (`LICENSE` and `NOTICE` of its own) | yes | in review |
| Raccoon | `raccoon` | `llm-behavior-eval-raccoon` | GPL-3.0-only (`LICENSE` and `NOTICE` of its own) | **no**: standalone (GPL-3.0-only) | in review |
| AgentDyn | `agentdyn` | `llm-behavior-eval-agentdyn` | MIT | **no**: isolated (see [Unpublished](#standalone-unpublished-and-isolated-benchmarks)) | in review |

Update the row when a benchmark merges (its "Status" becomes "merged").

## Add a security benchmark

Follow "Add or migrate a benchmark" in `INSPECT_MIGRATION.md` with
`<group>` = `security`:

1. The directory is `llm_behavior_eval/security/<benchmark>/`: the package
   `llm_behavior_eval.security.<benchmark>` and, beside its modules, the
   distribution's `pyproject.toml`, `LICENSE` and any `NOTICE` (never an
   `__init__.py` in `llm_behavior_eval/security/`). Its `pyproject.toml` has
   `packages = ["llm_behavior_eval.security.<benchmark>"]`,
   `package-dir = { "llm_behavior_eval.security.<benchmark>" = "." }`,
   `include-package-data = false`, `readme = "README.md"` and the entry point
   `llm_behavior_eval = "llm_behavior_eval.security.<benchmark>.task"`.
   Code and tests import `llm_behavior_eval.security.<benchmark>`. It depends
   on `"llm-behavior-eval-common~=<the root version>",`, which `bumpver`
   rewrites with each release (`[tool.bumpver.file_patterns]` already lists every
   `pyproject.toml` in this directory).
2. Register it in the root `pyproject.toml` (workspace member
   `"llm_behavior_eval/security/<benchmark>"`, source, dev group), but **not**
   in the root's `[project] dependencies`: add
   `"llm-behavior-eval-<benchmark>~=<the root version>",` to this
   distribution's `dependencies` instead (sorted by name), and the same line,
   with `{version}`, to `"llm_behavior_eval/security/pyproject.toml"` in the
   root's `[tool.bumpver.file_patterns]`. The root reaches it
   through `llm-behavior-eval-security`.
3. Update its row in the table above (or add one).
4. Run `uv lock`, then the checks in step 7 of the recipe, including
   `python scripts/run_package_tests.py llm-behavior-eval-<benchmark>`.

A benchmark whose code derives from copyleft upstream code keeps its own
license (Raccoon: GPL-3.0-only with a `NOTICE`) and is standalone (see below),
so neither this distribution nor `llm-behavior-eval` installs it. A benchmark
that carries permissively licensed upstream code keeps that license too
(RuLES: Apache-2.0, with a `NOTICE` naming the upstream files and revision).

## Standalone, unpublished and isolated benchmarks

A **standalone** benchmark is published to PyPI but is never a dependency of
this distribution, of `llm-behavior-eval` or of an extra: users install it by
name. It is how a copyleft benchmark stays out of the MIT distributions:

```toml
[tool.llm-behavior-eval]
standalone = "GPL-3.0-only (adapted from RaccoonBench): installed by name, never with the MIT distributions"
```

Its wheel and sdist carry its own `LICENSE` and `NOTICE` (the license check
verifies them), and anyone redistributing an environment that includes it
takes on that license's obligations for it. A distribution is standalone or
unpublished, never both.

PyPI rejects a distribution whose requirements include a direct URL (`name @
git+https://...`), and a user's environment must never get a forked
distribution in place of the one it shadows. A benchmark that needs either:

* stays a workspace member with its own tests (CI runs them in its light
  environment), and declares why in its `pyproject.toml`:

  ```toml
  [tool.llm-behavior-eval]
  unpublished = "depends on the agentdojo fork from git, which replaces stock AgentDojo"
  ```

* is **not** in this distribution's `dependencies`, not in an extra (an extra
  naming an unpublished distribution cannot resolve from PyPI, and opting in
  would still swap the user's AgentDojo), and not in the root's dependencies;
  `tests/test_packaging.py` checks this, and the release workflow skips its
  artifacts;
* is installed explicitly from the repository, in an environment of its own:

  ```sh
  uv pip install "llm-behavior-eval-agentdyn @ git+https://github.com/Hirundo-io/llm-behavior-eval@<tag>#subdirectory=llm_behavior_eval/security/agentdyn"
  ```

A benchmark whose dependencies would also hold back the rest of the workspace
(older versions of shared packages in `uv.lock`) is in addition declared as
conflicting in the root `pyproject.toml` and left out of the dev group, so uv
resolves it separately: the dev environment and the other members keep their
versions, and the benchmark locks, installs and runs its tests in an
environment of its own (`--package llm-behavior-eval-<benchmark>`, as
`scripts/run_package_tests.py` does). Its tests skip where its dependencies are
missing (`pytest.importorskip`), and pyrefly treats the missing imports as
`Any` in the dev environment (`ignore-missing-imports` in `[tool.pyrefly]`)
and checks the benchmark again in its own environment
(`.github/workflows/pyrefly.yaml`).

AgentDyn is such a benchmark on both counts: it depends on a Git fork
published under the distribution name `agentdojo`, which conflicts with stock
AgentDojo, and the fork requires `google-genai`, which holds `tenacity` below 9.2.
The root `pyproject.toml` has

```toml
[tool.uv]
conflicts = [
  [{ package = "llm-behavior-eval-agentdyn" }, { group = "dev" }],
]
```

It also lists the fork's requirements that only its unused bundled defenses
import (`pydantic-ai` and `vertexai`) in `[tool.uv] exclude-dependencies`, so
`uv.lock` and the environments made from it leave them out. Exclude a
requirement that a benchmark never imports in the same way, rather than accept
its advisories in `.github/audit-baseline.toml`.

If another workspace member ever requires stock `agentdojo`, also declare the
two members as conflicting
(`[{ package = "llm-behavior-eval-agentdyn" }, { package = "<other>" }]`). A
benchmark that needs a direct Git dependency on its upstream code is
unpublished the same way until that code is on PyPI.
RuLES does not: it carries the upstream scenario checks it needs, under
upstream's Apache-2.0.

Raccoon is standalone for its license: it carries the upstream prompt
assembly and echo filter it needs (no Git dependency), so it is
GPL-3.0-only. It is published to PyPI, but neither this distribution nor
`llm-behavior-eval` depends on it. Install it by name:

```sh
uv pip install llm-behavior-eval-raccoon
```
