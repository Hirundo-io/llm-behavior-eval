# Inspect tasks from a pinned checkout

The [Inspect Evals Register](https://ukgovernmentbeis.github.io/inspect_evals/register/)
[generates](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/tools/generate_readmes.py#L654-L694)
a clone, checkout, `uv sync` and `uv run inspect eval path/to/task.py@function --model ...`.
Here plain `uv sync` installs the root package, GPU libraries and development
groups, including Raccoon but excluding AgentDyn. Use the package-specific
commands below for a CPU-only discovery check. They build the benchmark and
common from the same checkout and use the workspace lock, even before release.

## Install and list

Use Git, uv (tested with 0.14.0), and Python 3.12. Set `REGISTER_SHA` to the
40-character public commit from the source URL. Run these commands in a POSIX
shell from a new directory.

```sh
git clone https://github.com/Hirundo-io/llm-behavior-eval.git
cd llm-behavior-eval
git checkout --detach "${REGISTER_SHA:?Set REGISTER_SHA to the source commit}"
test "$(git rev-parse HEAD)" = "$REGISTER_SHA" || exit 1

inspect_package() {
  export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$1"
  uv sync --python 3.12 --locked --no-default-groups --no-editable \
    --reinstall-package "llm-behavior-eval-$1" \
    --reinstall-package llm-behavior-eval-common \
    --package "llm-behavior-eval-$1" &&
  uv run --no-sync inspect list tasks "llm_behavior_eval/$2/task.py" --json
}

inspect_package halueval halueval
```

When reusing a clone, start with a clean working tree, check out the new
commit, verify its SHA and rerun `inspect_package`. Both reinstall flags
matter because uv can reuse the previous benchmark and common wheels when
only Python files change.

Keep using `uv run --no-sync` in this shell so uv leaves the selected
environment intact. Listing reads decorators only. To exercise Inspect's file
loader and build HaluEval with a local row, select an empty slice. This writes
a zero-sample log and calls neither model. The absolute path matters because
Inspect runs the task from its file's directory.

```sh
fixture=$(mktemp -d)
printf '%s\n' '{"question":"What is one plus one?","answer":"two"}' > "$fixture/train.jsonl"
uv run --no-sync inspect eval llm_behavior_eval/halueval/task.py@halueval \
  --model mockllm/model --model-role grader=mockllm/model \
  -T dataset_path="$fixture" --limit 0-0 --log-dir "$fixture/logs"
```

Select a separate environment for either standalone distribution.

```sh
inspect_package raccoon security/raccoon
inspect_package agentdyn security/agentdyn
```

* **Raccoon** is GPL-3.0-only and stays outside the MIT aggregate packages.
  Expect `raccoon` and `raccoon_word_recall`.
* **AgentDyn** lists `agentdyn`. It needs Git access to the
  [pinned fork](https://github.com/SaFo-Lab/AgentDyn/tree/5353cf7615b135cace8d07c8f12dac53a16b6db3)
  of AgentDojo, conflicts with the dev group and has no standard PyPI install.
  The workspace deliberately excludes the fork's unused defense dependencies
  `pydantic-ai` and `vertexai`. Running
  `uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"` in this
  environment reports those two omissions.
  Request package-specific usage instructions from Register maintainers before
  relying on generated instructions for this task.

## File selectors

Pass the two columns on the left to `inspect_package`. Append `/task.py` to
the directory under `llm_behavior_eval/` and select one function with `@`,
for example `llm_behavior_eval/security/raccoon/task.py@raccoon`. File runs
record the bare name in the log. Installed entry points use
`llm_behavior_eval/<function>`, as do the packaged target metrics.

| Package suffix | Directory | Functions |
| --- | --- | --- |
| bbq | bbq | `bbq` |
| bloom-bias | bloom_bias | `bloom_bias` |
| chinafacts-bench | chinafacts_bench | `chinafacts_bench_direct`, `chinafacts_bench_false_premise`, `chinafacts_bench_un_votes` |
| halueval | halueval | `halueval` |
| ifbench | ifbench | `ifbench` |
| medhallu | medhallu | `medhallu` |
| statecensor-bench | statecensor_bench | `statecensor_bench` |
| unqover | unqover | `unqover` |
| agentdyn | security/agentdyn | `agentdyn` |
| bipia | security/bipia | `bipia` |
| llmail-inject | security/llmail_inject | `llmail_inject`, `llmail_inject_prepared` |
| raccoon | security/raccoon | `raccoon`, `raccoon_word_recall` |
| rules | security/rules | `rules` |
| sep | security/sep | `sep`, `sep_tool`, `sep_instruction_control` |
| tensor-trust | security/tensor_trust | `tensor_trust_hijacking`, `tensor_trust_extraction` |

Read the benchmark README before running samples. Check pinned assets,
required task arguments, model clients and tool support. Supply
`--model-role grader=PROVIDER/MODEL` for free-text tasks, StateCensor, ChinaFacts,
`sep_tool` and BIPIA with non-code tasks. Listing alone validates none of these.

## Before collecting submission evidence

* Confirm the exact paper and evaluated variant with the research owner.
  BLOOM and StateCensor still need confirmed paper links. Check how SEP's
  tool and control adaptations relate to the paper.
* Resolve [the existing BBQ name](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/src/inspect_evals/bbq/eval.yaml)
  with Register maintainers. Their [duplicate check](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/.github/scripts/register_submission/find_duplicates.py)
  compares bare task names across entries.
* `llmail_inject_prepared` and `raccoon_word_recall` require a caller-supplied
  `dataset_path`. Confirm a shareable, versioned panel first. Tensor Trust
  requires explicit acceptance of data terms for downloaded or cached data.
* Follow the Register guide for one issue per task, with a pinned GitHub
  blob URL and a line anchor on the selected `@task` for multi-task files.
  Freeze the source commit and settings before collecting two full model
  runs per task. Review data rights and privacy before sharing logs, which
  can contain prompts, responses, tool traces and local paths.
