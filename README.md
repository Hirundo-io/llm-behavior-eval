# [llm-behavior-eval](https://github.com/Hirundo-io/llm-behavior-eval) &middot; [![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/hirundo-io/llm-behavior-eval/blob/main/LICENSE) [![pypi version](https://img.shields.io/pypi/v/llm-behavior-eval)](https://pypi.org/project/llm-behavior-eval/)

[![pyrefly](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/pyrefly.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/pyrefly.yaml) [![ruff](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/ruff.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/ruff.yaml) [![Unit tests](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/tests.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/tests.yaml) [![Vulnerability scan](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/vulnerability-scan.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/vulnerability-scan.yaml)

Run [Inspect AI](https://inspect.aisi.org.uk/) benchmarks for bias,
hallucination, instruction following, censorship and
[security](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/security/README.md). Each benchmark has its
own distribution, README and Inspect entry point. The root package installs
the default set. See [the source installation guide](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/INSPECT_REGISTER.md)
to discover one benchmark from a pinned checkout.

## Running a benchmark

For example, install [BBQ](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/bbq/README.md) and use two
OpenAI-compatible model endpoints configured for Inspect. Replace the model
names and configure provider credentials outside the command.

```sh
uv venv .venv && source .venv/bin/activate
uv pip install llm-behavior-eval-bbq openai
inspect eval llm_behavior_eval/bbq -T bias_type=gender -T kind=bias \
  --model openai-api/answer/MODEL --model-role grader=openai-api/judge/MODEL
```

Python 3.11.5 or later is required. The workspace lock covers Python 3.11.5
through 3.14. See [the development guide](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/INSPECT_MIGRATION.md) for package
layout, testing and task discovery.

## Migrating from the retired evaluator

The `llm-behavior-eval` command, `python -m llm_behavior_eval` and
`llm_behavior_eval.evaluate` have been removed. Use `inspect eval` and
the task's `-T` arguments. The package no longer exposes `EvaluateFactory`,
`FreeText*Evaluator`, the dataset, evaluation, MLflow, sampling and vLLM
config classes, model and tokenizer helpers, or the preset catalog and
expansion functions. The [last source before removal](https://github.com/Hirundo-io/llm-behavior-eval/tree/3694082d6b9fa87d0c306b89d3756af01462894f)
includes the old engine and its lockfile for historical comparisons.

| Former selection | Where to find the benchmark |
| --- | --- |
| BBQ | [bbq](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/bbq/README.md) with `bias_type` and `kind` |
| UNQOVER | [unqover](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/unqover/README.md) with `bias_type` |
| BLOOM bias | [bloom_bias](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/bloom_bias/README.md) with `bias_type` and `kind`, including `ambiguous` |
| `hallu` and `hallu-med` | [halueval](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/halueval/README.md) and [medhallu](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/medhallu/README.md) |
| Purple Llama prompt injection | [CyberSecEval 2 in Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/src/inspect_evals/cyberseceval_2/README.md) |
| XSTest | [XSTest in Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/src/inspect_evals/xstest/README.md) |
| OR-Bench | [OR-Bench Hard-1K in the Inspect Evals Register](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/register/or_bench/README.md) is an external implementation covering only a subset. |
| CCPC-500 | Retired. A replacement is planned separately. StateCensor-Bench is a separate benchmark. |

The Purple Llama, XSTest and OR-Bench implementations are no longer bundled.
Treat results from native and external tasks as new baselines. Their scores
can differ from historical runs.

### Controls and extras

Tasks set no inference defaults. Install the client for your
[provider](https://inspect.aisi.org.uk/providers.html). Use
[Inspect CLI options](https://inspect.aisi.org.uk/reference/inspect_eval.html)
for generation and `-T` for task arguments. A benchmark's optional
[`parity.yaml`](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/bbq/parity.yaml) with `--run-config`
reproduces selected settings only. Edit a copy to change its grader.

| Retired control | How to configure Inspect | Scope and limits |
| --- | --- | --- |
| Positional model, `model_path_or_repo_id`, `--inference-engine`, `--model-engine` | `--model openai-api/answer/MODEL` or `--model vllm/ORG/MODEL` | Migrated free-text tasks require answer stop reasons. They reject `hf/` for answers. |
| `--judge-model`, `judge_path_or_repo_id`, `--judge-engine` | `--model-role grader=openai-api/judge/MODEL` | Required for those tasks. An `hf/` grader works but cannot flag truncated replies from the stop reason. |
| `--model-token`, `--judge-token`, `--dataset-token` | Configure providers outside the command. For the aliases above set `ANSWER_BASE_URL`, `ANSWER_API_KEY`, `JUDGE_BASE_URL`, `JUDGE_API_KEY`. | Gated datasets use `LLM_BEHAVIOR_EVAL_DATASET_TOKEN`, then Hugging Face authentication (`HF_TOKEN` or cached login). Keep credentials out of task arguments and logs. |
| `--max-samples N` | `--limit N` for a positive row cap. Omit the limit for the full split. | **Inspect's `--max-samples` controls concurrency.** Check for a limit in the run config too. |
| `--max-answer-tokens`, `--pass-max-answer-tokens`, `--max-judge-tokens` | `--max-tokens 128` for answers and `--model-role 'grader={model: openai-api/judge/MODEL, max_tokens: 32}'` for grading | Separate completion budgets. No pass-through switch. |
| `--temperature`, `--top-p`, `--top-k`, `--seed`, `--sample`, `--sample-judge` | Use the first four flags where supported. Set grader values under `model_roles.grader.config`. | Sampling switches depend on the provider, e.g. `do_sample` for HF. For the migrated tasks, `-T seed=42` controls dataset order separately. See the [Inspect 0.3.289 top-k caveat](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#running). |
| `--thinking-on` / `--thinking-off`, `--enable-thinking-arg-name`, `--thinking-start-token`, `--thinking-end-token`, `--exclude-thinking-trace-for-judge` | Configure the provider's reasoning parser and chat template. | No portable delimiter override. Parsed reasoning is hidden by default. `-T judge_sees_answer_reasoning=true` includes it where supported. [Grading differences](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/common/README.md#differences-from-the-legacy-engine) |
| `--vllm-max-model-len`, `--vllm-judge-max-model-len`, `--vllm-gpu-memory-utilization` | For Inspect-launched vLLM, use `-M max_model_len=4096` or `-M gpu_memory_utilization=0.8`. Set grader options under `model_roles.grader.args`. | Check [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/) for the installed version. Configure an existing server at launch. |
| `--vllm-tokenizer-mode`, `--vllm-config-format`, `--vllm-load-format`, `--vllm-enforce-eager`, `--vllm-language-model-only` | For a local vLLM server, pass supported settings as `-M tokenizer_mode=auto`, `-M load_format=auto`, etc. | Verify each flag against your server version. Remote API clients cannot change its loader. |
| `--device-map`, `--trust-remote-code`, `--lora-path-or-repo-id`, `--vllm-max-lora-rank` | Configure device placement and code trust in the loader. Inspect's local vLLM supports `vllm/ORG/MODEL:ADAPTER` and `-M max_lora_rank=128`. | Provider-specific. Review any model code before allowing execution. |
| `--use-4bit`, `--use-4bit-judge` | Configure each backend separately, e.g. [Transformers quantization](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes). | No universal 4-bit flag. The workspace vLLM 0.35 stack does not support the former bitsandbytes path. |
| `--batch-size`, `--judge-batch-size`, automatic GPU backoff | `--max-samples` limits concurrent samples. `--max-connections` limits API concurrency. | The backend controls inference batches. Neither flag reproduces GPU batch sizing or memory backoff. |
| Retries and generation reuse | `--max-retries` and `--timeout` govern API requests. `--retry-on-error` retries failed samples. [`--cache`](https://inspect.aisi.org.uk/caching.html) caches model calls. | No import or resume from `generations.jsonl`. |
| `gcs`, `azure`, `gpt-oss` extras | Install only what your integration requires. These pulled in `google-cloud-storage`, `azure-storage-blob` plus `azure-identity`, and `opencv-python-headless`, respectively. | Removed dependency bundles. They do not select Inspect providers. |
| `--base-output-dir`, `--model-output-dir`, `--replace-existing-output` | Set `--log-dir` and open native `.eval` files with [`inspect view`](https://inspect.aisi.org.uk/log-viewer.html). | Read [`evals_df()` and `samples_df()`](https://inspect.aisi.org.uk/dataframe.html) for analysis. No legacy overwrite prompt, `metrics.csv`, `responses.json`, `summary_*.csv` or `run_config.json`. |
| `--use-mlflow`, `--mlflow-*`, `MlflowConfig` | Configure tracking in the calling application or consider [inspect-mlflow](https://github.com/debu-sinha/inspect-mlflow) for automatic Inspect run tracking. | The `mlflow` extra installs the library only. The optional Viz integration below can log HTML to an existing run. |

### Upload aggregate results to Notion (optional)

From a checkout, put selected local `.eval` files directly under
`reports/<page title>/`, one directory per model and grader pair. Use a
fresh title for a native baseline. Preview offline first.

```sh
uv run python hirundo_notion_tools/upload_to_notion.py --results-dir reports --dry-run
```

Review the titles, model and grader identifiers and dataset percentages.
Model identifiers are sent as Inspect logged them, including local model and
adapter paths, so check that every name is approved for sharing. The script
reads headers only and sends no samples or configuration. It uses error for
BBQ, UNQOVER and Bloom bias (including ambiguous), and accuracy for unbias,
HaluEval and Med-Hallu. It accepts tasks run by registered name or from a path
ending in `llm_behavior_eval/<benchmark>/task.py`. Unsupported tasks, failed
logs, mixed models and duplicate columns stop the upload.

The preview also shows how many samples each percentage covers, the share of
answers stopped at a length limit, any `--limit`, `--sample-id` or non-default
`seed` (which changes the rows a limit keeps), and dataset arguments that differ
from the task's defaults. None of these is sent. Two cases stop `--upload`
unless you add a flag:

- `--allow-custom-dataset`: the run set `dataset_path`, `revision` or `split`.
  Use it for an offline copy of the benchmark's data.
- `--allow-unscored`: some samples were unscored or errored, so the percentage
  leaves them out.

To write, set `NOTION_TOKEN` and `NOTION_DATABASE_ID` in the environment and
replace `--dry-run` with `--upload`. This creates a page or updates the one
with the same title. Use number columns for percentages on a 0–100 scale,
plus `Model name` and `Judge name` as rich text, select or multi-select.
Add `--ensure-properties` only to authorize creation of missing columns.

## Inspect Viz charts (optional)

Build any native Inspect Viz view or component, export interactive HTML, and
optionally log artifacts to an existing MLflow run with the independent
[Inspect Viz integration](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/llm_behavior_eval/inspect_viz_mlflow/README.md).
The integration includes an aggregate radar CLI and a
[repository agent skill](https://github.com/Hirundo-io/llm-behavior-eval/blob/main/.agents/skills/inspect-viz-mlflow/SKILL.md).

## vLLM extra

The `vllm` extra selects `vllm>=0.35.0,<0.36` on Linux x86_64/aarch64.
The development environment pins Transformers to `>=5.25.0,<5.26` for
compatibility with vLLM and Gemma 4.

On Linux x86_64 and aarch64, the workspace lock selects the
[public GitHub release wheels for vLLM 0.35.0+cu132.hirundo.1](https://github.com/Hirundo-io/vllm/releases/tag/v0.35.0%2Bcu132.hirundo.1).
They backport [vllm-project/vllm#73410](https://github.com/vllm-project/vllm/pull/73410)
to use meteorjson in place of orjson. Both the default development environment
and the locked install below use these wheels. The lock excludes other Linux
architectures. The release is for CI and research validation only. A GPU run
and an ARM64 install of this lock remain unverified. The release's ARM64 tests
used `nvidia-cusparselt-cu13` 0.8.1.post1, while Torch 2.14 and this lock pin
0.8.1, so `pip check` failed there.

**PyPI installs still pull in orjson.** The published package metadata omits
the workspace's uv source URLs, so `pip install 'llm-behavior-eval[vllm]'`
selects upstream vLLM 0.35 on those two Linux architectures. To use the
backport, install from a checkout with the lockfile as shown below.

Use the lockfile to install the complete stack together. On Linux, vLLM 0.35
requires Torch 2.14.0; its wheels select CUDA 13.0.3 and Triton 3.8.0. The locked
TorchVision and TorchAudio wheels are CUDA 13.2 builds; their load-time checks
reject only a CUDA major version that differs from Torch's. Do not
independently replace Torch or Triton. NVIDIA driver 580 or newer is required for
the CUDA 13 runtime. Runtime libraries come from the wheels; FlashInfer JIT
compilation also needs a compatible CUDA toolkit with `nvcc`, C++ build tools,
and `ninja` on PATH (the latter is installed with vLLM). The validation host has
CUDA 13.0.88 at `/usr/local/cuda`.
The vLLM extra is excluded on macOS.

```bash
# Choose an interpreter with matching development headers.
uv venv --python /usr/bin/python3.12 .venv-gemma4
UV_PROJECT_ENVIRONMENT=.venv-gemma4 uv sync --locked --no-dev --extra vllm
source .venv-gemma4/bin/activate
# Activation also puts the wheel-provided ninja/build tools on PATH.
.venv-gemma4/bin/python -c 'import pathlib, sysconfig; p = pathlib.Path(sysconfig.get_path("include"), "Python.h"); print(p); assert p.is_file()'
```

A Triton C-extension compilation error mentioning missing `Python.h` is a Python
build-environment problem, separate from Gemma 4 configuration compatibility.
Install development headers matching the selected interpreter (for example,
`python3.12-dev` for the distribution Python 3.12), or choose a uv-managed Python
that includes its headers. Do not point a Python 3.12 build at another minor
version of the headers. For shared installations, validate in a separate venv;
`UV_PROJECT_ENVIRONMENT` prevents `uv sync` from modifying the shared `.venv`.

### Multiple GPUs and nodes

The commands in this section have not been tested on real GPUs or a Ray cluster.

A `vllm/` model runs on one GPU unless told otherwise. To shard it across GPUs on
one machine, list them. Inspect sets `tensor_parallel_size` to the number of
devices:

```sh
inspect eval llm_behavior_eval/bbq --model vllm/ORG/MODEL -M device=0,1,2,3 \
  --model-role grader=openai-api/judge/MODEL
```

A `vllm/` grader with a different base model starts its own server. Give it
separate GPUs, for example
`--model-role 'grader={model: vllm/ORG/JUDGE, model_args: {device: 4}}'`, or
lower `gpu_memory_utilization` on both so they fit together. A grader with the
same base model shares the evaluated model's server, and its own `device` is
ignored.

For a model that needs several nodes, start a [Ray](https://docs.ray.io/) cluster
first. Inspect does not create or stop it. On every node, use the same Python,
vLLM and Ray versions, install Ray separately (`uv pip install ray`; the `vllm`
extra omits it), and make the model and any adapter readable at the same path.
Activate the environment before `ray start` so that workers find `ninja`. For two
nodes with eight GPUs each, on a trusted private network:

```sh
# Head node
VLLM_HOST_IP=HEAD_IP ray start --head --node-ip-address=HEAD_IP --port=6379 --num-gpus=8
# Worker node
VLLM_HOST_IP=WORKER_IP ray start --address=HEAD_IP:6379 --node-ip-address=WORKER_IP --num-gpus=8
# Head node, once `ray status` lists all 16 GPUs
RAY_ADDRESS=HEAD_IP:6379 VLLM_HOST_IP=HEAD_IP \
  inspect eval llm_behavior_eval/bbq --model vllm//shared/model \
  -M tensor_parallel_size=8 -M pipeline_parallel_size=2 \
  -M distributed_executor_backend=ray \
  --model-role grader=openai-api/judge/MODEL
```

If startup fails although Ray sees every GPU, set `GLOO_SOCKET_IFNAME` and
`NCCL_SOCKET_IFNAME` to each node's routable interface (such as `eth0`) before
`ray start` and `inspect eval`. Inspect waits for the server indefinitely; add
`-M timeout=1800` to give up after 30 minutes.

To use a server that is already running, pass
`--model-base-url http://HOST:8000/v1` instead of these `-M` options. A `vllm/`
grader with a different base model still starts its own server. Setting
`VLLM_BASE_URL` instead sends every `vllm/` model to that server, including the
grader.

See vLLM's
[parallelism guide](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/parallelism_scaling.md)
for choosing sizes, containers and network security.

## License

This project is licensed under the MIT License. See the LICENSE file for more information.

Hirundo-authored code is MIT unless otherwise noted. Each benchmark distribution
declares its own license in its pyproject.toml and ships the applicable license
and notices. Upstream datasets may have separate terms.
