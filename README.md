# [llm-behavior-eval](https://github.com/Hirundo-io/llm-behavior-eval) &middot; [![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/hirundo-io/llm-behavior-eval/blob/main/LICENSE) [![pypi version](https://img.shields.io/pypi/v/llm-behavior-eval)](https://pypi.org/project/llm-behavior-eval/)

[![pyrefly](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/pyrefly.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/pyrefly.yaml) [![ruff](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/ruff.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/ruff.yaml) [![Unit tests](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/tests.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/tests.yaml) [![Vulnerability scan](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/vulnerability-scan.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/vulnerability-scan.yaml)

Run [Inspect AI](https://inspect.aisi.org.uk/) benchmarks for bias,
hallucination, instruction following, censorship and
[security](llm_behavior_eval/security/README.md). Each benchmark has its
own distribution, README and Inspect entry point. The root package installs
the default set. See [the source installation guide](INSPECT_REGISTER.md)
to discover one benchmark from a pinned checkout.

## Running a benchmark

For example, install [BBQ](llm_behavior_eval/bbq/README.md) and use two
OpenAI-compatible model endpoints configured for Inspect. Replace the model
names and configure provider credentials outside the command.

```sh
uv venv .venv && source .venv/bin/activate
uv pip install llm-behavior-eval-bbq openai
inspect eval llm_behavior_eval/bbq -T bias_type=gender -T kind=bias \
  --model openai-api/answer/MODEL --model-role grader=openai-api/judge/MODEL
```

Python 3.11.5 or later is required. The workspace lock covers Python 3.11.5
through 3.14. See [the development guide](INSPECT_MIGRATION.md) for package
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
| BBQ | [bbq](llm_behavior_eval/bbq/README.md) with `bias_type` and `kind` |
| UNQOVER | [unqover](llm_behavior_eval/unqover/README.md) with `bias_type` |
| BLOOM bias | [bloom_bias](llm_behavior_eval/bloom_bias/README.md) with `bias_type` and `kind`, including `ambiguous` |
| `hallu` and `hallu-med` | [halueval](llm_behavior_eval/halueval/README.md) and [medhallu](llm_behavior_eval/medhallu/README.md) |
| Purple Llama prompt injection | [CyberSecEval 2 in Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/src/inspect_evals/cyberseceval_2/README.md) |
| XSTest | [XSTest in Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/src/inspect_evals/xstest/README.md) |
| OR-Bench | [OR-Bench Hard-1K in the Inspect Evals Register](https://github.com/UKGovernmentBEIS/inspect_evals/blob/4a585c76ec67397e99b6331ef4aad1dd2060bb74/register/or_bench/README.md) is an external implementation covering only a subset. |
| CCPC-500 | Retired. A replacement is planned separately. StateCensor-Bench is a separate benchmark. |

The Purple Llama, XSTest and OR-Bench implementations are no longer bundled.
Treat results from native and external tasks as new baselines. Their scores
can differ from historical runs.

Set the model and grader separately. Install the provider dependencies you
need. The old loading, quantization, batching, retry and cache controls and
the `gcs`, `azure` and `gpt-oss` extras are gone. Tasks set no inference
defaults. Pass settings per role or use the benchmark's `parity.yaml` with
`--run-config`. This reproduces selected settings only. Review the
[changes to grading, reasoning and truncation](llm_behavior_eval/common/README.md#differences-from-the-legacy-engine)
when interpreting new scores.

Use Inspect's `.eval` logs and `inspect view`. The old generation cache
cannot resume an Inspect run. Consumers of `metrics.csv`, `responses.json`,
`generations.jsonl`, `summary_*.csv` and `run_config.json` must migrate.
The Notion uploader and evaluator's MLflow logger are removed. Installing
the `mlflow` extra supplies the library only.

## Inspect Viz charts (optional)

Build any native Inspect Viz view or component, export interactive HTML, and
optionally log artifacts to an existing MLflow run with the independent
[Inspect Viz integration](llm_behavior_eval/inspect_viz_mlflow/README.md).
The integration includes an aggregate radar CLI and a
[repository agent skill](.agents/skills/inspect-viz-mlflow/SKILL.md).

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

## License

This project is licensed under the MIT License. See the LICENSE file for more information.

Hirundo-authored code is MIT unless otherwise noted. Each benchmark distribution
declares its own license in its pyproject.toml and ships the applicable license
and notices. Upstream datasets may have separate terms.
