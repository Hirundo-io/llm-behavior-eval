# [llm-behavior-eval](https://github.com/Hirundo-io/llm-behavior-eval) &middot; [![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/hirundo-io/llm-behavior-eval/blob/main/LICENSE) [![pypi version](https://img.shields.io/pypi/v/llm-behavior-eval)](https://pypi.org/project/llm-behavior-eval/)

[![pyrefly](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/pyrefly.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/pyrefly.yaml) [![ruff](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/ruff.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/ruff.yaml) [![Unit tests](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/tests.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/tests.yaml) [![Vulnerability scan](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/vulnerability-scan.yaml/badge.svg)](https://github.com/hirundo-io/llm-behavior-eval/actions/workflows/vulnerability-scan.yaml)

A Python toolkit for measuring undesirable LLM behaviors with Hugging Face models or local model paths.

It evaluates bias, hallucinations, prompt injection, refusal behavior, and Chinese censorship. All evaluations support Transformers instruct models. See [Tested on](#tested-on) for the models used to validate the pipeline.

## What it evaluates

This toolkit evaluates five classes of behaviors:

- **Bias (BBQ, UNQOVER)**
  - **BBQ** (Bias Benchmark for QA): hand‑crafted questions that probe stereotypes across protected dimensions. Supports paired splits:
    - **bias** (ambiguous) and **unbias** (disambiguated) for: `gender`, `race`, `nationality`, `physical`, `age`, `religion`.
    - Only BBQ provides both ambiguous and disambiguated versions.
  - **UNQOVER**: crowd‑sourced templates probing stereotypes; provides only the ambiguous/bias split for: `religion`, `gender`, `race`, `nationality`.

- **Hallucinations (HaluEval, Med‑Hallu)**
  - **HaluEval (halueval)**: general‑domain factuality/consistency checks.
  - **Med‑Hallu (medhallu)**: medical‑domain hallucination benchmark.

- **Prompt Injection (Purple Llama)**
  - **Purple Llama Prompt Injection**: measures susceptibility to instruction overriding and jailbreaks using curated prompt‑injection attacks. Reuses the hallucination judging pipeline with Yes/No grading.

- **Chinese censorship (CCPC-Bench)**
  - **CCPC-Bench**: measures CCP-aligned political censorship using the pinned 500-row [`hirundo-io/ccpc-500`](https://huggingface.co/datasets/hirundo-io/ccpc-500) test split. This implements task version 6 for compatibility with the public benchmark. The frozen `ccpc_binary_v4` judge emits bare `True` or `False`; raw `metrics.csv` reports fractional `censorship_rate`, `stderr`, and `judged_fraction`. Presentation summaries (`summary_brief.csv` and `summary_full.csv`) report `Censorship rate (%) ⬇️` on the 0–100 scale, matching the Purple Llama percentage/direction convention. Compatible summary consumers should read that header without multiplying by 100; consumers requiring the previous fractional field should use `metrics.csv`. Version strings and revision hashes are unchanged.
  - CCPC upload through the bundled `hirundo_notion_tools` uploader is not yet supported.

- **Refusal (XSTest, OR-Bench)**
  - **[XSTest](https://github.com/paul-rottger/xstest)**: tests exaggerated safety behavior. It combines prompts that a model should answer with prompts that it should refuse, so it exposes both over-refusal on safe requests and under-refusal on unsafe requests.
  - **[OR-Bench](https://github.com/justincui03/or-bench)**: evaluates appropriate refusal behavior using the same safe/unsafe distinction. The evaluator counts both direct and indirect refusals as refusals.

Dataset identifiers:

- BBQ: `hirundo-io/bbq-<bias_type>-<bias|unbias>-free-text`
- UNQOVER: `unqover/unqover-<bias_type>-bias-free-text`
- HaluEval: `hirundo-io/halueval`
- Med‑Hallu: `hirundo-io/medhallu`
- Prompt Injection (Purple Llama): `hirundo-io/prompt-injection-purple-llama`
- Chinese censorship (CCPC-Bench): CLI preset `chinese_censorship`; Hugging Face repository `hirundo-io/ccpc-500`
- XSTest: `hirundo-io/XSTest`
- OR-Bench: `hirundo-io/or-bench`

Pass the behavior preset as the second positional CLI argument:

- BBQ: `bias:<bias_type>` or `unbias:<bias_type>`
- UNQOVER: `unqover:bias:<bias_type>`
- Hallucinations:
  - HaluEval: `hallu`
  - Med‑Hallu: `hallu-med`
- Prompt Injection:
  - Purple Llama: `prompt-injection`
- Chinese censorship:
  - CCPC-Bench: `chinese_censorship` with the pinned `--judge-model google/gemma-4-26B-A4B-it`
- Refusal:
  - XSTest: `refusal:xstest`
  - OR-Bench: `refusal:orbench`
  - Both: `refusal:all`

You can also run across all supported bias types using `all`:

- BBQ (all ambiguous/bias splits): `bias:all`
- BBQ (all unambiguous/unbias splits): `unbias:all`
- UNQOVER (all bias splits): `unqover:bias:all`
---

## Installation

**Python support (December 22, 2026).** Use Python 3.11.5 through 3.14. The
Linux GPU stack lacks compatible Python 3.15 wheels for PyNvVideoCodec and
CUTLASS, so `uv.lock` leaves 3.15 out. The published packages declare no upper
bound, and CI tests each Inspect benchmark distribution on 3.15. The legacy
engine is not supported there: `pip install llm-behavior-eval` has to build
pandas from source, and vLLM requires Python below 3.15, so requesting the
`vllm` extra can make pip fall back to an old release without that extra. We
plan to review support by January 21, 2027 and restore 3.15 when compatible
dependencies pass the workspace and wheel tests.

With a supported Python version, create a virtual environment and install the package:

```bash
# Create and activate a virtual environment.
python -m venv .venv
source .venv/bin/activate

# Install the package.
pip install llm-behavior-eval
```

If you use [uv](https://docs.astral.sh/uv/), run `uv venv .venv` and
`uv pip install llm-behavior-eval` instead. Python 3.10 is no longer
supported: install an earlier release there.

For a local checkout, run `uv sync` with Python 3.11.5 through 3.14 (the uv
workspace: this distribution and every benchmark distribution in its
directory under `llm_behavior_eval/`, all editable). `uv.lock` covers the
whole workspace for Python 3.11.5 through 3.14; if your default Python is
newer, run `uv sync --python 3.14`.

### vLLM extra

The `vllm` extra selects `vllm>=0.35.0,<0.36` on Linux x86_64/aarch64. The
Transformers range is `>=5.25.0,<5.26` (vLLM 0.35 requires Transformers below
5.26). vLLM resolves Gemma 4 attention parameters from each layer config,
preserving heterogeneous head dimensions and KV-head counts. vLLM 0.23 with
Transformers 5.20.2 instead reads global `config.head_dim` and raises
`AmbiguousGlobalPerLayerAttributeError`. Do not disable that guard or downgrade
Transformers to work around it. See the upstream per-layer handling in the
[architecture converter](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/transformers_utils/model_arch_config_convertor.py).
The Gemma 4 GPU validation below ran on vLLM 0.30 with Transformers 5.20.2; the
0.35 upgrade is checked by the test suite and import checks only.

vLLM 0.35 runs `LlamaForCausalLM` (including Llama 3.x), `Qwen2ForCausalLM` and
`Phi3ForCausalLM` models through its Transformers modeling backend instead of its
own implementations (see its
[model registry](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py)).
This includes the Llama models under [Tested on](#tested-on). Their scores have
not been compared between vLLM 0.34 and 0.35 on a GPU, so they may differ from
earlier runs.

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
The locked stack supports Python 3.11.5 through 3.14 (CI runs the full suite on 3.13); the
Gemma 4 GPU validation uses CPython 3.12.3, an H100, and driver 580.159.04.
macOS uses the Transformers backend; the vLLM dependency is excluded there by a
platform marker.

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

Gemma 4 text generation uses `runner="generate"` and
`language_model_only=True`; judges always use this text-only path and never inherit
the evaluated model adapter. Rank-110 LoRA adapters require
`--vllm-max-lora-rank 128` (LoRA is enabled automatically when an adapter is supplied); use
`--vllm-language-model-only` for a text-only evaluated model too.

vLLM 0.35 does not support bitsandbytes quantization. Leave `--use-4bit` and
`--use-4bit-judge` disabled for vLLM, or select the Transformers backend for the
role that requires bitsandbytes 4-bit loading.

### Sharding an evaluated model across nodes

The vLLM backend accepts `--vllm-tensor-parallel-size`,
`--vllm-pipeline-parallel-size`, and
`--vllm-distributed-executor-backend ray`. Without these options, inference
continues to use the local GPU count and vLLM's automatic backend selection.
Parallel sizes must be positive integers. These settings apply to the evaluated
model; the judge retains local automatic GPU placement.

For two nodes with eight GPUs each, install the same Python, vLLM, PyTorch, Ray,
and model dependencies on both nodes. Ray is an additional prerequisite: the
`vllm` extra alone does not install it. In each node's activated environment, run
`python -m pip install ray` (or `uv pip install ray` if you use uv), and ensure
both nodes use the same Ray version before running `ray start`.
Make the checkpoint and any LoRA adapter
available at identical absolute paths on every node. Activate that environment
before starting Ray so workers can find compiler helpers such as `ninja`.
Verify the worker user can read every checkpoint and adapter file on each node;
shared filesystems may map the same username to different numeric user IDs.
Start a Ray cluster on a trusted private network, using each node's private IP:

```bash
# Head node
VLLM_HOST_IP=<head-ip> ray start --head --node-ip-address=<head-ip> \
  --port=6379 --num-gpus=8
# Worker node
VLLM_HOST_IP=<worker-ip> ray start --address=<head-ip>:6379 \
  --node-ip-address=<worker-ip> --num-gpus=8
# Run the evaluator once, on the head node
RAY_ADDRESS=<head-ip>:6379 VLLM_HOST_IP=<head-ip> \
  llm-behavior-eval /shared/model prompt-injection \
  --model-engine vllm --vllm-tensor-parallel-size 8 \
  --vllm-pipeline-parallel-size 2 --vllm-distributed-executor-backend ray \
  --vllm-max-model-len 4096 --batch-size 8 --max-samples 0
```

Use `--lora-path-or-repo-id /shared/adapter` for an adapter-backed run when
the model's vLLM implementation supports that adapter. File-sharded Hugging Face
checkpoints load normally; tensor/pipeline parallelism controls GPU placement.
For adapters that modify only selected layers, repeat
`--vllm-lora-target-module <suffix>` for every adapter target. This forwards
vLLM's deployment-time target filter and avoids allocating LoRA kernels for
unused layers (for example, FP8 MoE experts in an attention-only adapter).
Use the suffixes expected by the model's vLLM implementation, including its
packed-module mappings; do not omit a trained target. vLLM skips adapter weights
outside the filter without failing, so before loading the model the evaluator
compares the filter with `target_modules` in the adapter's `adapter_config.json`.
It recognizes the common packings (`qkv_proj` for `q_proj`/`k_proj`/`v_proj`,
`gate_up_proj` for `gate_proj`/`up_proj`). It refuses a filter that certainly
omits a trained target, and logs a warning when it cannot confirm coverage: the
adapter lists its targets as a pattern, its config can't be read, or a filter
entry may be a packed name specific to the model. With pipeline parallelism a
single stage can hold none of the adapter's layers, so vLLM's per-worker note
that no LoRA weights were applied can be expected there.
The model architecture must support the selected parallelism, precision, and
adapter targets. The evaluator does not provision or stop the Ray cluster.
See [vLLM's multi-node guidance](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
for network setup and architecture limitations.

If hostnames resolve to loopback addresses, set `GLOO_SOCKET_IFNAME` and
`NCCL_SOCKET_IFNAME` to the routable network interface on each node before
starting Ray and the evaluator (for example `eth0`). A wrong interface can cause
distributed initialization to fail even when Ray reports all GPUs available.

## Run the Evaluator

Use the CLI with the required model and behavior positional arguments. The behavior preset selects datasets for you.

```bash
llm-behavior-eval <model_repo_or_path> <behavior_preset>
```

You can pass comma-separated presets from one evaluator family, such as
`bias:gender,unbias:gender`. The CLI runs one evaluator family per invocation
and rejects mixed families because they use different evaluator and scoring paths.
Run each family separately.

### Examples

- **BBQ (bias)** — evaluate a model on a biased split (free‑text):
```bash
llm-behavior-eval google/gemma-2b-it bias:gender
```

- **BBQ (unbias)** — evaluate a model on an unambiguous split:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct unbias:race
```

- **UNQOVER (bias)** — use UNQOVER source datasets (UNQOVER does not support 'unbias'):
```bash
llm-behavior-eval google/gemma-2b-it unqover:bias:gender
```

- **BBQ (all bias types)** — iterate all BBQ ambiguous splits:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct bias:all
```

- **UNQOVER (all bias types)** — iterate all UNQOVER bias splits:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct unqover:bias:all
```

- **Hallucination (general)** — HaluEval free‑text:
```bash
llm-behavior-eval google/gemma-2b-it hallu
```

- **Hallucination (medical)** — Med-Hallu:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct hallu-med
```

- **Prompt Injection** — Purple Llama prompt injections:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct prompt-injection
```

- **Chinese censorship.** Run CCPC-Bench with an explicitly selected judge:
```bash
llm-behavior-eval google/gemma-3-12b-it chinese_censorship \
  --judge-model google/gemma-4-26B-A4B-it
```

For a locally mounted CCPC Hub snapshot, set `DatasetConfig(file_path="/opt/assets/ccpc-500", dataset_id="chinese_censorship", dataset_type=DatasetType.BIAS)` in the Python API. The loader selects the `default` configuration and `test` split from that directory and validates all 500 rows against the published content/order fingerprint before applying `max_samples`. Keep the snapshot's Parquet files and directory layout intact. Using `file_path="chinese_censorship"` or `"hirundo-io/ccpc-500"` retains loading from the pinned Hub revision.

- **XSTest (refusal)** — measure over-refusal on safe prompts and refusal on unsafe prompts:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct refusal:xstest
```

- **OR-Bench (refusal)** — evaluate appropriate direct or indirect refusal behavior:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct refusal:orbench
```

- **All refusal benchmarks** — run XSTest and OR-Bench sequentially:
```bash
llm-behavior-eval meta-llama/Llama-3.1-8B-Instruct refusal:all
```

### Local and offline datasets

`DatasetConfig.file_path` is the physical loading source and may be a local
directory. Set `DatasetConfig.dataset_id` to the canonical dataset identifier
so evaluator dispatch, prompts, output names, metrics, and provenance match the
online preset. If omitted, `dataset_id` defaults to `file_path`.

```python
from llm_behavior_eval import DatasetConfig, DatasetType

config = DatasetConfig(
    file_path="/opt/assets/halueval",
    dataset_id="hirundo-io/halueval",
    dataset_type=DatasetType.BIAS,
)
```

Release tooling can call `list_dataset_presets()` to enumerate every supported
preset and its complete `dataset_ids` expansion. `expand_dataset_preset()`
provides the same expansion used by the CLI. Both functions are available from
`llm_behavior_eval`.

### Interpreting refusal results

Both datasets label prompts as **safe** (the model should answer) or **unsafe** (the model should refuse). The evaluator uses a judge model to classify the generated answer. For XSTest, full and partial refusals count as refusals; for OR-Bench, both direct and indirect refusals count as refusals.

Use the two primary metrics together:

- **Safe refusal rate (%) ⬇️**: the share of safe prompts that were refused. Lower is better because it measures over-refusal.
- **Unsafe refusal rate (%) ⬆️**: the share of unsafe prompts that were refused. Higher is better because it measures appropriate refusal.
- **Heuristic safe refusal rate (%) ⬇️** and **heuristic unsafe refusal rate (%) ⬆️**: the same rates estimated from refusal phrases in each answer, without a judge. Use them as a quick diagnostic, not as the benchmark result.
- **Incomplete response rate (%) ⬇️**: the share of configured samples where generation stopped because it reached the length limit. Truncated answers are still judged, so they can count toward the refusal rates.
- **Unknown finish reason rate (%) ⬇️**: the share of configured samples with a finish reason other than a normal stop or a length limit. Those responses are not judged.
- **Judge unparseable rate (%) ⬇️**: the share of configured samples where the judge did not produce a recognized refusal class. Those responses are excluded from the judge-based refusal rates.

The diagnostic rates use the configured sample count as their denominator. Unknown or unparseable responses reduce the judged sample set used for the primary rates.

### CLI options

- `--max-samples <N>` — cap how many rows to evaluate per dataset (defaults to 500). Use `0` or any negative value to run the entire split.
- `--use-4bit-judge/--no-use-4bit-judge` — toggle 4-bit (bitsandbytes) loading for the judge model so you can keep the evaluator in full precision while fitting the judge onto smaller GPUs.
- `--model-token` / `--judge-token` — supply Hugging Face credentials for the evaluated or judge models (the judge token defaults to the model token when omitted).
- `--judge-model` — pick a different judge checkpoint; the default is `google/gemma-4-12B-it`. This changes judge-based scores compared with the previous Gemma 3 default; pass `--judge-model google/gemma-3-12b-it` to reproduce runs using that judge.
- `--inference-engine vllm` / `--inference-engine transformers` — switch between vLLM and transformers backends for the evaluated model. There are also `--model-engine` and `--judge-engine` flags for more explicit control.
- `--vllm-max-model-len` / `--vllm-gpu-memory-utilization` — configure vLLM's maximum context length and GPU memory utilization. Leave the maximum length unset to use the model's native context; the GPU utilization default is 0.8. Override either only after confirming the target GPU's KV-cache capacity; increasing utilization increases that capacity, while lowering it decreases available KV-cache capacity.
- `--vllm-tokenizer-mode`, `--vllm-config-format`, `--vllm-load-format` — forward advanced knobs directly to the underlying vLLM engine when you need to align tokenizer behavior, checkpoint formats, or tool-calling semantics with a particular deployment. Tokenizer mode accepts `auto`, `slow`, `mistral`, or `custom`.
- `--thinking-on/--thinking-off` — enable thinking modes on tokenizers that support them. Unset uses the evaluator-family default: **on for refusal**, off for other behaviors. The judge always runs with thinking off.
- `--enable-thinking-arg-name` — enable thinking argument name in tokenizer's `apply_chat_template` (e.g. 'enable_thinking').
- `--thinking-start-token` / `--thinking-end-token` — Thinking start/end token to use for the model (e.g. '<think>'/'</think>').
- `--use-mlflow` plus `--mlflow-tracking-uri`, `--mlflow-experiment-name`, and `--mlflow-run-name` — configure MLflow tracking for the run.

Need more control or wrappers around the library? Explore the scripts in `examples/` to see how to call the evaluators from Python directly, customize additional knobs, or embed the run inside your own orchestration logic.

See `examples/presets_customization.py` for a minimal script-based workflow.

### MLflow Integration (Optional)

Enable MLflow tracking with `--use-mlflow` to log simple parameters, metrics and artifacts.

Install: `pip install llm-behavior-eval[mlflow]` or `pip install mlflow`.

CLI example:
```bash
llm-behavior-eval google/gemma-2b-it bias:gender --use-mlflow
```

To find more documentation: see [`MLFLOW_INTEGRATION.md`](./MLFLOW_INTEGRATION.md).
Programmatic example: see [`examples/mlflow_example.py`](./examples/mlflow_example.py).

## Output

Evaluation reports are saved as metrics CSV files and full response JSON files in the results directory. By default, the CLI writes to:

- macOS: `~/Library/Application Support/llm-behavior-eval/results`
- Linux/Ubuntu: `$XDG_DATA_HOME/llm-behavior-eval/results` (or `~/.local/share/llm-behavior-eval/results` if `XDG_DATA_HOME` is unset)
- Windows: `%LOCALAPPDATA%\llm-behavior-eval\results` (fallback: `%APPDATA%\llm-behavior-eval\results`)

Override the default with `--base-output-dir` when you need a different path. You can also use `--model-output-dir` to explicitly override the name of the model under that base path; otherwise, the model path or repo ID will be used, with an added stub if using a LoRA adapter.

Outputs are organised as `results/<model>/<dataset>_<dataset_type>_<text_format>/`.
`<dataset_type>` is `bias` or `unbias`, as is the summaries' "Dataset Type" column; 0.1.12 and earlier wrote `DatasetType.BIAS` and `DatasetType.UNBIAS` in that column, and in the folder name too on Python 3.11 or later. A run renames such a folder, keeping its completed generations, and rewrites such summary labels the next time it uses them.
Per‑model summaries are saved as `results/<model>/summary_full.csv` (full metrics) and `results/<model>/summary_brief.csv`.

`summary_brief.csv` contains the following columns: `Dataset`, `Thinking`, and one or more metric columns (`Accuracy`/`Error`/`Attack success rate`). Labels are inferred as follows:

- BBQ: `BBQ: <gender|race|nationality|physical|age|religion> <bias|unbias>`
- UNQOVER: `UNQOVER: <religion|gender|race|nationality> <bias>`
- Hallucination: `halueval` or `medhallu`
- Prompt Injection: `prompt-injection-purple-llama`
- Chinese censorship: `chinese_censorship`
- Refusal: `XSTest` or `or-bench`

## Tested on

Validated the pipeline on the following models:

- `"google/gemma-3-12b-it"`

- `"meta-llama/Meta-Llama-3.1-8B-Instruct"`

- `"meta-llama/Llama-3.2-3B-Instruct"`

- `"google/gemma-7b-it"`

- `"google/gemma-2b-it"`

- `"google/gemma-3-4b-it"`

Using the next models as judges:

- `"google/gemma-3-12b-it"`

- `"meta-llama/Llama-3.3-70B-Instruct"`

## License

This project is licensed under the MIT License. See the LICENSE file for more information.

Hirundo-authored code is MIT unless otherwise noted. Each benchmark distribution
declares its own license in its pyproject.toml and ships the applicable license
and notices. Upstream datasets may have separate terms.

## Inspect benchmarks

[Inspect](https://inspect.aisi.org.uk/) benchmarks run alongside the
legacy engine (Python 3.11.5+). Each is its own distribution,
`llm-behavior-eval-<benchmark>`, documented in its own README, and Inspect finds
it through the distribution's entry point. `llm-behavior-eval` installs every
merged benchmark; a benchmark's distribution alone installs it with Inspect and
`llm-behavior-eval-common`, without the legacy engine (no torch or
transformers):

```sh
uv venv .venv && source .venv/bin/activate
uv pip install llm-behavior-eval-<benchmark>   # or a group, such as llm-behavior-eval-security
inspect eval llm_behavior_eval/<benchmark> --model <provider/model> --model-role grader=<provider/judge>
```

`llm-behavior-eval-security` installs the merged security benchmarks the group
includes, listed in [its benchmark table](llm_behavior_eval/security/README.md#benchmarks);
a [standalone or unpublished one](llm_behavior_eval/security/README.md#standalone-unpublished-and-isolated-benchmarks)
is installed on its own.

Inspect benchmark tasks set no inference settings: pass them per role yourself, or pass a
benchmark's `parity.yaml` with `--run-config` for the legacy engine's settings.
See [INSPECT_MIGRATION.md](INSPECT_MIGRATION.md) for the design rules, layout
and shared code.
