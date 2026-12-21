# llm-behavior-eval-common

Shared code for the [Inspect](https://inspect.aisi.org.uk/) benchmarks
of [llm-behavior-eval](https://github.com/Hirundo-io/llm-behavior-eval):
`llm_behavior_eval.common.dataset` (pinned dataset loading),
`llm_behavior_eval.common.scoring` (the grader role and the completion scorer)
and `llm_behavior_eval.common.target_metrics` (report metrics).

Every benchmark distribution (`llm-behavior-eval-<benchmark>`) depends on this
one, never on the `llm-behavior-eval` distribution and its legacy engine, so a
benchmark installs with Inspect and its own dependencies only. It needs Python
3.11.5 through 3.14. See `INSPECT_MIGRATION.md` in the repository for the API and
the benchmark layout.

Model clients are left to you, as Inspect leaves them: Inspect's
OpenAI-compatible providers (`openai-api/`, `vllm/`) need the `openai`
package (`uv pip install openai`).
