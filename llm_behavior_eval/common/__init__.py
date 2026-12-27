"""Code every Inspect benchmark here needs, and nothing else.

Each benchmark owns its dataset contract, task and registered names, and any
prompts, scorer or metrics no other benchmark uses. This package holds only what
they would otherwise copy:

* ``dataset``: dataset-token resolution and loading a pinned Hub dataset, a
  local ``load_dataset`` source or a ``save_to_disk`` folder.
* ``scoring``: the stop reason, the answer text the judge sees, the grader
  call and the completion scorer (``incomplete_response_rate``).
* ``hallucination``: the hallucination judge HaluEval and Med-Hallu share.
* ``free_text``: the system message, loader and task shape of the free-text
  question benchmarks.
* ``bias`` and ``bias_prompts``: the bias judge of the legacy engine's bias
  benchmarks.
* ``target_metrics``: each package's ``target_metrics.json`` and the check
  that a log reports them.
"""
