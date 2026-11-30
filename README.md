# KruGradeAI Pipeline

Reusable training, fixed-prompt evaluation, and shared model configuration for a
Grader–Reflector–Refiner workflow. Training optimizes grading instructions and
scoped adaptation rules, not model weights. Teacher rubrics and reference labels
remain immutable. Validation selects eligible prompts; evaluation compares fixed
prompts without training. No grading-quality improvement is guaranteed.

## Installation

Requires Python 3.11+. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[data]"
```

On macOS/Linux use `source .venv/bin/activate`. The `data` extra installs openpyxl
for workbook adapters and regression tests. Pydantic v2 is the core dependency.

## Offline quick start

These commands use only shipped synthetic data and scripted providers. They make
no model calls and do not measure grading accuracy. Run from the repository root.

```powershell
python -m krugradeai train --dataset examples/pipelines/dataset.jsonl --config examples/pipelines/train.example.json --validate-only
python -m krugradeai train --dataset examples/pipelines/dataset.jsonl --config examples/pipelines/train.example.json
python -m krugradeai train --dataset examples/pipelines/additional.jsonl --config examples/pipelines/train.example.json --resume-best
python -m krugradeai evaluate --config examples/pipelines/evaluation.example.json --validate-only
python -m krugradeai evaluate --config examples/pipelines/evaluation.example.json
python -m krugradeai train --config examples/pipelines/train.example.json --show-model-config
python -m unittest discover -s tests -v
```

Incremental training retains parent Development examples and revalidates inherited
Validation. Checkpoint/resume and rollback commands are in [training](docs/training.md).

## Dataset schema

UTF-8 JSONL and CSV use `id`, `subject`, `question`, `rubric`, `response`, `ta_output`,
`split`, and `provenance`; optional `source_metadata` is an object. Nested CSV fields
contain JSON. See the runnable [synthetic dataset](examples/pipelines/dataset.jsonl)
and [complete ingestion requirements](docs/training.md#dataset-contract).
Use only Development/Validation inputs. Keep protected Test data separate.

## Configuration and private inputs

`examples/pipelines/*.example.json` are public templates. `configs/` is ignored
private runtime configuration; existing local configs are preserved. Relative file
paths resolve beside each JSON config, so adjust paths when copying templates.
Copy [`.env.example`](examples/pipelines/.env.example) beside your private config as
`.env` and replace the model placeholders. Explicit CLI settings override JSON,
then process environment, then the adjacent `.env`, then defaults. See
[model configuration](docs/model_configuration.md) for role routing and timeouts.

Live Codex execution requires a separately installed and authenticated Codex CLI,
available model IDs, and explicit `--live`. OpenRouter is additionally supported
for evaluation only; see the [ten-call model pilot](docs/openrouter-model-benchmark.md).
The offline examples explicitly select mock runtimes.

## Original Company Prompt comparison

[evaluation-company.example.json](examples/pipelines/evaluation-company.example.json)
shows canonical-versus-company adapter configuration with placeholder private paths.
Supply your own authorized prompt and dataset locally, then validate the config:

```powershell
python -m krugradeai evaluate --config examples/pipelines/evaluation-company.example.json --validate-only
```

This template cannot load until its placeholder files are supplied. The confidential
company prompt and source repository are not distributed. The company adapter is
text-mode adapted and does not reproduce production image/OCR or message-role
behavior. See [evaluation](docs/evaluation.md) for output schemas and comparisons.

## Output artifacts

Training writes immutable input snapshots, hashes, provider-attempt accounting,
optimization histories, selection decisions, `release.json`, and `system-prompt.txt`.
The output root's `latest.json` identifies the selected run. Evaluation writes
`results.json`, metrics, per-record outcomes, status, and replay/inspection evidence.
Reports distinguish selected releases from candidates and requested model IDs from
verified provider identities. Missing/invalid predictions reduce coverage; they
are not scored as zero. AI-label agreement is not verified human accuracy.

Runs go under ignored `artifacts/`. They can contain answers, scores, and provider
logs. Keep datasets under `data/` or `private-data/`, private prompts under
`local-config/`, and credentials out of Git. Frozen releases must not be edited.

Legacy `krugradeai-optimize` and `krugradeai-evaluate` aliases retain their separate
configuration formats; see [legacy optimization](docs/reusable_optimization.md).
The reusable interfaces above are `python -m krugradeai train` and `evaluate`.
