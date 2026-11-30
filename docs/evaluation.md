# Reusable fixed-prompt evaluation

Run from the repository root. Evaluation scores fixed prompts on Development or
Validation; it never trains, reflects, refines or selects guidelines.

## Commands

```powershell
python -m krugradeai evaluate --config examples/pipelines/evaluation.example.json --validate-only
python -m krugradeai evaluate --config examples/pipelines/evaluation.example.json
python -m krugradeai evaluate --config examples/pipelines/evaluation.example.json --show-model-config
```

The shipped example is entirely synthetic and uses scripted mock responses. For
private use, copy `evaluation-company.example.json` into ignored `configs/`, adjust
paths relative to that config, and supply authorized prompt files and a canonical
dataset. Configure `.env` as described in [model configuration](model_configuration.md).

```powershell
python -m krugradeai evaluate --config configs/evaluation.json --validate-only
python -m krugradeai evaluate --config configs/evaluation.json --live
python -m krugradeai evaluate --resume artifacts/evaluation-runs/YOUR_RUN --live
python -m krugradeai evaluate --inspect artifacts/evaluation-runs/YOUR_RUN
```

Only commands with `--live` permit real Codex calls. Replace placeholder run paths.
Each fresh invocation has a new budget. Resume preserves that budget and skips all
attempted cells, including failures and uncertain interrupted calls; it dispatches
only unattempted cells. No automatic retries occur. Reports are private outputs.

## Configuration

Explicit CLI overrides take priority over JSON. Explicit JSON settings override process environment, then `.env` beside the config,
then shared `ModelRoutes` defaults. `EVALUATION_MODEL` sets `model`; `LLM_PROVIDER`
sets `provider`. Relative paths resolve beside the config. Config fields are strict;
unknown fields and `auto_retry: true` are rejected. `--live` is mandatory for Codex.

Required: `dataset`, `split` (`development` or `validation`), and nonempty `prompts`.
Each prompt has a unique `name`, exactly one `file` or `release` directory, an
`adapter` (`canonical_v1` default or `company_question_v1`), and optional expected
`sha256`, `source_identity_file`, and `model`.

Other settings: `provider` (`codex_cli` or `mock`), `model`, `max_calls`,
`output_directory`, `failure_policy` (`continue` or `stop`), `auto_retry: false`,
`record_ids`, `limit`, `timeout_seconds`, `executable`, `temp_root`, `mock_responses`,
and `experiment_type` (`prompt_comparison` or `model_comparison`). `limit` selects
the first N stable IDs after the optional ID filter, before any predictions.

For future G1/G2/best releases, add entries such as
`{"name":"G2","release":"../../artifacts/training-runs/EXACT-RUN-DIRECTORY"}`
to `prompts`. This uses Goal 1's release verifier and exact `system-prompt.txt`.
For standalone compatible prompts use `{"name":"external","file":"../prompts/external.txt"}`.
No Python edit is needed. A release name is not evidence of quality improvement.

Prompt comparisons hold dataset and requested model constant. Model comparisons
use `experiment_type: "model_comparison"`, identical prompt bytes and adapter for
every variant, and different per-variant `model` values. The fixed dataset snapshot
is shared by every variant in either mode. Adapter differences are recorded and
remain a confound when comparing company and canonical workflows.

Mock responses are a JSON mapping `variant_name -> record_id -> response object or
JSON string`. They undergo exactly the same normalization, metrics, checkpoint,
budget, and comparison flow, without launching Codex.

## Canonical dataset contract

Reuse the Goal 1 CSV/JSONL record contract described in `training.md`: `id`,
`subject`, `question`, `rubric`, `response`, `ta_output`, `split`, `provenance`, and
optional `source_metadata`. Nested CSV fields contain JSON. Current canonical
records require a reference label (including valid total-only references); unlabeled
or image-only records require a separate import and are not silently given labels.
Rubric maxima and references must satisfy existing immutable Pydantic contracts.
Conflicting IDs, response identities, rubric definitions, missing provenance,
out-of-bounds references, unknown selected IDs, and empty populations are rejected.
Unspecified split is assigned the configured non-Test split, without training split
generation. Directory/ZIP ingestion reuses Goal 1's safe member handling and only
loads its Development/Validation members. Direct Test filenames and Test split
configuration are rejected. Do not put protected Test rows in a Development file.

Runtime requests contain only the configured prompt and fixed question, rubric,
student response, and application scope key (canonical adapter). They exclude the
reference score, TA output, record provenance, and any optimizer state. Teacher
`reference_solution`, if present in the question, remains legitimate rubric context.
Blank student text yields Human Review without a provider call.

## Original company adapter

Supply an authorized company prompt as a private local file. Its exact contents,
source repository and identity metadata are not included. The public
`evaluation-company.example.json` uses placeholder paths only.

The adapter uses **TEXT-MODE ADAPTED** input through Codex task transport. It is
not production-equivalent: image/OCR extraction, native message roles and production
runtime settings are not reproduced. Instructions follow the supplied prompt bytes.

Teacher criterion IDs are mapped to deterministic UUIDv5 values, with reversible
mapping back to original IDs. Descriptions and maxima remain unchanged; question
text maps to `question_text`, and teacher reference solution to `question_intent`.
The student answer maps to `student_page_extracted_text`. `rubric_language` can be
supplied in `source_metadata`; otherwise Thai script in the question selects Thai,
and English is the default. Other explicit languages are unsupported, not guessed.

Company output uses `extracted_answer`, `ai_feedback`, `needs_human_review`, and
`criterion_scores` with `rubric_criterion_id`, `score`, `rationale`. It must cover
exactly the teacher criteria with unique IDs, nonempty rationale, finite nonnegative
scores (company precision: two decimal places), and no maximum violations. The
normalized total is the sum of criterion scores; the company schema has no total.
Valid `needs_human_review: true` suppresses prediction entirely. Invalid schemas,
duplicate JSON keys, wrong criteria, and invalid bounds are reported as invalid,
never repaired or clamped. Explicitly unsupported inputs consume no provider call.

## Metrics and comparisons

All adapters use the same `metrics.calculate_metrics` Decimal arithmetic:

- MAE: mean of `abs(prediction - reference)` over directly scored labeled records.
- Normalized MAE: mean of `abs(prediction - reference) / that record's rubric maximum`.
  This is not pooled absolute error divided by pooled maxima.
- Exact match: exact numeric equality, with no rounding, over the same accuracy population.
- Direct-score coverage and Human Review, invalid, unsupported, provider-failure,
  and pending rates: outcome count divided by **all eligible selected records**.

Every rate includes numerator/denominator; accuracy includes `accuracy_denominator`.
No accuracy pairs yields null MAE/exact match, not zero. Every report includes overall,
subject, subject+rubric, and label-provenance groups. `human_derived` plus
`score_origin: original_ta` identifies TA/instructor-derived labels; other human
labels remain separate. AI-derived agreement is never verified instructor accuracy.

Paired reports use the intersection of directly scored stable record IDs. They show
both MAEs and exact matches on that intersection, signed `B - A` MAE difference,
absolute difference magnitude, and relative `(MAE_B - MAE_A) / MAE_A` (null if MAE_A
is zero or there are no common records). Outcome-rate differences use the shared full
eligible population. Newly/lost direct IDs remain separate from accuracy metrics.
The same breakdowns and sample sizes are provided for paired reports. Fewer than 30
common direct observations is flagged exploratory; this engineering threshold does
not imply statistical validity at 30. Identical prompt hashes are explicitly marked;
neither stochastic differences nor identical content justify superiority claims.

## Persistence and failure behavior

Each versioned experiment directory contains:

- `inputs.json`: exact resolved config, normalized selected records, prompt texts,
  source hashes, dataset/split hashes, and adapter identity.
- `manifest.json`: sealed input hashes, code hashes, timestamp, experiment ID.
- `checkpoint.json`: sealed write-ahead entries, request/response hashes, raw model
  responses, timestamps, requested/effective identity, failure categories, outcomes.
- `provider-call-ledger.json`: readable sealed copy of checkpoint call entries.
- `invocations.jsonl`: Codex provider's process arguments and attempt/completion events.
- `outcomes.json` and `results.json`: normalized outcomes, metrics, paired reports.

The checkpoint is authoritative during interruption; derived files are regenerated
on resume. It is written before a provider call. OS file locking prevents concurrent
writers; an interrupted process releases the lock automatically. Completed raw
responses can be normalized on resume without a new call. Failed/uncertain calls
are never sent again. Source files need not remain present after snapshotting.
Resume rejects config changes, input/checkpoint tampering, and evaluator code changes.
`--inspect` verifies the stored snapshot and recomputes results without live calls.
Hashes detect accidental changes; they are not externally signed attestations.

Codex uses the configured model with read-only child sandbox, isolated work directory,
existing authentication, ignored user configuration, and disabled request/stream
retries. A requested model is never silently replaced. Identity is `UNVERIFIED`
unless the transport reports it; matching transport-reported identity is labeled `VERIFIED`,
not inferred from the model's self-description.

CLI exit codes: 0 for successful completion or validation, 1 for errors/incomplete
or budget-exhausted runs, 2 for completed runs containing invalid/unsupported/provider
failure outcomes. Human Review alone is a valid completed evaluation.

Run offline acceptance with:

```powershell
python -m unittest discover -s tests -v
```

The published suites use synthetic fixtures and mocked providers. Private historical
dataset tests and experiment artifacts are not included in the public checkout.


See [shared model configuration](model_configuration.md) for environment variables and CLI overrides.

## OpenRouter evaluation

OpenRouter is available only for evaluation, with per-variant models, structured
JSON, explicit external-data authorization, and no automatic retries or fallback.
See the [model pilot setup](openrouter-model-benchmark.md) for private key handling,
the five-record public template, validation-only and eventual live commands,
metadata artifacts, and the guarded offline test command. Validation does not
read API credentials or contact OpenRouter. Training behavior is unchanged.
