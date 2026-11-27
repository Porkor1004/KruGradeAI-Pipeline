# Reusable training

Run from the repository root after installing `.[data]`. Training uses Development
for Grader, Reflector and Refiner; internal Validation selects releases. It never
discovers a Test partition. Teacher questions, rubrics and source labels remain
immutable. Only instructions and scoped rules are optimized.

## Commands

```powershell
python -m krugradeai train --dataset examples/pipelines/dataset.jsonl --config examples/pipelines/train.example.json --validate-only
python -m krugradeai train --dataset examples/pipelines/dataset.jsonl --config examples/pipelines/train.example.json
python -m krugradeai train --dataset examples/pipelines/additional.jsonl --config examples/pipelines/train.example.json --resume-best
```

These are schema-mock exercises. Zero scores are scripted, not model judgments.
The deterministic regression suite separately exercises supported improvements,
non-regression, selection, interruption recovery, and rollback with mock providers.

For live use, copy `examples/pipelines/train-live.example.json` into ignored
`configs/`, adjust relative output paths, and put `.env` beside it as described in
[model configuration](model_configuration.md). Supply your own canonical dataset:

```powershell
python -m krugradeai train --dataset private-data/your-development-validation.jsonl --config configs/train.json --validate-only
python -m krugradeai train --dataset private-data/your-development-validation.jsonl --config configs/train.json --live
```

Only the second command permits real provider calls. Model availability is not
established by parsing an identifier. There is no automatic fallback or retry.

## Dataset contract

Canonical JSONL has one object per line with:

- `id` and `subject`: nonempty stable identifiers and subject name.
- `question`: `id`, `text`, optional teacher `reference_solution`.
- `rubric`: `id`, `criteria` with unique `id`, `description`, positive `max_score`,
  and `total_score` equal to the sum of maxima.
- `response`: unique `id`, matching `question_id`, and `text`.
- `ta_output`: bounded `total_score` and optional `criterion_scores`. Each criterion
  reference needs explicit provenance matching its criterion, question and response.
  Total-only references use an empty list; missing criterion labels are never invented.
- `split`: `development` or `validation`. If omitted, deterministic grouping and
  `validation_fraction` create the split. Related attempts must be grouped together.
- `provenance`: `source`, `item_id`, `label_origin` (`human_derived`, `ai_derived`,
  or `unverified`), with optional lineage fields such as `split_group` and `source_ids`.
  Declaring a provenance value is not independent evidence that it is true.
- Optional `source_metadata`: object retained outside grader requests.

Use decimal strings for scores. See [synthetic rows](../examples/pipelines/dataset.jsonl).
CSV uses these same columns with JSON in nested fields. Directory inputs contain
`development.jsonl` and `validation.jsonl`, or `dataset.json` with schema
`krugradeai-training-v1` and `development`/`validation` filenames (or a `records`
filename). ZIPs require that manifest. Unsafe member paths and Test filenames are
rejected. Do not disguise protected Test data as Development. Duplicate conflicts,
leakage across splits, incompatible rubrics and missing required Validation fail.

## Configuration

JSON accepts `runtime` (`codex_cli` or `schema_mock`), `models`, `max_iterations`,
`max_calls`, `patience`, `auto_retry` (false), `enable_checkpoint`, `seed`,
`validation_fraction`, `grouping_policy` (`source` or `question`),
`missing_validation` (`error` or `retain_parent`), `output_root`, `prompt_file`,
`executable`, `temp_root`, `timeout_seconds`, `reasoning_effort`, and `role_settings`.
Relative config paths resolve beside the JSON. `--dataset` resolves from the shell.
See [shared configuration](model_configuration.md) for precedence and role keys.

## Incremental training and recovery

```powershell
python -m krugradeai train --dataset private-data/additional.jsonl --config configs/train.json --resume-best --live
python -m krugradeai train --dataset private-data/additional.jsonl --config configs/train.json --resume-best artifacts/training-runs/PARENT_RUN --live
python -m krugradeai train --resume artifacts/training-runs/INTERRUPTED_RUN --live
python -m krugradeai inspect artifacts/training-runs/SELECTED_RUN
python -m krugradeai rollback artifacts/training-runs/CHILD_RUN
```

Replace placeholder run paths. Omit `--live` for saved schema-mock runs.
Parent Development is deduplicated and retained, inherited Validation is revalidated,
and new scopes require independent Validation. Selection uses pooled MAE with an
inherited-Validation non-regression gate per scope; earlier versions win ties.
No supported improvement retains the parent instructions. Rollback changes only
the latest pointer; it does not rewrite releases.

Resume uses saved config and snapshots. Completed responses replay without new
calls. Every attempt is journaled before dispatch; failed or uncertain in-flight
attempts are not automatically repeated. The original hard budget remains in force.
`enable_checkpoint=false` disables resume. Concurrent runs cannot share a run lock.

## Outputs

Each run contains configuration, immutable input snapshots/hashes, call accounting,
histories and candidates, selection decisions, a release manifest, and a single
`system-prompt.txt`. `inspect` checks integrity. Inference callers use
`krugradeai.system_prompt_export.runtime_input(question, rubric, response)` to bind
scoped instructions to exact teacher content. Unknown scopes use general instructions.
All output belongs under ignored `artifacts/`; it may contain private answers/scores.
