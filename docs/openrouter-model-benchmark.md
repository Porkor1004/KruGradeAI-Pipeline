# OpenRouter evaluation-only model pilot

This is a new **5 records × 2 models = at most 10 inference attempts** profile.
It does not execute the older two-prompt, twenty-call pilot. Training, Codex and
Mock provider implementations are unchanged. No live API request is part of
preparation or offline tests.

## Private setup

Keep configurations in ignored `configs/`, prompts in ignored `local-config/`,
datasets in ignored `private-data/`, and outputs in ignored `artifacts/`.
The public template is
[`openrouter-pilot.example.json`](../examples/pipelines/openrouter-pilot.example.json).
Its record IDs are placeholders, never student identifiers. Do not place credentials
in JSON configuration, model names, source code, command history or committed files.

The evaluation transport reads `OPENROUTER_API_KEY` from the process environment
only when `generate()` executes. If absent, it reads that assignment from the
private `key_file` (for example `configs/.env`). Environment takes precedence.
Validation does not read either credential source and makes no authentication or
catalog request. Model routing is specified in JSON or public model environment
variables; OpenRouter config loading deliberately does not parse dotenv credentials.

Example private dotenv assignment (placeholder only):

```dotenv
OPENROUTER_API_KEY=REPLACE_LOCALLY_WITH_YOUR_PRIVATE_KEY
```

No existing key has been inspected or validated for this implementation. Configure
account-side spending controls separately before approving any live use. This
profile enforces the ten-attempt run limit, not a dollar spending ceiling; reported
cost is recorded when supplied. The pre-existing legacy budgeted mode remains
available for its existing configurations and is not selected by this template.

## Frozen inputs and eligibility

Both variants use the exact same file and SHA-256:
`449769f78905c5f93f7b50a7339ea75e93a36e103f257294cc86f177b90722a4`.
The model IDs are exactly `google/gemini-3.8-flash` and `z-ai/glm-5.3-flash`.
No aliases, fallback models, or model-list routing are supplied. Current account
availability and structured-output support have **not** been live-validated.
Unavailable/unsupported routes fail rather than silently switch.

The opt-in `human_reference_five` profile requires five distinct Development IDs,
the canonical adapter, original-student answers, `score_origin=original_ta`,
`label_origin=human_derived`, `ocr_review_origin=human`, and
`benchmark_eligible=true`. It rejects AI labels for this initial human-reference
pilot only. This is based on historical source-owner provenance, not a new
independent adjudication. AI examples remain supported by ordinary evaluations
and future separately reported AI-reference tracks.

The locally prepared cohort maximizes available attempt diversity over five mathematics-heavy
Signals and Systems scopes. No authoritative multi-subject human cohort was found;
synthetic Optimization/Statistics labels are not substituted. Historical dataset
and prompt bytes are copied intact into private directories; historical splits
and manifests are never rewritten. Paired calls use the same question, answer,
rubric, scoring instructions, output schema and 120-second timeout. Only model ID
differs. Reference scores and provenance stay out of the request.

For the historical single-subject file, `dataset_subject` explicitly supplies the
missing subject during evaluation loading only. A conflicting existing subject is
rejected. This does not rewrite the dataset or change the training loader.

## Commands

From the repository root, for the prepared private configuration:

```powershell
# Local validation only: no key reads, provider construction or network requests.
python -m krugradeai evaluate --config configs/openrouter-model-pilot.json --validate-only

# Full offline discovery; real secrets/network/private historical data are blocked.
python -X utf8 tools/run_offline_tests.py

# DOCUMENTED ONLY. Requires explicit authorization before anyone executes it.
python -m krugradeai evaluate --config configs/openrouter-model-pilot.json --live --authorize-external-data
```

The template cannot validate until private files and private record IDs are supplied.
The live command is not part of preparation. `--live` alone is insufficient: external
student-data authorization is also required. Failed or uncertain cells are not
retried on resume. Do not create new runs merely to evade the attempt limit.

## Protocol and artifacts

One non-streaming POST per attempt uses a native system message with unchanged
prompt bytes and a separate adapter-built user message. Strict JSON Schema and
`provider.allow_fallbacks=false` / `require_parameters=true` are sent. Redirects,
automatic retries, response healing and automatic model substitution are disabled.
Returned output is schema-validated and then checked by the existing rubric/grade
validator. Missing/invalid/review results never become zero scores.

The existing `inputs.json`, `manifest.json`, `checkpoint.json`, `outcomes.json`,
`provider-call-ledger.json` and `results.json` remain the run artifacts.
`invocations.jsonl` records sanitized provider metadata. The ledger captures the
requested model, reported model, exact-match identity status, upstream provider,
request ID, elapsed seconds, supplied token counts and supplied cost. Exact model
match means **provider-reported identity**, not independent weights attestation.
Absent cost/usage remains unknown; known cost is preserved after output failure.
HTTP authentication/rate-limit failures and invalid outputs are distinguished.
Error response bodies are never logged. Credential echoes in outputs are rejected.

Metrics retain explicit denominators for MAE, normalized MAE, exact match, coverage,
human-review and invalid rates. Usage/cost/elapsed-time summaries are per variant.
Five examples provide an engineering smoke benchmark, not statistical superiority.
Model comparisons deliberately compare different model identities, unlike
prompt comparisons which must hold the model constant.

Protocol references: [structured JSON output](https://openrouter.ai/docs/guides/features/structured-outputs)
and [API reference](https://openrouter.ai/docs/api/reference/overview).
