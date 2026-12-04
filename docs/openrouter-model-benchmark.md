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

No existing key is needed for implementation or offline tests. Live execution of
the evaluation transport now requires approved monetary settings as well as the
ten-attempt limit. The private pilot configuration remains unchanged and blocked.
The public template deliberately contains null values, not approved prices.

## Mandatory monetary approval

Before live execution, the owner must supply and approve these `openrouter` fields:

| Field | Required meaning |
| --- | --- |
| `budget_approved` | Set true only after explicit approval of the full policy |
| `max_cost_usd` | Positive total USD budget shared by both models |
| `ledger_path` | One persistent local SQLite file, shared by every run/process |
| `max_input_tokens` | Approved maximum billed input tokens per request |
| `max_tokens` | Approved maximum completion tokens; currently 2048 |
| `model_pricing[model].input_usd_per_million` | Verified input price ceiling for that exact model |
| `model_pricing[model].output_usd_per_million` | Verified completion price ceiling for that exact model |
| `model_pricing[model].pricing_source` | Source supporting those ceilings |
| `model_pricing[model].pricing_verified_at` | Timezone-aware verification timestamp, not in the future |
| `model_pricing[model].input_bound_source` | Evidence for the tokenizer and all billed framing/schema overhead |
| `model_pricing[model].input_overhead_tokens` | Verified upper bound for overhead beyond serialized UTF-8 request bytes |
| `model_pricing[model].utf8_bound_verified` | Explicit confirmation that this byte-based bound covers every eligible route |

The two model entries are `google/gemini-3.8-flash` and `z-ai/glm-5.3-flash`.
Do not treat the November 27 snapshot as current verified pricing. A timestamp is
an owner-supplied attestation, not an automatic online verification. If token or
pricing bounds cannot be supported, execution must remain blocked. Pin
`provider_slug` if the evidence only applies to a particular provider.

### Safety Remediation v2 evidence requirements

The legacy source/timestamp fields above no longer establish readiness by themselves.
Each model additionally needs five entries under `model_pricing[model].evidence`:
`input_pricing`, `output_pricing`, `tokenizer`, `framing`, and `additional_billables`.
Every entry needs an identifiable HTTPS source or `document:sha256:<64 hex digits>`,
the exact `model_id`, `provider_scope` (the pinned provider or `all_eligible_routes`),
explicit claims, timezone-aware `verified_at`, `valid_until`, and `reviewed_at`,
an identified `reviewed_by`, and `operator_approved=true`. Verification must precede
review; neither may be in the future. Validity must be current and span no more
than seven days from verification. These are structural and operator-attestation
checks, not automatic verification of a source's truth.

Required claims must match the configured values exactly:

| Evidence category | Claims |
| --- | --- |
| `input_pricing` / `output_pricing` | `usd_per_million`: decimal string matching the corresponding ceiling |
| `tokenizer` | `utf8_bytes_upper_bound=true`, `max_input_tokens`: configured integer limit |
| `framing` | `input_overhead_tokens`: configured integer, `includes_system_schema_roles_metadata=true` |
| `additional_billables` | `covered_by_input_output_ceilings=true`, `completion_includes_reasoning=true`, `no_other_charges=true`, `max_output_tokens`: configured integer |

If actual billable categories cannot satisfy those claims, this transport remains
blocked; do not approve unsupported claims just to pass validation.

`provider_spending_protection` is also mandatory: `cap_usd` must be no greater than
the application budget, with a non-secret `scope_label`, a `credential_sha256`
binding to the independently capped credential, `non_resetting=true`, and
`covers_all_billable_usage=true`. Its reviewed evidence uses `model_id=openrouter-account`
and claims matching those five fields. The operator must independently establish
that the cap applies to the actual credential/account used. The application neither
changes key settings nor authenticates cap evidence during offline validation.
At authorized execution the guard checks the credential fingerprint locally; a
different credential fails before dispatch. No real fingerprint was obtained here.

The public template leaves all new evidence and cap approvals unset/false. The
private configuration is unchanged. `evidence_status` reports presence, structural
validity and operator approval separately; `live_ready` stays false until all
requirements and the existing ledger check pass.

The input check uses the full serialized request's UTF-8 byte length plus the
explicitly verified overhead. This is deliberately conditional on model-specific
evidence; it is not asserted to work for arbitrary tokenizers. Oversized requests
are rejected without truncating questions, answers, prompts, or rubrics. The
reservation charges the entire configured input allowance plus the maximum output
allowance at the approved per-model prices, rounded upward to 18 decimal places.
Routing receives input/output price ceilings and a zero per-request fee ceiling.

SQLite `BEGIN IMMEDIATE` transactions and full synchronous commits serialize
reservations across processes. A request fingerprint is unique; replaying the
same payload cannot create another charge or API attempt. Pending/uncertain
reservations block all further dispatch. Settled costs release only the unused
portion; missing/nonfinite/negative cost, inconsistent token usage, BYOK or absent
BYOK attribution, transport uncertainty, and overruns halt the shared ledger.
Uncertain charges are never released automatically. A policy fingerprint rejects
budget/price/limit changes against an existing ledger. Restarting or starting a
new evaluation run does not reset this ledger.

### Explicit initialization and finalization

Normal operation opens SQLite with `mode=rw`; it cannot create a missing file.
Schema version 2, required tables/columns, integrity checks, policy metadata and
accounting invariants are verified before every transaction. Missing, empty,
truncated, incomplete, mismatched-version or corrupted ledgers are rejected without
recreating structures. Old ledgers require operator investigation, not an automatic
migration or reset.

`openrouter_budget.initialize_ledger(settings, operator_confirmed=True)` is a
separate operator-only initialization function. It requires approved settings,
uses exclusive file creation, and refuses to overwrite any existing path. Evaluation
never invokes it. No operational ledger initialization has been performed as part
of this remediation. Tests create only synthetic database fixtures directly.

A reservation remains unresolved through response/secret/schema checks, usage
validation, rubric normalization, and durable checkpoint/outcome recording. The
runner acknowledges completion only afterward; that final transaction reconciles
cost and marks the charge settled. Invalid responses halt the ledger while retaining
the reservation. A crash between checkpoint persistence and settlement blocks resume
and new dispatch until explicit operator reconciliation; it cannot silently finalize
or release the reservation. Partial valid token/cost fields remain available with
missing fields represented as null, and original safe usage metadata is retained.

Use a local disk with reliable SQLite locking, outside a synchronized/network
filesystem. Never delete or replace the ledger to evade its limit. There is no
automatic recovery/reset command; unresolved charges require manual reconciliation
and a separately reviewed procedure. Reported costs remain provider assertions.
If a provider bills above its advertised ceiling, the application records the
overrun and stops but cannot reverse the charge. A dedicated provider-side key cap
is still necessary for a billing-side hard ceiling. No server-side cap is checked
online or configured by offline validation; independently reviewed evidence of it
is now a required readiness condition.

Validation can report `status=validated_offline` while also reporting
`live_ready=false` with explicit `live_blockers`. Missing approval, prices, ledger,
or input-bound evidence blocks dispatch before credential resolution or snapshots.
The legacy budgeted transport remains available only for its existing configs;
the public pilot template selects this new evaluation transport. The
`human_reference_five` profile rejects the legacy transport so it cannot bypass
the v2 evidence and provider-cap requirements.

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
Absent cost/usage remains unknown and now halts further dispatch while retaining
the unresolved reservation; known cost is preserved after output failure.
HTTP authentication/rate-limit failures and invalid outputs are distinguished.
Error response bodies are never logged. Raw and decoded JSON, nested strings and
keys, metadata, final serialized predictions, and evaluation persistence values
are checked for credential echoes. Detection fails closed with sanitized errors.
The credential guard is initialized before the first input snapshot, and again on
resume even when no provider executes. Guard initialization failure stops without
persisting artifacts. New OpenRouter artifact writes check the exact serialized
bytes before atomic replacement. Inspection of saved OpenRouter evaluations also
requires an initialized guard; validation-only remains credential-free.

Metrics retain explicit denominators for MAE, normalized MAE, exact match, coverage,
human-review and invalid rates. Usage/cost/elapsed-time summaries are per variant.
Five examples provide an engineering smoke benchmark, not statistical superiority.
Model comparisons deliberately compare different model identities, unlike
prompt comparisons which must hold the model constant.

Protocol references: [structured JSON output](https://openrouter.ai/docs/guides/features/structured-outputs)
and [API reference](https://openrouter.ai/docs/api/reference/overview).
