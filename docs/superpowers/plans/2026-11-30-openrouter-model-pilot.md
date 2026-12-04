# OpenRouter model pilot implementation plan

Goal: prepare an evaluation-only, five-record, ten-call comparison using identical Frozen v3 bytes and the two explicitly requested models. No live requests or existing credential access are authorized.

Architecture: retain the existing evaluator/adapters and the pre-existing budgeted OpenRouter transport. Add a one-shot evaluation transport with lazy credentials and optional response accounting, selected by an explicit settings mode. Preserve Codex/Mock provider implementations and training behavior.

1. Add offline failing tests for credentials, request schema, metadata, identity mismatch, HTTP failures, redaction, missing usage, no retry, and mocked two-model evaluation.
2. Implement the evaluation transport and minimal configuration/factory/ledger integration. Validation must not load dotenv credentials.
3. Add an opt-in five-record human-reference pilot contract; select only original-student, original-TA, human-OCR, benchmark-eligible Development records. Reject insufficient provenance.
4. Add a public template and setup documentation. Put byte-identical private dataset/prompt copies and the selected record IDs in ignored directories. Do not rewrite historical datasets/manifests.
5. Run full offline unittest discovery with networking, existing dotenv/credential reads, and protected historical artifacts blocked. Fixture dotenv files are permitted. Report any historical-data tests that cannot run under the restrictions.
6. Verify ignored private paths, public diff privacy, unchanged Codex/Mock/training sources, and preserved unrelated work. Commit only feature dependencies; prepare a draft PR if checks pass. Never merge or execute the live pilot.

Review focus: error bodies containing secrets; absent or mismatched reported model; usage/cost missing on failures; identical payload settings across variants; mock tests accidentally inheriting a real key.
