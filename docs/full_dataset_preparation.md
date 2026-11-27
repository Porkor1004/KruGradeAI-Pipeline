# Authorized dataset preparation

Run from the pipeline checkout with the data dependencies installed. Supply the original
`training-groups-signal320.zip` and `Untitled spreadsheet (1).xlsx` in the raw directory.
Preparation opens the workbook read-only, verifies the final worksheet is exactly
`usable-319`, and requires 183 nonblank rows with distinct response IDs. Only that
worksheet contributes records or evidence. ZIP members retain their own response,
generation, target, and source ancestry fields.

```powershell
python -m krugradeai.corrected_dataset --raw-dir ../data/raw --output-dir artifacts/authorized-usable-319-v3
```

The destination must be fresh. The prepared directory contains five JSONL partitions,
a physical-row ledger, duplicate relationships, an inventory audit, and a manifest
binding every partition and row to the cohort fingerprint. The audit-only verification
compares all records to their source locations and checks the partition hashes.

```powershell
python -m krugradeai.corrected_audit --prepared artifacts/authorized-usable-319-v3 --output-dir artifacts/authorized-usable-319-v3/checks
```

Validation requires original student work, a traceable TA score, human OCR review, and
a compatible teacher rubric. The private policy binds the source-owner attestation to
the workbook hash and final worksheet. It identifies each answer as original student
work and each `expected_score` as the TA/instructor grade. The ZIP identifies 169 TA
targets and 221 AI targets with AI-reviewed OCR. Validation contains 71 eligible
worksheet rows. The allocation keeps linked submissions together and uses rubric
scope coverage without using score values.

The historical 72-row Validation dataset and its legacy baseline metrics are invalid
for this cohort. Real runner inputs require the authorized manifest, either beside
the JSONL input or through the `cohort_manifest` configuration field. Preflight checks
each record against the manifest and rejects Held-out Test membership for evaluation
or optimization. Private datasets and results stay under Git-ignored `artifacts/`.
