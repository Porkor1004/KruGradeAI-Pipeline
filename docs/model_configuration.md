# Shared model configuration

Training and evaluation use the same resolver and Codex provider factory. Copy
`examples/pipelines/.env.example` beside your private JSON config as `.env`.
The original local `configs/` directory stays private and ignored. Public templates
never replace working runtime configuration. Relative paths resolve beside JSON;
adjust them after copying. Without a training config, `.env` comes from the cwd.

Precedence: explicit CLI override > explicit JSON > process environment > adjacent
`.env` > model-route defaults. The offline templates explicitly set their mock
provider, overriding `LLM_PROVIDER`. Do not add credentials to model identifiers.

| Environment variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | `codex_cli`; training also supports `schema_mock`, evaluation `mock` |
| `GRADER_MODEL` | Training Grader |
| `REFLECTOR_MODEL` | Training Reflector |
| `REFINER_MODEL` | Training Refiner |
| `EVALUATION_MODEL` | Fixed-prompt evaluation and training's internal Validation |
| `LLM_TIMEOUT_SECONDS` | Positive provider timeout |
| `REASONING_EFFORT` | Optional supported Codex effort |
| `MAX_OPTIMIZATION_ITERATIONS` | Training iteration cap |
| `MAX_LLM_CALLS` | Training call cap |
| `OPTIMIZATION_PATIENCE` | Training selection patience |
| `AUTO_RETRY` | Must be false |
| `ENABLE_CHECKPOINT` | Training resume support |

Per-role environment keys also accept `_REASONING_EFFORT` and `_TIMEOUT_SECONDS`
after `GRADER`, `REFLECTOR`, `REFINER`, or `EVALUATION`. JSON `role_settings` maps
role names (`grader`, `reflector`, `refiner`, `evaluation_grader`,
`validation_grader`, `heldout_grader`) to `reasoning_effort` and/or `timeout_seconds`.
Reasoning effort requires Codex; mock providers reject it. Accepted syntax is
`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`; actual model support
must be established separately. No live availability is claimed here.

```powershell
python -m krugradeai train --config examples/pipelines/train.example.json --grader-model example-grader --reflector-model example-reflector --refiner-model example-refiner --evaluation-model example-evaluator --show-model-config
python -m krugradeai evaluate --config examples/pipelines/evaluation.example.json --model example-evaluator --show-model-config
```

These commands show resolved settings without opening datasets or invoking a provider.
Shared flags are `--provider`, `--reasoning-effort`, `--timeout-seconds`, and `--model`.
Training also accepts the four role-specific flags shown above. Resume rejects
route overrides to preserve saved execution identity.

Live runs require an installed, authenticated Codex CLI and explicit `--live`.
Keep its auth store outside this repository. No API-key provider is implemented.
Requested model identities are recorded separately from provider-reported identity:
`VERIFIED` requires matching transport evidence, `UNVERIFIED` means success without
that evidence, and `FAILED` means failure. There is no silent model fallback.
