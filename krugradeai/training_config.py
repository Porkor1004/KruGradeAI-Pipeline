"""Central reusable training configuration. Explicit JSON > environment > .env > defaults."""
import json
import os
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from krugradeai.models import Contract
from krugradeai.model_routing import ModelRoutes
from krugradeai.model_configuration import RoleSettings, environment, model_fields, validate_routes


class TrainingConfig(Contract):
    runtime: Literal['codex_cli', 'schema_mock'] = 'codex_cli'
    models: ModelRoutes = Field(default_factory=ModelRoutes)
    max_iterations: int = Field(default=3, ge=1, le=10)
    max_calls: int = Field(default=500, ge=1)
    patience: int = Field(default=2, ge=1)
    auto_retry: Literal[False] = False
    enable_checkpoint: bool = True
    seed: int = 42
    validation_fraction: float = Field(default=0.2, gt=0, lt=1)
    grouping_policy: Literal['source', 'question'] = 'source'
    missing_validation: Literal['error', 'retain_parent'] = 'error'
    output_root: str = 'artifacts/training-runs'
    prompt_file: str | None = None
    executable: str | None = None
    temp_root: str | None = None
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)

    reasoning_effort: Literal['none','minimal','low','medium','high','xhigh','max'] | None = None
    role_settings: dict[str, RoleSettings] = Field(default_factory=dict)

    @model_validator(mode='after')
    def validate_models(self):
        for model in self.models.model_dump().values():
            if model.startswith('-') or any(c.isspace() for c in model):
                raise ValueError('Models must be single non-option identifiers')
        return validate_routes(self)


ENV_FIELDS = {'LLM_PROVIDER': 'runtime', 'MAX_OPTIMIZATION_ITERATIONS': 'max_iterations',
              'MAX_LLM_CALLS': 'max_calls', 'OPTIMIZATION_PATIENCE': 'patience',
              'AUTO_RETRY': 'auto_retry', 'ENABLE_CHECKPOINT': 'enable_checkpoint'}
ENV_ROLES = {'GRADER_MODEL': 'grader', 'REFLECTOR_MODEL': 'reflector',
             'REFINER_MODEL': 'refiner', 'EVALUATION_MODEL': 'validation_grader'}


def load_training_config(path=None, *, env=None, overrides=None):
    path = Path(path).resolve() if path else None
    base = path.parent if path else Path.cwd()
    variables = environment(base,env)
    data, models = {}, {}
    for key, field in ENV_FIELDS.items():
        if key in variables:
            value = variables[key]
            if field in ('auto_retry', 'enable_checkpoint'):
                if value.lower() not in ('true', 'false'):
                    raise ValueError('Boolean configuration requires true or false')
                value = value.lower() == 'true'
            data[field] = value
    explicit=json.loads(path.read_text(encoding='utf-8-sig')) if path else {}
    data.update(model_fields(variables,explicit,'training',overrides))
    for field in ('output_root', 'prompt_file', 'temp_root'):
        if data.get(field):
            data[field] = str((base / data[field]).resolve())
    if data.get('executable') and any(c in data['executable'] for c in ('/', '\\')):
        data['executable'] = str((base / data['executable']).resolve())
    return TrainingConfig.model_validate(data)
