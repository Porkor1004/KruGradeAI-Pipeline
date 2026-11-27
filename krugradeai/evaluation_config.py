"""Configuration and canonical, non-Test inputs for reusable evaluation."""
import json
import os
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from krugradeai.models import Contract, Text
from krugradeai.model_routing import ModelRoutes
from krugradeai.model_configuration import RoleSettings, environment, model_fields, validate_routes
from krugradeai.training_data import read_rows, normalize, canonical, digest, identity_keys


class PromptVariant(Contract):
    name: Text
    file: str | None = None
    release: str | None = None
    adapter: Literal['canonical_v1', 'company_question_v1'] = 'canonical_v1'
    sha256: str | None = None
    source_identity_file: str | None = None
    model: str | None = None

    @model_validator(mode='after')
    def source(self):
        if bool(self.file) == bool(self.release):
            raise ValueError('Exactly one prompt file or release directory is required')
        return self


class EvaluationConfig(Contract):
    dataset: str
    split: Literal['development', 'validation']
    prompts: list[PromptVariant] = Field(min_length=1)
    model: Text = Field(default_factory=lambda: ModelRoutes().evaluation_grader)
    provider: Literal['codex_cli', 'mock'] = 'codex_cli'
    experiment_type: Literal['prompt_comparison', 'model_comparison'] = 'prompt_comparison'
    max_calls: int = Field(default=40, ge=1)
    output_directory: str = 'artifacts/evaluation-runs'
    failure_policy: Literal['continue', 'stop'] = 'continue'
    auto_retry: Literal[False] = False
    record_ids: list[str] | None = None
    limit: int | None = Field(default=None, ge=1)
    executable: str | None = None
    temp_root: str | None = None
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    mock_responses: str | None = None
    reasoning_effort: Literal['none','minimal','low','medium','high','xhigh','max'] | None = None
    role_settings: dict[str, RoleSettings] = Field(default_factory=dict)

    @model_validator(mode='after')
    def check(self):
        if len({p.name for p in self.prompts}) != len(self.prompts):
            raise ValueError('Prompt variant names must be unique')
        for model in [self.model, *(p.model for p in self.prompts if p.model)]:
            if model.startswith('-') or any(c.isspace() for c in model):
                raise ValueError('Invalid model identifier')
        if self.experiment_type=='prompt_comparison' and any(p.model and p.model!=self.model for p in self.prompts):
            raise ValueError('Prompt comparisons must hold requested model constant')
        if self.record_ids is not None and (not self.record_ids or len(set(self.record_ids))!=len(self.record_ids)):
            raise ValueError('record_ids must be nonempty and unique')
        return validate_routes(self)


def load_config(path, *, env=None, overrides=None):
    path=Path(path).resolve(); base=path.parent
    variables=environment(base,env)
    explicit=json.loads(path.read_text(encoding='utf-8-sig'))
    data=model_fields(variables,explicit,'evaluation',overrides)
    for field in ('dataset','output_directory','temp_root','mock_responses'):
        if data.get(field):data[field]=str((base/data[field]).resolve())
    if data.get('executable') and any(c in data['executable'] for c in ('/','\\')):
        data['executable']=str((base/data['executable']).resolve())
    for prompt in data.get('prompts',[]):
        for field in ('file','release','source_identity_file'):
            if prompt.get(field):prompt[field]=str((base/prompt[field]).resolve())
    return EvaluationConfig.model_validate(data)


def load_records(config):
    raw,sources=read_rows(config.dataset)
    selected={}; identities={}; rubrics={}
    for original in raw:
        r=normalize(original)
        if r['split'] is None:r['split']=config.split
        if r['split']!=config.split:continue
        for key in identity_keys(r):
            if key in identities and identities[key]!=canonical(r):
                raise ValueError('Conflicting record identity')
            identities[key]=canonical(r)
        rubric_key=(r['subject'],r['rubric']['id'])
        if rubric_key in rubrics and rubrics[rubric_key]!=r['rubric']:
            raise ValueError('Conflicting fixed rubric')
        rubrics[rubric_key]=r['rubric']; selected[r['id']]=r
    if config.record_ids is not None:
        if not set(config.record_ids)<=selected.keys():raise ValueError('Unknown selected record ID')
        selected={key:selected[key] for key in config.record_ids}
    rows=sorted(selected.values(),key=lambda r:r['id'])
    if config.limit:rows=rows[:config.limit]
    if not rows:raise ValueError('No eligible records in selected split')
    return rows,dict(source_hashes=sources,dataset_sha256=digest(canonical(sources)),
                    split=config.split,split_sha256=digest(canonical(rows)),record_count=len(rows))
