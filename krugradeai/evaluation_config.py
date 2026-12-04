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
from krugradeai.openrouter_provider import OpenRouterSettings
from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings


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
    dataset_subject: Text | None = None
    dataset: str
    split: Literal['development', 'validation']
    prompts: list[PromptVariant] = Field(min_length=1)
    model: Text = Field(default_factory=lambda: ModelRoutes().evaluation_grader)
    provider: Literal['codex_cli', 'mock', 'openrouter'] = 'codex_cli'
    openrouter: OpenRouterSettings | EvaluationOpenRouterSettings | None = None
    experiment_type: Literal['prompt_comparison', 'model_comparison'] = 'prompt_comparison'
    pilot_profile: Literal['human_reference_five'] | None = None
    benchmark_profile: Literal['ten_model_100', 'four_model_50'] | None = None
    execution_order: Literal['record_major', 'model_major'] = 'record_major'
    preparation_only: bool = False
    benchmark_manifest: str | None = None
    benchmark_manifest_sha256: str | None = Field(default=None,pattern='^[0-9a-f]{64}$')
    benchmark_selection: str | None = None
    benchmark_selection_sha256: str | None = Field(default=None,pattern='^[0-9a-f]{64}$')
    benchmark_eligibility_policy: Literal['strict_original_ta','authorized-development-text-screening-v1'] = 'strict_original_ta'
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

    def monetary_readiness(self):
        if self.provider!='openrouter' or not isinstance(self.openrouter,EvaluationOpenRouterSettings):
            return dict(blockers=[],evidence_status={},ledger_verified=False)
        models=[p.model or self.model for p in self.prompts]
        blockers=self.openrouter.readiness_errors(models)
        verified=False
        if not blockers:
            from krugradeai.openrouter_budget import BudgetLedger
            try:
                BudgetLedger(self.openrouter).verify()
                verified=True
            except Exception:blockers.append('ledger_not_initialized_or_invalid')
        return dict(blockers=blockers,evidence_status=self.openrouter.evidence_status(models),ledger_verified=verified)
    role_settings: dict[str, RoleSettings] = Field(default_factory=dict)

    @model_validator(mode='after')
    def check(self):
        if self.benchmark_profile:
            from krugradeai.benchmark_preparation import MODELS, FOUR_MODELS
            subset=self.benchmark_profile=='four_model_50'
            models=FOUR_MODELS if subset else MODELS
            if (self.provider!='openrouter' or self.split!='development' or self.experiment_type!='model_comparison'
                or [p.model or self.model for p in self.prompts]!=list(models)
                or self.max_calls!=(200 if subset else 1000) or self.reasoning_effort!='high'):
                raise ValueError('Benchmark requires its exact model order, call limit and Development high-reasoning configuration')
            if subset and (self.execution_order!='model_major' or not self.benchmark_selection
                or not self.benchmark_selection_sha256 or not isinstance(self.openrouter,EvaluationOpenRouterSettings)
                or self.failure_policy!='stop'):
                raise ValueError('Subset requires frozen selection, model-major execution and guarded fail-stop transport')
            if self.limit is not None or self.record_ids is not None:
                raise ValueError('Benchmark selection must come exclusively from its immutable manifest')
        if self.benchmark_profile!='four_model_50' and (self.benchmark_selection or self.benchmark_selection_sha256):
            raise ValueError('Subset selection requires the four-model profile')
        if self.provider=='openrouter' and self.openrouter is None:
            self.openrouter=EvaluationOpenRouterSettings()
        if self.pilot_profile and not isinstance(self.openrouter,EvaluationOpenRouterSettings):
            raise ValueError('The v2 pilot requires the guarded evaluation transport')
        if self.provider=='openrouter' and isinstance(self.openrouter,OpenRouterSettings) and self.openrouter.synthetic_only:
            raise ValueError('Evaluation requires non-synthetic OpenRouter spending settings')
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
    explicit=json.loads(path.read_text(encoding='utf-8-sig'))
    process=os.environ if env is None else env
    selected_provider=(overrides or {}).get('provider',explicit.get('provider',process.get('LLM_PROVIDER')))
    if selected_provider=='openrouter':
        # Routing settings only. Credentials/dotenv remain unread until live generate().
        keys=['LLM_PROVIDER','LLM_TIMEOUT_SECONDS','REASONING_EFFORT','EVALUATION_MODEL',
              'EVALUATION_TIMEOUT_SECONDS','EVALUATION_REASONING_EFFORT']
        variables={k:process[k] for k in keys if k in process}
    else: variables=environment(base,env)
    data=model_fields(variables,explicit,'evaluation',overrides)
    if data.get('openrouter'):
        for field in ('key_file','budget_directory','ledger_path'):
            if data['openrouter'].get(field):data['openrouter'][field]=str((base/data['openrouter'][field]).resolve())
    for field in ('dataset','output_directory','temp_root','mock_responses','benchmark_manifest','benchmark_selection'):
        if data.get(field):data[field]=str((base/data[field]).resolve())
    if data.get('executable') and any(c in data['executable'] for c in ('/','\\')):
        data['executable']=str((base/data['executable']).resolve())
    for prompt in data.get('prompts',[]):
        for field in ('file','release','source_identity_file'):
            if prompt.get(field):prompt[field]=str((base/prompt[field]).resolve())
    return EvaluationConfig.model_validate(data)


def load_records(config):
    if config.benchmark_profile:
        from krugradeai.benchmark_preparation import load_benchmark_records
        return load_benchmark_records(config)
    raw,sources=read_rows(config.dataset)
    selected={}; identities={}; rubrics={}
    for original in raw:
        if config.dataset_subject:
            declared=original.get('subject')
            question_id=original.get('question',{}).get('id','')
            declared=declared or (question_id.split('::',1)[0] if '::' in question_id else None)
            if declared and declared!=config.dataset_subject:raise ValueError('Configured dataset subject conflicts with record')
            original=dict(original,subject=config.dataset_subject)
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
