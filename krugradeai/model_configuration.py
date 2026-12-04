"""Shared configuration boundary and provider factory for training and evaluation."""
import json
import os
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from krugradeai.models import Contract

ROLES=('grader','reflector','refiner','evaluation_grader','validation_grader','heldout_grader')
ENV_ROLES={'GRADER_MODEL':'grader','REFLECTOR_MODEL':'reflector','REFINER_MODEL':'refiner',
           'EVALUATION_MODEL':'evaluation_grader'}


class RoleSettings(Contract):
    reasoning_effort: Literal['none','minimal','low','medium','high','xhigh','max'] | None = None
    timeout_seconds: float | None = Field(default=None,gt=0,allow_inf_nan=False)


class ResolvedRoute(Contract):
    role: Literal['grader','reflector','refiner','evaluation_grader','validation_grader','heldout_grader']
    model: str
    provider: Literal['codex_cli','mock','schema_mock','openrouter']
    timeout_seconds: float = Field(gt=0,allow_inf_nan=False)
    reasoning_effort: Literal['none','minimal','low','medium','high','xhigh','max'] | None = None
    auto_retry: Literal[False] = False

    @model_validator(mode='after')
    def valid(self):
        if not self.model or self.model.startswith('-') or any(c.isspace() for c in self.model):
            raise ValueError('Invalid requested model identifier')
        if self.model.startswith(('sk-','Bearer')):raise ValueError('Credential is not a model identifier')
        if self.provider not in ('codex_cli','openrouter') and self.reasoning_effort is not None:
            raise ValueError('Reasoning effort requires a supporting provider')
        return self


def environment(base,env=None):
    values={};path=Path(base)/'.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip() and not line.lstrip().startswith('#'):
                key,sep,value=line.partition('=')
                if not sep:raise ValueError('Invalid dotenv assignment')
                values[key.strip()]=value.strip().strip('\"\'')
    process=os.environ if env is None else env
    # A higher-priority global setting replaces lower-priority role defaults;
    # within one source layer, an explicit role setting remains more specific.
    for global_key,suffix in [('LLM_TIMEOUT_SECONDS','_TIMEOUT_SECONDS'),('REASONING_EFFORT','_REASONING_EFFORT')]:
        if global_key in process:
            for model_key in ENV_ROLES:
                role_key=model_key.removesuffix('_MODEL')+suffix
                if role_key not in process:values.pop(role_key,None)
    values.update(process)
    return values


def model_fields(variables,explicit,pipeline,overrides=None):
    """Resolve only supported fields, never serialize the ambient environment."""
    data={};models={};settings={}
    provider_field='runtime' if pipeline=='training' else 'provider'
    if 'LLM_PROVIDER' in variables:data[provider_field]=variables['LLM_PROVIDER']
    if 'LLM_TIMEOUT_SECONDS' in variables:data['timeout_seconds']=variables['LLM_TIMEOUT_SECONDS']
    if 'REASONING_EFFORT' in variables:data['reasoning_effort']=variables['REASONING_EFFORT']
    for key,role in ENV_ROLES.items():
        if key in variables:
            if pipeline=='training':models['validation_grader' if role=='evaluation_grader' else role]=variables[key]
            elif role=='evaluation_grader':data['model']=variables[key]
        prefix=key.removesuffix('_MODEL')
        values={field:variables[prefix+suffix] for suffix,field in [('_REASONING_EFFORT','reasoning_effort'),('_TIMEOUT_SECONDS','timeout_seconds')] if prefix+suffix in variables}
        values={field:value for field,value in values.items() if field not in explicit}
        if values:settings[role]=values
    data.update(explicit)
    for role,values in explicit.get('role_settings',{}).items():settings.setdefault(role,{}).update(values)
    if pipeline=='training':
        models.update(explicit.get('models',{}))
        if 'evaluation_grader' in explicit.get('models',{}) and 'validation_grader' not in explicit['models']:
            models['validation_grader']=explicit['models']['evaluation_grader']
        if explicit.get('model'):models['grader']=explicit['model'];data.pop('model',None)
        data['models']=models
    if overrides:
        for field,value in overrides.items():
            if field=='models':
                if pipeline=='training':data['models'].update(value)
                elif set(value)<={'evaluation_grader'}:
                    data['model']=value.get('evaluation_grader',data.get('model'))
                    if data.get('experiment_type','prompt_comparison')=='prompt_comparison':
                        data['prompts']=[dict(p,model=data['model']) for p in data.get('prompts',[])]
                    elif any(p.get('model') for p in data.get('prompts',[])):
                        raise ValueError('Model comparison uses explicit variant routes; change those in the run config')
                else:raise ValueError('Training role override used for evaluation')
            elif field=='provider':data[provider_field]=value
            elif field in ('reasoning_effort','timeout_seconds'):data[field]=value
            else:raise ValueError('Unsupported CLI override')
        # Global one-run settings override all role-specific settings too.
        for values in settings.values():
            for field in ('reasoning_effort','timeout_seconds'):
                if field in overrides:values[field]=overrides[field]
    data['role_settings']=settings
    return data


def resolve_route(config,role,model=None):
    if role not in ROLES:raise ValueError('Unsupported model role')
    canonical='evaluation_grader' if role in ('validation_grader','heldout_grader') else role
    settings=config.role_settings.get(role) or config.role_settings.get(canonical) or RoleSettings()
    model=model or (getattr(config.models,role) if hasattr(config,'models') else config.model)
    return ResolvedRoute(role=role,model=model,provider=config.runtime if hasattr(config,'runtime') else config.provider,
        timeout_seconds=settings.timeout_seconds if settings.timeout_seconds is not None else config.timeout_seconds,
        reasoning_effort=settings.reasoning_effort if settings.reasoning_effort is not None else config.reasoning_effort)


def validate_routes(config):
    if not set(config.role_settings)<=set(ROLES):raise ValueError('Unknown role settings')
    for role in ROLES if hasattr(config,'models') else ('evaluation_grader',):resolve_route(config,role)
    return config


def create_provider(config,role,*,invocation_log,output_model=None,model=None,transport_role=None):
    route=resolve_route(config,role,model)
    if route.provider=='openrouter':
        if role!='evaluation_grader':raise ValueError('OpenRouter is evaluation-only')
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings, EvaluationOpenRouterProvider
        if isinstance(config.openrouter,EvaluationOpenRouterSettings):
            return EvaluationOpenRouterProvider(model=route.model,settings=config.openrouter,role=role,
                invocation_log=invocation_log,timeout_seconds=route.timeout_seconds,reasoning_effort=route.reasoning_effort,
                output_model=output_model,unwrap=output_model is None)
        from krugradeai.openrouter_provider import OpenRouterProvider
        from krugradeai.grader import CLIGraderResponse
        return OpenRouterProvider(model=route.model,settings=config.openrouter,role=role,
            invocation_log=invocation_log,timeout_seconds=route.timeout_seconds,reasoning_effort=route.reasoning_effort,
            output_model=output_model or CLIGraderResponse,unwrap=output_model is None)
    if route.provider=='schema_mock':
        from krugradeai.schema_mock import SchemaMockProvider
        provider=SchemaMockProvider('grader' if role=='validation_grader' else role)
        provider.resolved_configuration=route.model_dump(mode='json')
        return provider
    if route.provider=='mock':raise ValueError('Evaluation mock responses are supplied by the evaluation runner')
    from krugradeai.codex_provider import CodexCLIProvider
    return CodexCLIProvider(model=route.model,role=transport_role or role,output_model=output_model,
        invocation_log=invocation_log,executable=config.executable,temp_root=config.temp_root,
        timeout_seconds=route.timeout_seconds,reasoning_effort=route.reasoning_effort,
        resolved_configuration=route.model_dump(mode='json'),disable_cli_retries=True)
