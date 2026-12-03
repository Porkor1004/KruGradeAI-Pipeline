"""Evaluation-only one-shot transport. Credentials are resolved only at execution."""
import json
import os
import time
from decimal import Decimal, localcontext, ROUND_CEILING
from datetime import datetime, timezone, timedelta
import hashlib
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, build_opener
from urllib.parse import urlparse
from pydantic import Field
from krugradeai.models import Contract
from krugradeai.providers import LLMProvider
from krugradeai.grader import CLIGraderResponse, _unique_object, _reject_constant
from krugradeai.openrouter_provider import NoRedirect
from krugradeai.openrouter_budget import BudgetLedger, BudgetError, amount

# Exact official id -> canonical_slug mapping retrieved 2026-12-03.
# Evidence: https://openrouter.ai/api/v1/model/google/gemini-4-argon
# Snapshot: docs/openrouter-model-identity-evidence.json (no prefix/suffix matching).
CANONICAL_MODEL_IDENTITIES={
    'google/gemini-4-argon':'google/gemini-4-argon-20261013',
    'anthropic/claude-fable-5.1':'anthropic/claude-fable-5.1-20260831',
    'google/gemini-3.8-flash':'google/gemini-3.8-flash-20260902',
    'z-ai/glm-5.3-flash':'z-ai/glm-5.3-flash-20260826'}
# Additional exact mappings: docs/openrouter-activation-model-identities.json,
# retrieved from each official /api/v1/model/{id} endpoint on 2026-12-03.


def reconcile_key_usage(key,guard,before,cost):
    """Wait boundedly for delayed read-only accounting; never admit another POST."""
    expected=before+cost
    for attempt in range(5):
        snapshot=authenticated_metadata('key',key,guard);guard(snapshot)
        observed=smoke_key_usage(snapshot)
        if abs(observed-expected)<=Decimal('0.000000001'):return snapshot,observed
        if observed<before or observed>expected or attempt==4:raise BudgetError()
        time.sleep(2**(attempt+1))


def verify_model_identity(requested,reported):
    canonical=CANONICAL_MODEL_IDENTITIES.get(requested,requested)
    if reported not in (requested,canonical):raise OpenRouterEvaluationError('model_identity_mismatch')
    return canonical


class EvidenceRecord(Contract):
    source: str | None = None
    model_id: str | None = None
    provider_scope: str | None = None
    claims: dict = Field(default_factory=dict)
    verified_at: datetime | None = None
    valid_until: datetime | None = None
    operator_approved: bool = False
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None

    def status(self, model, claims, provider_scope):
        now=datetime.now(timezone.utc)
        source=urlparse(self.source or '')
        identified=(source.scheme=='https' and bool(source.netloc)) or (
            (self.source or '').startswith('document:sha256:') and len(self.source or '')==80
            and all(c in '0123456789abcdef' for c in self.source[16:]))
        dates=(self.verified_at,self.valid_until,self.reviewed_at)
        dated=all(d is not None and d.tzinfo is not None for d in dates)
        structural=bool(identified and self.model_id==model and
            self.provider_scope in (provider_scope,'all_eligible_routes') and
            all(type(self.claims.get(k)) is type(v) and self.claims[k]==v for k,v in claims.items()) and
            dated and self.verified_at<=self.reviewed_at<=now<self.valid_until
            and self.valid_until-self.verified_at<=timedelta(days=7))
        approved=bool(structural and self.operator_approved and (self.reviewed_by or '').strip())
        return dict(present=True,structurally_valid=structural,operator_approved=approved)


class ProviderSpendingProtection(Contract):
    cap_usd: Decimal | None = Field(default=None,gt=0,allow_inf_nan=False,max_digits=24,decimal_places=18)
    scope_label: str | None = None
    credential_sha256: str | None = Field(default=None,pattern='^[0-9a-f]{64}$')
    non_resetting: bool = False
    covers_all_billable_usage: bool = False
    evidence: EvidenceRecord | None = None


class ModelPricing(Contract):
    input_usd_per_million: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False, max_digits=24, decimal_places=18)
    output_usd_per_million: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False, max_digits=24, decimal_places=18)
    pricing_source: str | None = Field(default=None, min_length=1)
    pricing_verified_at: datetime | None = None
    # Evidence must cover the routed tokenizer, chat/schema overhead and billed input.
    input_bound_source: str | None = Field(default=None, min_length=1)
    input_overhead_tokens: int | None = Field(default=None, ge=0)
    utf8_bound_verified: bool = False
    evidence: dict[str,EvidenceRecord] = Field(default_factory=dict)


class ModelProviderPolicy(Contract):
    """Endpoint claims are proposals until dated evidence is reviewed and approved."""
    endpoint: str = Field(min_length=1)
    provider_names: list[str] = Field(default_factory=list)
    service_tier: Literal['default'] = 'default'
    temperature_supported: bool | None = None
    high_reasoning_supported: bool | None = None
    structured_outputs_supported: bool | None = None
    endpoint_pin_verified: bool = False
    response_attribution_verified: bool = False
    max_cost_usd: Decimal | None = Field(default=None,gt=0,allow_inf_nan=False,max_digits=24,decimal_places=18)
    evidence: EvidenceRecord | None = None

    def claims(self):
        return dict(endpoint=self.endpoint,service_tier=self.service_tier,
            temperature_supported=self.temperature_supported,high_reasoning_supported=True,
            structured_outputs_supported=True,endpoint_pin_verified=True,
            response_attribution_verified=True,provider_names=self.provider_names)

    def ready(self, model):
        return bool(self.endpoint_pin_verified and self.response_attribution_verified and self.provider_names
            and self.high_reasoning_supported is True and self.structured_outputs_supported is True
            and self.temperature_supported is not None and self.max_cost_usd is not None
            and self.evidence and self.evidence.provider_scope==self.endpoint
            and self.evidence.status(model,self.claims(),self.endpoint)['operator_approved'])

    def verify_response(self, response):
        # A display name is accepted only after separate endpoint-attribution evidence.
        if response.get('provider') not in self.provider_names:
            raise OpenRouterEvaluationError('provider_identity_unverified')
        if response.get('service_tier')!='default':
            raise OpenRouterEvaluationError('service_tier_mismatch')


class ControlledSmoke(Contract):
    """Explicit risk acceptance, never evidence of a strict financial bound."""
    model: Literal['google/gemini-4-argon'] = 'google/gemini-4-argon'
    operator_approved: bool = False
    byok_excluded_by_operator: bool = False
    retention_accepted: bool = False
    no_hard_ceiling_acknowledged: bool = False
    approval_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    selection_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    baseline_key_usage: Decimal = Field(ge=0,lt=12,allow_inf_nan=False)
    expires_at: datetime
    request_sha256: list[str] = Field(min_length=5,max_length=5)

    def ready(self,settings,models):
        now=datetime.now(timezone.utc)
        price=settings.model_pricing.get(self.model);route=settings.model_policies.get(self.model)
        cap=settings.provider_spending_protection
        return bool(models==[self.model] and self.operator_approved and self.byok_excluded_by_operator
            and self.retention_accepted and self.no_hard_ceiling_acknowledged
            and self.expires_at.tzinfo and now<self.expires_at<=now+timedelta(days=1)
            and len(set(self.request_sha256))==5 and all(len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in self.request_sha256)
            and settings.budget_approved and settings.max_cost_usd==95 and settings.ledger_path
            and 1<=settings.max_tokens<=16384 and cap.cap_usd==15 and cap.non_resetting and cap.credential_sha256
            and route and route.endpoint=='google-ai-studio' and route.provider_names==['Google AI Studio']
            and route.high_reasoning_supported and route.structured_outputs_supported and route.temperature_supported
            and route.max_cost_usd==95 and price and price.input_usd_per_million==4 and price.output_usd_per_million==20
            and price.pricing_verified_at and price.pricing_verified_at.tzinfo
            and now-timedelta(days=1)<=price.pricing_verified_at<=now)


BENCHMARK_MODELS=('google/gemini-4-argon','anthropic/claude-fable-5.1',
                  'google/gemini-3.8-flash','z-ai/glm-5.3-flash')


class ControlledBenchmark(Contract):
    """Explicit 200-attempt best-effort policy; never a hard charge ceiling."""
    operator_approved: bool = False
    no_hard_ceiling_acknowledged: bool = False
    approval_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    selection_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    baseline_key_usage: Decimal = Field(ge=0,lt=12,allow_inf_nan=False)
    expires_at: datetime
    request_sha256: dict[str,list[str]]
    retention_accepted: dict[str,bool]
    byok_excluded_by_operator: dict[str,bool]

    def ordered_requests(self):
        return [hashlib.sha256(m.encode()).hexdigest()+':'+h
                for m in BENCHMARK_MODELS for h in self.request_sha256.get(m,[])]

    def valid_scope(self,settings):
        cap=settings.provider_spending_protection
        return bool(settings.controlled_smoke is None and settings.max_cost_usd==15
            and settings.budget_approved and settings.ledger_path and 1<=settings.max_tokens<=16384
            and cap.cap_usd==15 and cap.non_resetting and cap.credential_sha256
            and set(self.request_sha256)==set(BENCHMARK_MODELS)
            and all(len(self.request_sha256[m])==50 and len(set(self.request_sha256[m]))==50
                and all(len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in self.request_sha256[m])
                for m in BENCHMARK_MODELS)
            and set(settings.model_policies)==set(BENCHMARK_MODELS)
            and set(settings.model_pricing)==set(BENCHMARK_MODELS)
            and all(settings.model_policies[m].max_cost_usd==15 for m in BENCHMARK_MODELS))

    def ready(self,settings,models):
        now=datetime.now(timezone.utc)
        if not (self.valid_scope(settings) and self.operator_approved and self.no_hard_ceiling_acknowledged
            and (models==list(BENCHMARK_MODELS) or len(models)==1 and models[0] in BENCHMARK_MODELS)
            and self.expires_at.tzinfo and now<self.expires_at<=now+timedelta(days=1)
            and all(self.retention_accepted.get(m) is True and self.byok_excluded_by_operator.get(m) is True for m in BENCHMARK_MODELS)):
            return False
        for model,endpoint,provider,temp in zip(BENCHMARK_MODELS,
                ('google-ai-studio','anthropic','google-ai-studio','relace/fp4'),
                ('Google AI Studio','Anthropic','Google AI Studio','Relace'),(True,False,True,True)):
            route=settings.model_policies[model];price=settings.model_pricing[model]
            if not (route.endpoint==endpoint and route.provider_names==[provider] and route.service_tier=='default'
                and route.high_reasoning_supported is True and route.structured_outputs_supported is True
                and route.temperature_supported is temp and price.input_usd_per_million and price.output_usd_per_million
                and price.pricing_verified_at and price.pricing_verified_at.tzinfo
                and now-timedelta(days=1)<=price.pricing_verified_at<=now):return False
        return True


def bind_pricing_evidence(settings,evidence):
    """Bind dated official endpoint observations without changing price ceilings."""
    now=datetime.now(timezone.utc);prices=dict(settings.model_pricing)
    if not isinstance(evidence,list) or len(evidence)!=len(BENCHMARK_MODELS):raise BudgetError()
    seen=set()
    for record in evidence:
        model=record.get('model')
        if model not in BENCHMARK_MODELS or model in seen:raise BudgetError()
        seen.add(model);price=prices[model];route=settings.model_policies[model]
        source='https://openrouter.ai/api/v1/models/'+model+'/endpoints'
        if record.get('source')!=source or price.pricing_source!=source:raise BudgetError()
        observed=datetime.fromisoformat(record['checked_at'])
        if not observed.tzinfo or not now-timedelta(days=1)<=observed<=now:raise BudgetError()
        endpoints=record.get('endpoints',[])
        if len(endpoints)!=1:raise BudgetError()
        endpoint=endpoints[0]
        if endpoint.get('tag')!=route.endpoint or endpoint.get('status')!=0 or endpoint.get('service_tier') not in (None,'default'):raise BudgetError()
        pricing=endpoint.get('pricing',{})
        if (amount(pricing.get('prompt'))*1000000!=price.input_usd_per_million
            or amount(pricing.get('completion'))*1000000!=price.output_usd_per_million):raise BudgetError()
        prices[model]=price.model_copy(update={'pricing_verified_at':observed})
    return settings.model_copy(update={'model_pricing':prices})


class EvaluationOpenRouterSettings(Contract):
    mode: Literal['evaluation'] = 'evaluation'
    key_file: str | None = None
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    allow_fallbacks: Literal[False] = False
    auto_retry: Literal[False] = False
    provider_slug: str | None = None
    model_policies: dict[str, ModelProviderPolicy] = Field(default_factory=dict)
    budget_approved: bool = False
    max_cost_usd: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False, max_digits=24, decimal_places=18)
    ledger_path: str | None = None
    max_input_tokens: int | None = Field(default=None, ge=1)
    model_pricing: dict[str, ModelPricing] = Field(default_factory=dict)
    provider_spending_protection: ProviderSpendingProtection = Field(default_factory=ProviderSpendingProtection)
    controlled_smoke: ControlledSmoke | None = None
    controlled_benchmark: ControlledBenchmark | None = None

    @property
    def spending_policy(self):
        return self.controlled_benchmark or self.controlled_smoke

    def evidence_status(self, models):
        result={}
        missing=dict(present=False,structurally_valid=False,operator_approved=False)
        scope=self.provider_slug or 'all_eligible_routes'
        for model in models:
            scope=self.model_policies[model].endpoint if model in self.model_policies else (self.provider_slug or 'all_eligible_routes')
            price=self.model_pricing.get(model)
            expected={
                'input_pricing':{'usd_per_million':str(price.input_usd_per_million) if price else None},
                'output_pricing':{'usd_per_million':str(price.output_usd_per_million) if price else None},
                'tokenizer':{'utf8_bytes_upper_bound':True,'max_input_tokens':self.max_input_tokens},
                'framing':{'input_overhead_tokens':price.input_overhead_tokens if price else None,
                           'includes_system_schema_roles_metadata':True},
                'additional_billables':{'covered_by_input_output_ceilings':True,
                    'completion_includes_reasoning':True,'no_other_charges':True,'max_output_tokens':self.max_tokens}}
            result[model]={name:price.evidence[name].status(model,claims,scope)
                if price and name in price.evidence else dict(missing) for name,claims in expected.items()}
        cap=self.provider_spending_protection
        claims=dict(cap_usd=str(cap.cap_usd),scope_label=cap.scope_label,credential_sha256=cap.credential_sha256,
                    non_resetting=True,covers_all_billable_usage=True)
        result['provider_spending_protection']=cap.evidence.status('openrouter-account',claims,self.provider_slug or 'all_eligible_routes') if cap.evidence else dict(missing)
        return result

    def readiness_errors(self, models):
        if self.controlled_benchmark:
            return [] if self.controlled_benchmark.ready(self,models) else ['controlled_benchmark_policy_incomplete_or_out_of_scope']
        if self.controlled_smoke:
            return [] if self.controlled_smoke.ready(self,models) else ['controlled_smoke_policy_incomplete_or_out_of_scope']
        errors = []
        if not self.budget_approved: errors.append('budget_not_approved')
        if self.max_cost_usd is None: errors.append('missing_max_cost_usd')
        if not self.ledger_path: errors.append('missing_shared_ledger')
        if self.max_input_tokens is None: errors.append('missing_input_token_limit')
        for model in models:
            if self.model_policies and (model not in self.model_policies or not self.model_policies[model].ready(model)):
                errors.append('model_route_or_capability_unverified')
            price = self.model_pricing.get(model)
            if price is None or any(getattr(price,field) is None for field in (
                'input_usd_per_million','output_usd_per_million','pricing_source',
                'pricing_verified_at','input_bound_source','input_overhead_tokens')):
                errors.append('missing_model_pricing')
            elif (not price.utf8_bound_verified or not price.input_bound_source.strip()
                  or not price.pricing_source.strip() or price.pricing_verified_at.tzinfo is None
                  or price.pricing_verified_at > datetime.now(timezone.utc)):
                errors.append('unverified_pricing_or_token_bound')
        for model,statuses in self.evidence_status(models).items():
            records=[statuses] if model=='provider_spending_protection' else statuses.values()
            for record in records:
                if not record['present']:errors.append('missing_evidence')
                elif not record['structurally_valid']:errors.append('invalid_or_expired_evidence')
                elif not record['operator_approved']:errors.append('evidence_not_operator_approved')
        cap=self.provider_spending_protection
        if (cap.cap_usd is None or self.max_cost_usd is None or cap.cap_usd>self.max_cost_usd
            or not cap.non_resetting or not cap.covers_all_billable_usage or not (cap.scope_label or '').strip()
            or cap.credential_sha256 is None):
            errors.append('provider_spending_cap_unverified')
        return sorted(set(errors))


def smoke_key_usage(data):
    """Validate a fresh key snapshot. No raw key metadata is persisted."""
    if not isinstance(data,dict):raise BudgetError()
    usage=amount(data.get('usage'));remaining=amount(data.get('limit_remaining'))
    if (amount(data.get('limit'))!=15 or 'limit_reset' not in data or data['limit_reset'] is not None
        or amount(data.get('byok_usage'))!=0 or abs(usage+remaining-Decimal(15))>Decimal('0.000000001')):
        raise BudgetError()
    if usage>=12 or remaining<=3:raise BudgetError()
    return usage


def authenticated_metadata(path,key,guard):
    """One read-only request, no retries or redirects, no raw errors or headers."""
    from urllib.request import ProxyHandler
    if path!='key' and not path.startswith(('generation?id=','generation/content?id=')):raise BudgetError()
    try:
        request=Request('https://openrouter.ai/api/v1/'+path,
            headers={'Authorization':'Bearer '+key,'Accept':'application/json'},method='GET')
        with build_opener(ProxyHandler({}),NoRedirect()).open(request,timeout=30) as response:
            result=json.loads(response.read(1048576),object_pairs_hook=_unique_object,parse_constant=_reject_constant)
        guard(result)
        if not isinstance(result.get('data'),dict):raise ValueError()
        return result['data']
    except OpenRouterEvaluationError:raise
    except HTTPError as error:
        stage='metadata_http_'+str(error.code) if error.code in (400,401,402,403,404,429,500,502,503,504,524,529) else 'metadata_http_failure'
        raise OpenRouterEvaluationError(stage) from None
    except (ValueError,TypeError,KeyError):raise OpenRouterEvaluationError('metadata_invalid_response') from None
    except Exception:raise OpenRouterEvaluationError('metadata_transport') from None


def generation_metadata(generation_id,key,guard):
    """At most five read-only GETs (2/4/8/16s backoff); never retry inference."""
    from urllib.parse import quote
    if not isinstance(generation_id,str) or not generation_id:raise OpenRouterEvaluationError('generation_id_mismatch')
    transient={'metadata_http_404','metadata_http_429','metadata_http_500','metadata_http_502',
               'metadata_http_503','metadata_http_504','metadata_http_524','metadata_http_529','metadata_transport'}
    for attempt in range(5):
        try:return authenticated_metadata('generation?id='+quote(generation_id,safe=''),key,guard)
        except OpenRouterEvaluationError as error:
            if error.stage not in transient or attempt==4:raise
            time.sleep(2**(attempt+1))


def inline_generation_metadata(model,response):
    """Authoritative opt-in routing plus documented native-token usage accounting.

    Sources: Chat Completions reference and cookbook/administration/usage-accounting.
    Incomplete evidence uses the bounded generation GET; contradictions fail closed.
    """
    route=response.get('openrouter_metadata')
    if route is None:return None
    if not isinstance(route,dict):raise OpenRouterEvaluationError('inline_metadata_mismatch')
    usage=response.get('usage') or {};costs=usage.get('cost_details') or {}
    if (route.get('requested')!=model or route.get('strategy')!='direct' or type(route.get('attempt')) is not int
        or route['attempt']!=1 or route.get('is_byok') is not False or usage.get('is_byok') is not False):
        raise OpenRouterEvaluationError('inline_metadata_mismatch')
    available=(route.get('endpoints') or {}).get('available')
    if not isinstance(available,list):return None
    selected=[e for e in available if isinstance(e,dict) and e.get('selected') is True]
    if len(selected)!=1:raise OpenRouterEvaluationError('inline_metadata_mismatch')
    selected=selected[0]
    verify_model_identity(model,selected.get('model'));verify_model_identity(model,response.get('model'))
    if selected.get('provider')!=response.get('provider'):raise OpenRouterEvaluationError('provider_identity_unverified')
    if response.get('service_tier') is None:return None
    if response.get('service_tier')!='default':raise OpenRouterEvaluationError('service_tier_mismatch')
    fields=('upstream_inference_cost','upstream_inference_prompt_cost','upstream_inference_completions_cost')
    if any(costs.get(k) is None for k in fields):return None
    total,prompt,completion=[amount(costs[k]) for k in fields];charged=amount(usage.get('cost'))
    if abs(total-prompt-completion)>Decimal('.000000001') or abs(charged-total)>Decimal('.000000001'):
        raise OpenRouterEvaluationError('inline_metadata_mismatch')
    if amount(costs.get('server_tool_cost',0))!=0 or usage.get('deferred_tools_details'):
        raise OpenRouterEvaluationError('inline_metadata_mismatch')
    counts=[usage.get(k) for k in ('prompt_tokens','completion_tokens','total_tokens')]
    reasoning=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
    if not all(type(v) is int and v>=0 for v in counts) or counts[2]!=counts[0]+counts[1]:raise OpenRouterEvaluationError('generation_token_mismatch')
    if type(reasoning) is not int or not 0<=reasoning<=counts[1]:return None
    if not isinstance(response.get('id'),str) or not response['id']:raise OpenRouterEvaluationError('generation_id_mismatch')
    return dict(id=response['id'],model=selected['model'],provider_name=selected['provider'],service_tier='default',
        is_byok=False,total_cost=str(charged),native_tokens_prompt=counts[0],native_tokens_completion=counts[1],
        native_tokens_reasoning=reasoning,finish_reason=response.get('choices',[{}])[0].get('finish_reason'),
        evidence_basis='OpenRouter inline routing and native-token usage accounting; provider family, not exact endpoint')


def verify_generation_response(model,policy,response,metadata):
    """Same authoritative routing and accounting requirements in live and recovery."""
    usage=response.get('usage',{});cost=amount(usage.get('cost'))
    resolved=verify_model_identity(model,response.get('model'))
    verify_model_identity(model,metadata.get('model'))
    if metadata.get('id')!=response.get('id'):raise OpenRouterEvaluationError('generation_id_mismatch')
    if metadata.get('provider_name')!=response.get('provider'):raise OpenRouterEvaluationError('provider_identity_unverified')
    if usage.get('is_byok') is not False or metadata.get('is_byok') is not False:raise OpenRouterEvaluationError('byok_usage_rejected')
    if metadata.get('service_tier')!='default' or response.get('service_tier') not in (None,'default'):raise OpenRouterEvaluationError('service_tier_mismatch')
    if amount(metadata.get('total_cost'))!=cost:raise OpenRouterEvaluationError('generation_cost_mismatch')
    if (metadata.get('native_tokens_prompt')!=usage.get('prompt_tokens') or
        metadata.get('native_tokens_completion')!=usage.get('completion_tokens')):raise OpenRouterEvaluationError('generation_token_mismatch')
    policy.verify_response(dict(response,service_tier=metadata['service_tier']))
    return resolved


def reject_secret(value, key):
    """Inspect keys and values after JSON decoding; never include rejected data in errors."""
    if isinstance(value, str):
        if key in value: raise OpenRouterEvaluationError('credential_echo_rejected')
    elif isinstance(value, dict):
        for name, item in value.items():
            reject_secret(name, key); reject_secret(item, key)
    elif isinstance(value, (list, tuple)):
        for item in value: reject_secret(item, key)


class OpenRouterEvaluationError(RuntimeError):
    def __init__(self, stage='transport'):
        self.stage=stage
        super().__init__('OpenRouter evaluation failed ('+stage+'); no retry or fallback')


class OpenRouterResponseError(OpenRouterEvaluationError):
    def __init__(self,stage='invalid_response'): super().__init__(stage)


def evaluation_key(path=None, *, env=None):
    """Never called by configuration, validation, or provider construction."""
    value=(os.environ if env is None else env).get('OPENROUTER_API_KEY')
    if not value and path:
        try:
            for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
                key,sep,text=line.partition('=')
                if sep and key.strip()=='OPENROUTER_API_KEY':
                    value=text.strip().strip('\"\'');break
        except OSError:raise OpenRouterEvaluationError('credential_unavailable') from None
    if not value or any(c.isspace() for c in value):
        raise OpenRouterEvaluationError('credential_unavailable')
    return value


class SecretProtection:
    """Ephemeral guard; never serializable into a configuration or snapshot."""
    def __init__(self, key):
        if not isinstance(key,str) or not key or any(c.isspace() for c in key):
            raise OpenRouterEvaluationError('credential_unavailable')
        self._key=key

    def credential(self):return self._key

    def __call__(self, value):
        try:
            reject_secret(value,self._key)
            reject_secret(json.dumps(value,ensure_ascii=False,sort_keys=True),self._key)
        except OpenRouterEvaluationError:raise
        except Exception:raise OpenRouterEvaluationError('secret_inspection_failed') from None


def initialize_secret_protection(settings):
    try:return protection_for_key(evaluation_key(settings.key_file),settings)
    except Exception:raise OpenRouterEvaluationError('credential_guard_unavailable') from None


def protection_for_key(key,settings):
    protection=SecretProtection(key)
    if isinstance(settings,EvaluationOpenRouterSettings):
        if hashlib.sha256(key.encode()).hexdigest()!=settings.provider_spending_protection.credential_sha256:
            raise OpenRouterEvaluationError('provider_cap_credential_mismatch')
    return protection


def _http_stage(code):
    return {401:'authentication',403:'authentication',429:'rate_limit',404:'unavailable_route'}.get(code,'http_failure')


def chat_request(body,key,timeout):
    """Exactly one POST; redirects, retries, model lists and healing are absent."""
    request=Request('https://openrouter.ai/api/v1/chat/completions',
        data=json.dumps(body,ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type':'application/json','Authorization':'Bearer '+key,'X-OpenRouter-Metadata':'enabled'},method='POST')
    try:
        with build_opener(NoRedirect()).open(request,timeout=timeout) as response:
            return json.loads(response.read(),object_pairs_hook=_unique_object,parse_constant=_reject_constant)
    except HTTPError as error:raise OpenRouterEvaluationError(_http_stage(error.code)) from None
    except (ValueError,TypeError):raise OpenRouterResponseError() from None
    except Exception:raise OpenRouterEvaluationError('transport') from None


class EvaluationOpenRouterProvider(LLMProvider):
    def __init__(self, *, model, settings, timeout_seconds=120, reasoning_effort=None,
                 invocation_log=None, output_model=None, unwrap=True, role='evaluation_grader',
                 transport=None, credential_loader=None):
        if role!='evaluation_grader':raise ValueError('OpenRouter is evaluation-only')
        self.settings=EvaluationOpenRouterSettings.model_validate(settings)
        self.model=model;self.timeout_seconds=timeout_seconds;self.reasoning_effort=reasoning_effort
        self.output_model=output_model or CLIGraderResponse;self.unwrap=unwrap
        self.invocation_log=Path(invocation_log) if invocation_log else None
        self.transport=transport or chat_request;self.credential_loader=credential_loader
        self.system_prompt=None;self.defer_completion=False;self._pending=None;self._reset()

    def _reset(self):
        self.effective_model=None;self.reported_model=None;self.last_usage=None
        self.last_cost_usd=None;self.last_latency_seconds=None;self.last_provider=None;self.last_request_id=None
        self.last_failures=[];self.last_response_evidence=None

    def validate_content(self,response):
        try:choice=response['choices'][0]
        except (KeyError,IndexError,TypeError):raise OpenRouterResponseError('incomplete_output') from None
        if choice.get('finish_reason')!='stop':raise OpenRouterResponseError('incomplete_output')
        raw=choice.get('message',{}).get('content')
        if not isinstance(raw,str) or not raw.strip():raise OpenRouterResponseError('incomplete_output')
        self.assert_safe(raw)
        try:data=json.loads(raw,object_pairs_hook=_unique_object,parse_constant=_reject_constant)
        except (ValueError,TypeError):raise OpenRouterResponseError('invalid_grading_json') from None
        self.assert_safe(data)
        try:self.output_model.model_validate(data)
        except Exception:raise OpenRouterResponseError('grading_schema_invalid') from None
        result=json.dumps(data['result'] if self.unwrap else data,ensure_ascii=False)
        self.assert_safe(result)
        return result

    def retain_response(self,response,request_id):
        if not self.invocation_log:return
        from krugradeai.training_data import canonical,digest
        from krugradeai.training import write_json
        from uuid import uuid4
        import re
        def inspect(value,depth=0):
            if depth>64:raise OpenRouterEvaluationError('secret_inspection_failed')
            self.assert_safe(value)
            if isinstance(value,dict):
                for k,v in value.items():inspect(k,depth+1);inspect(v,depth+1)
            elif isinstance(value,list):
                for v in value:inspect(v,depth+1)
            elif isinstance(value,str):
                decoded=re.sub(r'\\u([0-9a-fA-F]{4})',lambda m:chr(int(m[1],16)),value)
                if decoded!=value:inspect(decoded,depth+1)
                try:parsed=json.loads(value)
                except (ValueError,TypeError):return
                if parsed!=value:inspect(parsed,depth+1)
        inspect(response);serialized=canonical(response)+'\n';self.assert_safe(serialized)
        target=self.invocation_log.parent/('response-'+uuid4().hex+'.json')
        self.assert_safe(str(target));target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise OpenRouterEvaluationError('response_evidence_collision')
        write_json(target,response)
        self.last_response_evidence=dict(file=target.name,sha256=digest(target.read_bytes()),
            request_body_sha256=request_id.rsplit(':',1)[-1])

    def payload(self,request):
        from krugradeai.codex_provider import generate_output_schema
        messages=[]
        if self.system_prompt is not None:
            if not request.startswith(self.system_prompt):raise OpenRouterEvaluationError('prompt_integrity')
            messages.append({'role':'system','content':self.system_prompt});request=request[len(self.system_prompt):]
        messages.append({'role':'user','content':request})
        provider={'allow_fallbacks':False,'require_parameters':True,'data_collection':'deny'}
        policy=self.settings.model_policies.get(self.model)
        if self.settings.model_policies and policy is None:raise OpenRouterEvaluationError('missing_model_policy')
        if policy:provider['only']=[policy.endpoint]
        elif self.settings.provider_slug:provider['only']=[self.settings.provider_slug]
        body=dict(model=self.model,messages=messages,provider=provider,max_tokens=self.settings.max_tokens,
                  stream=False,usage={'include':True},response_format={'type':'json_schema','json_schema':{
                      'name':'grading','strict':True,'schema':generate_output_schema(self.output_model)}})
        if policy:
            if self.reasoning_effort!='high' or policy.high_reasoning_supported is not True:
                raise OpenRouterEvaluationError('unsupported_high_reasoning')
            if policy.structured_outputs_supported is not True:raise OpenRouterEvaluationError('unsupported_structured_output')
            if policy.temperature_supported is True:body['temperature']=0
            body['service_tier']=policy.service_tier
        if self.reasoning_effort is not None:body['reasoning']={'effort':self.reasoning_effort,'exclude':True}
        return body

    def assert_safe(self, value):
        guard = getattr(self, '_secret_guard', None)
        if guard is None:raise OpenRouterEvaluationError('credential_guard_unavailable')
        guard(value)

    def complete_request(self):
        if self._pending is None:raise BudgetError()
        ledger,request_id,cost=self._pending
        if cost is None:raise BudgetError()
        ledger.settle(request_id,cost)
        self._pending=None

    def fail_request(self):
        if self._pending is not None:
            ledger,request_id,cost=self._pending
            ledger.halt(request_id,cost)

    def generate(self,request):
        self._reset()
        if self.settings.readiness_errors([self.model]):
            raise OpenRouterEvaluationError('monetary_configuration_incomplete')
        body=self.payload(request)
        price=self.settings.model_pricing[self.model]
        import math
        def ceiling_float(value):
            number=float(value)
            return math.nextafter(number,0) if Decimal(str(number))>value else number
        body['provider']['max_price']={'prompt':ceiling_float(price.input_usd_per_million),
            'completion':ceiling_float(price.output_usd_per_million),'request':0}
        smoke=self.settings.spending_policy
        if not smoke:
            # Strict mode remains dependent on tokenizer/framing evidence.
            bound=len(json.dumps(body,ensure_ascii=False).encode('utf-8'))+price.input_overhead_tokens
            if bound>self.settings.max_input_tokens:
                raise OpenRouterEvaluationError('input_token_limit')
            with localcontext() as context:
                context.prec=80
                maximum=((self.settings.max_input_tokens*price.input_usd_per_million+
                          self.settings.max_tokens*price.output_usd_per_million)/Decimal(1000000)).quantize(
                              Decimal('0.000000000000000001'),rounding=ROUND_CEILING)
        request_id=hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        ledger=BudgetLedger(self.settings)
        # Credential resolution is local; no external request occurs before durable reservation.
        try:
            key=self.credential_loader() if self.credential_loader else evaluation_key(self.settings.key_file)
            self._secret_guard=protection_for_key(key,self.settings)
        except Exception:raise OpenRouterEvaluationError('credential_guard_unavailable') from None
        self.assert_safe(body)
        self.assert_safe(self.settings.model_dump(mode='json'))
        self.assert_safe(str(self.invocation_log) if self.invocation_log else None)
        if smoke:
            if request_id not in (smoke.request_sha256.get(self.model,[]) if self.settings.controlled_benchmark else smoke.request_sha256):raise OpenRouterEvaluationError('unauthorized_smoke_request')
            snapshot=authenticated_metadata('key',key,self._secret_guard);self.assert_safe(snapshot)
            key_usage_before=smoke_key_usage(snapshot)
            request_id=hashlib.sha256(self.model.encode()).hexdigest()+':'+request_id
            maximum=ledger.reserve_smoke(request_id,key_usage_before,model=self.model)
        elif self.settings.model_policies:
            request_id=hashlib.sha256(self.model.encode()).hexdigest()+':'+request_id
            ledger.reserve(request_id,maximum,model=self.model)
        else:ledger.reserve(request_id,maximum)
        self._pending=(ledger,request_id,None)
        started=time.monotonic();status='failed';failure=None
        try:
            response=self.transport(body,key,self.timeout_seconds)
            if not isinstance(response,dict):raise OpenRouterResponseError()
            self.assert_safe(response)
            if response.get('error'):raise OpenRouterEvaluationError('http_failure')
            self.retain_response(response,request_id)  # Fully inspected evidence before grading/metadata validation.
            result=None
            try:result=self.validate_content(response)
            except OpenRouterResponseError as error:self.last_failures.append(error.stage)
            self.reported_model=response.get('model') if isinstance(response.get('model'),str) else None
            self.last_provider=response.get('provider') if isinstance(response.get('provider'),str) else None
            self.last_request_id=response.get('id') if isinstance(response.get('id'),str) else None
            usage=response.get('usage')
            if not isinstance(usage,dict):raise BudgetError()
            counts={name:usage.get(name) if type(usage.get(name)) is int and usage[name]>=0 else None
                    for name in ('prompt_tokens','completion_tokens','total_tokens')}
            try:cost=amount(usage.get('cost'))
            except BudgetError:cost=None
            self.last_cost_usd=str(cost) if cost is not None else None
            self.last_usage=dict(counts,cost_usd=self.last_cost_usd,generation_id=self.last_request_id,
                                 upstream_provider=self.last_provider)
            # Preserve all JSON-safe provider usage, including optional cached/reasoning fields.
            self.last_usage['provider_usage']=usage
            if usage.get('is_byok') is not False or cost is None:raise BudgetError()
            if (not all(type(v) is int and v>=0 for v in counts.values())
                or (not smoke and counts['prompt_tokens']>self.settings.max_input_tokens)
                or counts['completion_tokens']>self.settings.max_tokens
                or counts['total_tokens']!=counts['prompt_tokens']+counts['completion_tokens']):raise BudgetError()
            self._pending=(ledger,request_id,cost)
            if cost>maximum:
                ledger.settle(request_id,cost)  # Atomic overrun recording and halt, never unlocks dispatch.
            resolved=verify_model_identity(self.model,self.reported_model)
            if smoke:
                from urllib.parse import quote
                if not self.last_request_id:raise BudgetError()
                metadata=inline_generation_metadata(self.model,response)
                if metadata is None:metadata=generation_metadata(self.last_request_id,key,self._secret_guard)
                self.assert_safe(metadata)
                # Reconcile native provider counts, total USD and Standard attribution independently of chat fields.
                verify_model_identity(self.model,metadata.get('model'))
                if metadata.get('id')!=self.last_request_id:raise OpenRouterEvaluationError('generation_id_mismatch')
                if metadata.get('provider_name')!=self.last_provider:raise OpenRouterEvaluationError('provider_identity_unverified')
                if metadata.get('is_byok') is not False:raise OpenRouterEvaluationError('byok_usage_rejected')
                if metadata.get('service_tier')!='default':raise OpenRouterEvaluationError('service_tier_mismatch')
                try:metadata_cost=amount(metadata.get('total_cost'))
                except BudgetError:raise OpenRouterEvaluationError('generation_cost_mismatch') from None
                if metadata_cost!=cost:raise OpenRouterEvaluationError('generation_cost_mismatch')
                if (metadata.get('native_tokens_prompt')!=counts['prompt_tokens']
                    or metadata.get('native_tokens_completion')!=counts['completion_tokens']):
                    raise OpenRouterEvaluationError('generation_token_mismatch')
                if response.get('service_tier') not in (None,'default'):raise OpenRouterEvaluationError('service_tier_mismatch')
                response=dict(response,service_tier=metadata['service_tier'])
                ceiling=(counts['prompt_tokens']*price.input_usd_per_million+counts['completion_tokens']*price.output_usd_per_million)/Decimal(1000000)
                if cost>ceiling+Decimal('0.000000001'):raise BudgetError()
                # Reaching the threshold still stops; only delayed read-only usage may be retried.
                snapshot,key_usage_after=reconcile_key_usage(key,self._secret_guard,key_usage_before,cost)
                self.last_usage.update(key_usage_before=str(key_usage_before),key_usage_after=str(key_usage_after),
                    key_limit_remaining=str(amount(snapshot['limit_remaining'])),
                    reasoning_tokens=metadata.get('native_tokens_reasoning'),service_tier=metadata['service_tier'],
                    spending_mode='controlled_best_effort',exact_charge_ceiling_guaranteed=False,
                    resolved_model=resolved,provider_attribution_basis=metadata.get('evidence_basis','OpenRouter generation metadata; provider family, not exact endpoint'))
            if self.model in self.settings.model_policies:self.settings.model_policies[self.model].verify_response(response)
            self.effective_model=resolved
            if self.last_failures:raise OpenRouterResponseError(self.last_failures[0])
            status='validated_pending_recording'
        except BaseException as error:
            allowed={'invalid_response','model_identity_mismatch','provider_identity_unverified','service_tier_mismatch','credential_echo_rejected',
                      'authentication','rate_limit','unavailable_route','http_failure','transport','secret_inspection_failed',
                      'incomplete_output','invalid_grading_json','grading_schema_invalid','response_evidence_collision',
                      'metadata_invalid_response','metadata_transport','metadata_http_failure',
                      'generation_id_mismatch','byok_usage_rejected','generation_cost_mismatch','generation_token_mismatch','inline_metadata_mismatch'}
            allowed.update('metadata_http_'+str(code) for code in (400,401,402,403,404,429,500,502,503,504,524,529))
            category=error.stage if isinstance(error,OpenRouterEvaluationError) and error.stage in allowed else (
                'budget_enforcement' if isinstance(error,BudgetError) else 'transport')
            if category not in self.last_failures:self.last_failures.append(category)
            try:self.fail_request()
            except Exception:self.last_failures.append('ledger_halt_failed')
            failure=self.last_failures[0]
            if failure in ('invalid_response','incomplete_output','invalid_grading_json','grading_schema_invalid'):
                raise OpenRouterResponseError(failure) from None
            raise OpenRouterEvaluationError(failure) from None
        finally:
            self.last_latency_seconds=time.monotonic()-started
            if self.invocation_log:
                event=dict(status=status,failure_category=failure,requested_model=self.model,
                    failure_categories=self.last_failures,response_evidence=self.last_response_evidence,
                    reported_model=self.reported_model,effective_model=self.effective_model,
                    provider_attribution=self.last_provider,request_id=self.last_request_id,
                    latency_seconds=self.last_latency_seconds,usage=self.last_usage,cost_usd=self.last_cost_usd,
                    identity_status='VERIFIED' if self.effective_model else 'UNVERIFIED',
                    identity_basis='provider_reported_not_independent_attestation')
                self.assert_safe(event)
                self.invocation_log.parent.mkdir(parents=True,exist_ok=True)
                with self.invocation_log.open('a',encoding='utf-8') as stream:stream.write(json.dumps(event)+'\n')
        if not self.defer_completion:self.complete_request()
        return result
