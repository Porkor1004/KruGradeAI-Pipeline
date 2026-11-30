"""Evaluation-only one-shot transport. Credentials are resolved only at execution."""
import json
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, build_opener
from pydantic import Field
from krugradeai.models import Contract
from krugradeai.providers import LLMProvider
from krugradeai.grader import CLIGraderResponse, _unique_object, _reject_constant
from krugradeai.openrouter_provider import NoRedirect


class EvaluationOpenRouterSettings(Contract):
    mode: Literal['evaluation'] = 'evaluation'
    key_file: str | None = None
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    allow_fallbacks: Literal[False] = False
    auto_retry: Literal[False] = False
    provider_slug: str | None = None


class OpenRouterEvaluationError(RuntimeError):
    def __init__(self, stage='transport'):
        self.stage=stage
        super().__init__('OpenRouter evaluation failed ('+stage+'); no retry or fallback')


class OpenRouterResponseError(OpenRouterEvaluationError):
    def __init__(self): super().__init__('invalid_response')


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


def _http_stage(code):
    return {401:'authentication',403:'authentication',429:'rate_limit',404:'unavailable_route'}.get(code,'http_failure')


def chat_request(body,key,timeout):
    """Exactly one POST; redirects, retries, model lists and healing are absent."""
    request=Request('https://openrouter.ai/api/v1/chat/completions',
        data=json.dumps(body,ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type':'application/json','Authorization':'Bearer '+key},method='POST')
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
        self.system_prompt=None;self._reset()

    def _reset(self):
        self.effective_model=None;self.reported_model=None;self.last_usage=None
        self.last_cost_usd=None;self.last_latency_seconds=None;self.last_provider=None;self.last_request_id=None

    def payload(self,request):
        from krugradeai.codex_provider import generate_output_schema
        messages=[]
        if self.system_prompt is not None:
            if not request.startswith(self.system_prompt):raise OpenRouterEvaluationError('prompt_integrity')
            messages.append({'role':'system','content':self.system_prompt});request=request[len(self.system_prompt):]
        messages.append({'role':'user','content':request})
        provider={'allow_fallbacks':False,'require_parameters':True,'data_collection':'deny'}
        if self.settings.provider_slug:provider['only']=[self.settings.provider_slug]
        body=dict(model=self.model,messages=messages,provider=provider,max_tokens=self.settings.max_tokens,
                  stream=False,usage={'include':True},response_format={'type':'json_schema','json_schema':{
                      'name':'grading','strict':True,'schema':generate_output_schema(self.output_model)}})
        if self.reasoning_effort is not None:body['reasoning']={'effort':self.reasoning_effort,'exclude':True}
        return body

    def generate(self,request):
        self._reset();body=self.payload(request)
        key=self.credential_loader() if self.credential_loader else evaluation_key(self.settings.key_file)
        started=time.monotonic();status='failed';failure=None
        def safe(value):
            return value.replace(key,'[REDACTED]') if isinstance(value,str) else None
        try:
            response=self.transport(body,key,self.timeout_seconds)
            if not isinstance(response,dict):raise OpenRouterResponseError()
            if response.get('error'):raise OpenRouterEvaluationError(_http_stage((response['error'] or {}).get('code')))
            self.reported_model=safe(response.get('model'));self.last_provider=safe(response.get('provider'))
            self.last_request_id=safe(response.get('id'))
            usage=response.get('usage')
            if isinstance(usage,dict):
                counts={name:usage.get(name) if type(usage.get(name)) is int and usage[name]>=0 else None
                        for name in ('prompt_tokens','completion_tokens','total_tokens')}
                if any(v is not None for v in counts.values()):self.last_usage=counts
                cost=usage.get('cost')
                if cost is not None:
                    try:
                        amount=Decimal(str(cost))
                        if amount.is_finite() and amount>=0:self.last_cost_usd=str(amount)
                    except (ValueError,ArithmeticError):pass
                if self.last_usage is not None:
                    self.last_usage.update(cost_usd=self.last_cost_usd,generation_id=self.last_request_id,upstream_provider=self.last_provider)
            if self.reported_model!=self.model:raise OpenRouterEvaluationError('model_identity_mismatch')
            self.effective_model=self.reported_model
            try:
                choice=response['choices'][0]
                if choice.get('finish_reason')!='stop':raise ValueError('incomplete')
                raw=choice['message']['content']
                if not isinstance(raw,str) or not raw.strip():raise ValueError('empty')
                if key in raw:raise OpenRouterEvaluationError('credential_echo_rejected')
                data=json.loads(raw,object_pairs_hook=_unique_object,parse_constant=_reject_constant)
                self.output_model.model_validate(data)
                result=json.dumps(data['result'] if self.unwrap else data,ensure_ascii=False)
            except OpenRouterEvaluationError:raise
            except Exception:raise OpenRouterResponseError() from None
            status='completed';return result
        except OpenRouterEvaluationError as error:
            failure=error.stage;raise
        except Exception:
            failure='transport';raise OpenRouterEvaluationError('transport') from None
        finally:
            self.last_latency_seconds=time.monotonic()-started
            if self.invocation_log:
                self.invocation_log.parent.mkdir(parents=True,exist_ok=True)
                event=dict(status=status,failure_category=failure,requested_model=safe(self.model),
                    reported_model=self.reported_model,effective_model=self.effective_model,
                    provider_attribution=self.last_provider,request_id=self.last_request_id,
                    latency_seconds=self.last_latency_seconds,usage=self.last_usage,cost_usd=self.last_cost_usd,
                    identity_status='VERIFIED' if self.effective_model else 'UNVERIFIED',identity_basis='provider_reported_not_independent_attestation')
                with self.invocation_log.open('a',encoding='utf-8') as stream:stream.write(json.dumps(event)+'\n')
