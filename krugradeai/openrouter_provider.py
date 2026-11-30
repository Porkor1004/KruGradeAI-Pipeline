"""One-shot OpenRouter transport with fail-closed, shared USD/call accounting."""
import json
import time
from datetime import datetime,timezone
from decimal import Decimal,InvalidOperation
from pathlib import Path
from typing import Literal
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError
from pydantic import Field,model_validator
from krugradeai.models import Contract
from krugradeai.providers import LLMProvider
from krugradeai.grader import _unique_object,_reject_constant

BASE='https://openrouter.ai/api/v1'
SYNTHETIC_REQUEST='Reply with JSON {"ok":true}.'


class OpenRouterError(RuntimeError):
    stage='openrouter'


class BudgetError(OpenRouterError):
    stage='budget_enforcement'


class OpenRouterSettings(Contract):
    key_file: str
    budget_directory: str
    max_calls: int = Field(default=20,ge=1,le=20)
    max_cost_usd: Decimal = Field(default=Decimal('.20'),gt=0,le=Decimal('.20'),allow_inf_nan=False)
    max_tokens: int = Field(default=1024,ge=1,le=4096)
    prompt_price_per_million: Decimal = Field(gt=0,allow_inf_nan=False)
    completion_price_per_million: Decimal = Field(gt=0,allow_inf_nan=False)
    provider_slug: str | None = None
    synthetic_only: bool = False
    context_length: int | None = Field(default=None,ge=1)

    @model_validator(mode='after')
    def valid(self):
        if self.synthetic_only and (self.max_calls!=1 or self.context_length is None or self.max_tokens>64):
            raise ValueError('Synthetic mode requires one call, catalog context bound, at most 64 output tokens')
        return self


def private_key(path):
    # Only this key is read; no whole environment is printed or serialized.
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        key,sep,value=line.partition('=')
        if sep and key.strip()=='OPENROUTER_API_KEY':
            value=value.strip().strip('\"\'')
            if value and not any(c.isspace() for c in value):return value
    raise OpenRouterError('OPENROUTER_API_KEY is missing from the private key file')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def request_json(method,path,body=None,key=None,timeout=30):
    if not path.startswith('/') or '..' in path:raise OpenRouterError('Invalid API path')
    headers={'Content-Type':'application/json'}
    if key:headers['Authorization']='Bearer '+key
    data=json.dumps(body,ensure_ascii=False).encode('utf8') if body is not None else None
    try:
        with build_opener(NoRedirect()).open(Request(BASE+path,data=data,headers=headers,method=method),timeout=timeout) as response:
            return json.loads(response.read(),parse_float=Decimal,object_pairs_hook=_unique_object,parse_constant=_reject_constant)
    except HTTPError as error:
        raise OpenRouterError('OpenRouter HTTP '+str(error.code)+'; no retry') from None
    except Exception:
        raise OpenRouterError('OpenRouter transport/JSON failure; no retry; response withheld') from None


def decimal(value):
    try:result=Decimal(str(value))
    except (InvalidOperation,ValueError):raise ValueError('Invalid amount') from None
    if not result.is_finite() or result<0:raise ValueError('Invalid nonnegative amount')
    return result


class OpenRouterProvider(LLMProvider):
    def __init__(self,*,model,settings,timeout_seconds=120,reasoning_effort=None,
                 invocation_log=None,output_model=None,unwrap=False,transport=None,role='evaluation_grader'):
        self.model=model;self.settings=OpenRouterSettings.model_validate(settings)
        self.timeout_seconds=timeout_seconds;self.reasoning_effort=reasoning_effort
        self.invocation_log=Path(invocation_log) if invocation_log else None
        self.output_model=output_model;self.unwrap=unwrap;self.transport=transport or request_json
        self.role=role;self.effective_model=None;self.last_usage=None;self.last_cost_usd=None;self.last_latency_seconds=None;self.system_prompt=None
        if reasoning_effort not in (None,'none','minimal','low','medium','high','xhigh'):
            raise ValueError('Unsupported OpenRouter reasoning effort')

    def payload(self,request):
        s=self.settings
        if s.synthetic_only and (request!=SYNTHETIC_REQUEST or self.system_prompt is not None):
            raise BudgetError('Synthetic-only mode accepts only the fixed public synthetic request')
        messages=[]
        if self.system_prompt is not None:
            if not request.startswith(self.system_prompt):raise OpenRouterError('Prompt prefix integrity mismatch')
            messages.append(dict(role='system',content=self.system_prompt))
            request=request[len(self.system_prompt):]
        messages.append(dict(role='user',content=request))
        provider=dict(allow_fallbacks=False,require_parameters=True,data_collection='deny',
            max_price=dict(prompt=float(s.prompt_price_per_million),completion=float(s.completion_price_per_million),request=0))
        if s.provider_slug:provider['only']=[s.provider_slug]
        body=dict(model=self.model,messages=messages,max_tokens=s.max_tokens,stream=False,
                  provider=provider,usage={'include':True},response_format={'type':'json_object'})
        if self.reasoning_effort is not None:body['reasoning']={'effort':self.reasoning_effort,'exclude':True}
        if self.output_model is not None:
            from krugradeai.codex_provider import generate_output_schema
            body['response_format']={'type':'json_schema','json_schema':dict(name='grading',strict=True,schema=generate_output_schema(self.output_model))}
        return body

    def generate(self,request):
        from krugradeai.training import checked,seal,write_json
        from krugradeai.training_data import digest,canonical
        from krugradeai.evaluation_runner import writer_lock
        self.last_usage=None;self.last_cost_usd=None;self.last_latency_seconds=None;self.effective_model=None
        s=self.settings;body=self.payload(request)
        directory=Path(s.budget_directory).resolve();directory.mkdir(parents=True,exist_ok=True)
        with writer_lock(directory):
            path=directory/'budget.json'
            state=checked(path) if path.exists() else dict(max_calls=s.max_calls,max_cost_usd=str(s.max_cost_usd),entries=[],halted=False)
            if state['max_calls']!=s.max_calls or decimal(state['max_cost_usd'])!=s.max_cost_usd:
                raise BudgetError('Budget configuration changed')
            if state['halted'] or any(e['status']!='completed' for e in state['entries']):
                raise BudgetError('Previous uncertain or failed call; budget is halted')
            if len(state['entries'])>=s.max_calls:raise BudgetError('Maximum provider attempts exhausted')
            spent=sum((decimal(e['cost_usd']) for e in state['entries']),Decimal(0));remaining=s.max_cost_usd-spent
            # Text-only estimate deliberately overestimates UTF-8 input plus framing/schema.
            # It is not the sole enforcement mechanism for real data: require a non-resetting
            # server key cap at or below the remaining local allowance, before every call.
            input_bound=s.context_length if s.synthetic_only else len(json.dumps(body,ensure_ascii=False).encode('utf8'))+4096
            reserve=(input_bound*s.prompt_price_per_million+s.max_tokens*s.completion_price_per_million)/1_000_000
            if reserve>remaining:raise BudgetError('Conservative request reservation exceeds remaining spending ceiling')
            key=private_key(s.key_file)
            if not s.synthetic_only:
                info=self.transport('GET','/key',None,key,self.timeout_seconds).get('data',{})
                try:
                    cap=decimal(info['limit']);available=decimal(info['limit_remaining'])
                    valid=0<available<=remaining+Decimal('0.000000001') and cap<=s.max_cost_usd and 'limit_reset' in info and info['limit_reset'] is None
                except (KeyError,ValueError,TypeError):valid=False
                if not valid:raise BudgetError('A non-resetting server-side key cap no greater than $0.20 and remaining budget is required')
            entry=dict(index=len(state['entries']),status='started',requested_model=self.model,provider='openrouter',
                role=self.role,identity_status='UNVERIFIED',request_sha256=digest(canonical(body)),
                reservation_usd=str(reserve),cost_usd=None,timestamp=datetime.now(timezone.utc).isoformat(),
                settings=dict(max_tokens=s.max_tokens,reasoning_effort=self.reasoning_effort,provider=body['provider']))
            state['entries'].append(entry);write_json(path,seal(state))
            started=time.monotonic()
            try:
                response=self.transport('POST','/chat/completions',body,key,self.timeout_seconds)
                usage=response['usage'];cost=decimal(usage['cost'])
                self.last_cost_usd=str(cost)
                entry['cost_usd']=str(cost)
                if cost>reserve or cost>remaining:raise OpenRouterError('Actual cost exceeded reservation; all further calls halted')
                if usage.get('is_byok') is True:raise OpenRouterError('External BYOK cost cannot be enforced')
                counts={name:usage[name] for name in ('prompt_tokens','completion_tokens','total_tokens')}
                if any(type(v) is not int or v<0 for v in counts.values()):raise OpenRouterError('Invalid token usage')
                self.last_usage=dict(**counts,cost_usd=str(cost),latency_seconds=time.monotonic()-started,
                    reasoning_tokens=usage.get('completion_tokens_details',{}).get('reasoning_tokens'),
                    generation_id=response.get('id'),upstream_provider=response.get('provider'))
                if response.get('model')!=self.model:raise OpenRouterError('Reported model does not match requested model')
                self.effective_model=response['model']
                choice=response['choices'][0]
                if choice.get('finish_reason')!='stop':raise OpenRouterError('Incomplete response; no retry')
                raw=choice['message']['content']
                if not isinstance(raw,str) or not raw.strip():raise OpenRouterError('Missing response text')
                if self.unwrap:raw=json.dumps(json.loads(raw,object_pairs_hook=_unique_object,parse_constant=_reject_constant)['result'],ensure_ascii=False)
                entry.update(status='completed',identity_status='VERIFIED',effective_model=self.effective_model,usage=self.last_usage)
            except Exception as error:
                self.last_latency_seconds=time.monotonic()-started
                state['halted']=True
                entry.update(status='failed',identity_status='FAILED',failure_category=getattr(error,'stage',type(error).__name__),
                             usage=self.last_usage,latency_seconds=self.last_latency_seconds)
                write_json(path,seal(state));self._log(entry)
                raise OpenRouterError('OpenRouter request failed; shared budget halted; inspect sanitized ledger') from None
            self.last_latency_seconds=time.monotonic()-started;entry['latency_seconds']=self.last_latency_seconds
            write_json(path,seal(state));self._log(entry)
            return raw

    def _log(self,entry):
        if self.invocation_log:
            self.invocation_log.parent.mkdir(parents=True,exist_ok=True)
            with self.invocation_log.open('a',encoding='utf8') as stream:stream.write(json.dumps(entry)+'\n')
