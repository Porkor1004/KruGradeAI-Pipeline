"""Fixed-prompt evaluation with immutable inputs and no-retry write-ahead accounting."""
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from uuid import uuid4
from krugradeai.evaluation_config import EvaluationConfig, load_records
from krugradeai.evaluation_adapters import ADAPTER_VERSION, CompanyOutput, UnsupportedInput, build_request, normalize_output
from krugradeai.evaluation_metrics import report_metrics, paired_report
from krugradeai.training_data import canonical, digest
from krugradeai.training import write_json, checked, seal, verify_run
from krugradeai.model_configuration import resolve_route


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def writer_lock(directory):
    """OS-owned lock is released even if the process terminates mid-call."""
    with (directory/'writer.lock').open('a+b') as stream:
        stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def code_hashes():
    names=('evaluation_runner.py','evaluation_config.py','evaluation_adapters.py','evaluation_metrics.py',
           'training_data.py','training.py','metrics.py','models.py','optimization_models.py',
           'codex_provider.py','openrouter_provider.py','openrouter_evaluation.py','openrouter_benchmark.py','model_configuration.py','model_routing.py','system_prompt_export.py','grader.py')
    return {name:digest(Path(__file__).with_name(name).read_bytes()) for name in names}


def resolve_prompts(config):
    result=[]
    for p in config.prompts:
        release_hash=None
        if p.release:
            directory=Path(p.release).resolve()
            # Preflight every referenced member before the existing release verifier reads it.
            for manifest in ('run-manifest.json','release.json'):
                for name in checked(directory/manifest)['files']:
                    target=(directory/name).resolve()
                    if not target.is_relative_to(directory) or 'test' in target.stem.lower():
                        raise ValueError('Unsafe release member')
            release=verify_run(directory,release=True)
            source=directory/'system-prompt.txt';release_hash=digest((directory/'release.json').read_bytes())
            if digest(source.read_bytes())!=release['prompt_sha256']:raise ValueError('Release prompt mismatch')
        else:source=Path(p.file).resolve()
        content=source.read_bytes();text=content.decode('utf8')
        if not text.strip():raise ValueError('Empty prompt')
        sha=digest(content)
        if p.sha256 and p.sha256!=sha:raise ValueError('Configured prompt hash mismatch')
        identity=None
        if p.source_identity_file:
            identity=json.loads(Path(p.source_identity_file).read_text(encoding='utf8'))
            if identity['prompt_sha256']!=sha:raise ValueError('Source identity does not match prompt')
        result.append(dict(name=p.name,text=text,prompt_sha256=sha,source=str(source),
            resolved_configuration=resolve_route(config,'evaluation_grader',p.model or config.model).model_dump(mode='json'),
            source_identity=identity,
            release_sha256=release_hash,adapter=p.adapter,adapter_version=ADAPTER_VERSION,
            mode='TEXT-MODE ADAPTED' if p.adapter=='company_question_v1' else 'TEXT-MODE',
            production_equivalent=False,requested_model=p.model or config.model))
    if config.experiment_type=='model_comparison' and len({(p['prompt_sha256'],p['adapter']) for p in result})!=1:
        raise ValueError('Model comparisons require identical prompt and adapter')
    return result


def _verify(directory):
    manifest=checked(directory/'manifest.json')
    for name,sha in manifest['files'].items():
        target=(directory/name).resolve()
        if not target.is_relative_to(directory) or digest(target.read_bytes())!=sha:
            raise ValueError('Evaluation input integrity mismatch')
    state=checked(directory/'checkpoint.json')
    if state['experiment_id']!=manifest['experiment_id']:raise ValueError('Checkpoint identity mismatch')
    for e in state['entries']:
        if e['status']=='completed' and digest(e['response'])!=e['response_sha256']:
            raise ValueError('Response integrity mismatch')
    return manifest,state


def _inputs(directory):
    data=json.loads((directory/'inputs.json').read_text(encoding='utf8'))
    return EvaluationConfig.model_validate(data['config']),data['rows'],data['variants'],data['dataset']


def _report(directory,manifest,state):
    config,rows,variants,dataset=_inputs(directory)
    outcomes=list(state['outcomes'].values())
    by_variant={p['name']:[o for o in outcomes if o['variant']==p['name']] for p in variants}
    comparisons={a['name']+' vs '+b['name']:paired_report(rows,by_variant[a['name']],by_variant[b['name']],
                a['prompt_sha256'],b['prompt_sha256']) for a,b in combinations(variants,2)}
    complete=len(outcomes)==len(rows)*len(variants)
    failures=any(o['status'] in ('invalid','provider_failure','unsupported') for o in outcomes)
    status=('completed_with_failures' if failures else 'completed') if complete else (
        'budget_exhausted' if len(state['entries'])>=config.max_calls else 'interrupted')
    entries=state['entries']
    identity='FAILED' if any(e['status']=='failed' for e in entries) else ('VERIFIED' if entries and all(e.get('effective_model') for e in entries) else 'UNVERIFIED')
    return dict(status=status,experiment_id=manifest['experiment_id'],run_directory=str(directory),
        created_at=manifest['created_at'],updated_at=now(),experiment_type=config.experiment_type,
        provider=config.provider,identity_status=identity,attempts=len(entries),max_calls=config.max_calls,
        model_settings=dict(resolve_route(config,'evaluation_grader').model_dump(mode='json'),sandbox='read-only' if config.provider=='codex_cli' else None),
        usage_by_variant={p['name']:usage_summary([e for e in entries if e['variant']==p['name']]) for p in variants},
        dataset=dataset,variants=[{k:v for k,v in p.items() if k!='text'} for p in variants],
        model_identities=[dict(requested_model=e['requested_model'],effective_model=e.get('effective_model'),
            identity_status='FAILED' if e['status']=='failed' else ('VERIFIED' if e.get('effective_model') else 'UNVERIFIED')) for e in entries],
        metrics={name:report_metrics(rows,items) for name,items in by_variant.items()},comparisons=comparisons,
        completed_cells=len(outcomes),total_cells=len(rows)*len(variants),
        failure_categories={o['variant']+':'+o['record_id']:o['failure_category'] for o in outcomes if o.get('failure_category')})


def inspect_evaluation(path):
    directory=Path(path).resolve();manifest,state=_verify(directory)
    return _report(directory,manifest,state)


def validate_evaluation(config):
    """Read data/prompt snapshots only; never construct a provider or read credentials."""
    rows,metadata=load_records(config);variants=resolve_prompts(config)
    if config.pilot_profile:
        from krugradeai.openrouter_benchmark import validate_pilot
        validate_pilot(config,rows,variants)
    return dict(metadata,status='validated_offline',planned_calls=len(rows)*len(variants),max_calls=config.max_calls,
        prompt_hashes={v['name']:v['prompt_sha256'] for v in variants},
        requested_models={v['name']:v['requested_model'] for v in variants},credentials_accessed=False,
        network_requests=0,pilot_profile=config.pilot_profile)


def usage_summary(entries):
    from decimal import Decimal
    usage=[e['usage'] for e in entries if e.get('usage')]
    costs=[e.get('cost_usd') if e.get('cost_usd') is not None else (e.get('usage') or {}).get('cost_usd') for e in entries]
    cost_total=sum((Decimal(c) for c in costs if c is not None),Decimal(0))
    complete_tokens=len(usage)==len(entries) and all(
        u.get(k) is not None for u in usage for k in ('prompt_tokens','completion_tokens','total_tokens'))
    known=complete_tokens and all(c is not None for c in costs)
    def tokens(name):
        return sum(u[name] for u in usage) if len(usage)==len(entries) and all(u.get(name) is not None for u in usage) else None
    return dict(attempts=len(entries),accounted_attempts=len(usage),complete_accounting=known,
        actual_cost_usd=str(cost_total) if all(c is not None for c in costs) else None,
        known_cost_usd=str(cost_total),
        prompt_tokens=tokens('prompt_tokens'),completion_tokens=tokens('completion_tokens'),
        total_latency_seconds=sum(e.get('latency_seconds') or (e.get('usage') or {}).get('latency_seconds',0) for e in entries))


def run(config=None,*,resume=None,live=False,provider_factory=None,authorize_external_data=False):
    if resume:
        directory=Path(resume).resolve();manifest,state=_verify(directory)
        stored,rows,variants,dataset=_inputs(directory)
        if config is not None and config!=stored:raise ValueError('Resume configuration differs')
        config=stored
        if manifest['code_hashes']!=code_hashes():raise ValueError('Evaluator code changed; resume requires original code')
    else:
        config=EvaluationConfig.model_validate(config)
        rows,dataset=load_records(config);variants=resolve_prompts(config)
        if config.pilot_profile:
            from krugradeai.openrouter_benchmark import validate_pilot
            validate_pilot(config,rows,variants)
        directory=Path(config.output_directory).resolve()/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:10])
        if config.provider in ('codex_cli','openrouter') and not live:raise ValueError('Live evaluation requires --live')
        if config.provider=='openrouter' and not authorize_external_data:raise ValueError('External student-data authorization is required')
        directory.mkdir(parents=True,exist_ok=False)
        inputs=dict(config=config.model_dump(mode='json'),rows=rows,variants=variants,dataset=dataset)
        if config.mock_responses:
            inputs['mock_responses']=json.loads(Path(config.mock_responses).read_text(encoding='utf8'))
        write_json(directory/'inputs.json',inputs)
        manifest=dict(experiment_id=directory.name,created_at=now(),code_hashes=code_hashes(),
                      files={'inputs.json':digest((directory/'inputs.json').read_bytes())})
        write_json(directory/'manifest.json',seal(manifest))
        state=dict(experiment_id=directory.name,entries=[],outcomes={})
        write_json(directory/'checkpoint.json',seal(state))
    if config.pilot_profile:
        from krugradeai.openrouter_benchmark import validate_pilot
        validate_pilot(config,rows,variants)
    if config.provider in ('codex_cli','openrouter') and not live:raise ValueError('Live resume requires --live')
    if config.provider=='openrouter' and not authorize_external_data:raise ValueError('External student-data authorization is required')
    if provider_factory is not None and config.provider!='mock':raise ValueError('Injected providers require mock configuration')
    with writer_lock(directory):
        # Re-read only after acquiring the writer lock, preventing stale concurrent resume.
        manifest,state=_verify(directory)
        def save():write_json(directory/'checkpoint.json',seal(state))
        def finish():
            report=_report(directory,manifest,state)
            write_json(directory/'outcomes.json',seal({'outcomes':list(state['outcomes'].values())}))
            write_json(directory/'results.json',report)
            write_json(directory/'provider-call-ledger.json',seal({'entries':state['entries']}))
            return report
        existing={e['key']:e for e in state['entries']}
        for row in rows:
            for variant in variants:
                key=digest(canonical([variant['name'],row['id']]))
                if key in state['outcomes']:continue
                base=dict(variant=variant['name'],record_id=row['id'],score=None)
                if not row['response']['text'].strip():
                    state['outcomes'][key]=dict(base,status='human_review',reason='Empty student answer');save();continue
                try:request=build_request(variant['adapter'],variant['text'],row)
                except UnsupportedInput as error:
                    state['outcomes'][key]=dict(base,status='unsupported',failure_category=str(error));save();continue
                entry=existing.get(key)
                request_hash=digest(request)
                if entry and entry['request_sha256']!=request_hash:raise ValueError('Resume request mismatch')
                if entry is None:
                    if len(state['entries'])>=config.max_calls:return finish()
                    from krugradeai.model_configuration import resolve_route
                    route=resolve_route(config,'evaluation_grader',variant['requested_model'])
                    entry=dict(provider=route.provider,resolved_configuration=route.model_dump(mode='json'),role=route.role,key=key,variant=variant['name'],record_id=row['id'],requested_model=variant['requested_model'],
                        effective_model=None,identity_status='UNVERIFIED',request_sha256=request_hash,status='started',started_at=now())
                    state['entries'].append(entry);existing[key]=entry;save()
                    provider=None
                    try:
                        if provider_factory:provider=provider_factory(variant,config,directory)
                        elif config.provider in ('codex_cli','openrouter'):
                            from krugradeai.model_configuration import create_provider
                            company=variant['adapter']=='company_question_v1'
                            provider=create_provider(config,'evaluation_grader',model=variant['requested_model'],
                                transport_role='company_evaluator' if company else 'evaluation_grader',
                                output_model=CompanyOutput if company else None,invocation_log=directory/'invocations.jsonl')
                            if config.provider=='openrouter':provider.system_prompt=variant['text']
                        else:provider=None
                        if provider:raw=provider.generate(request)
                        else:
                            mocks=json.loads((directory/'inputs.json').read_text(encoding='utf8')).get('mock_responses',{})
                            raw=mocks[variant['name']][row['id']]
                            if not isinstance(raw,str):raw=canonical(raw)
                        entry.update(status='completed',response=raw,response_sha256=digest(raw),
                                     usage=getattr(provider,'last_usage',None),
                                     reported_model=getattr(provider,'reported_model',None),
                                     provider_attribution=getattr(provider,'last_provider',None),request_id=getattr(provider,'last_request_id',None),
                                     cost_usd=getattr(provider,'last_cost_usd',None),latency_seconds=getattr(provider,'last_latency_seconds',None),
                                     identity_status='VERIFIED' if getattr(provider,'effective_model',None) else 'UNVERIFIED',
                                     effective_model=getattr(provider,'effective_model',None),finished_at=now())
                    except Exception as error:
                        from krugradeai.codex_provider import CodexOutputError
                        from krugradeai.openrouter_evaluation import OpenRouterResponseError
                        entry.update(status='failed',identity_status='FAILED',error_type=type(error).__name__,
                                     effective_model=getattr(provider,'effective_model',None),
                                     usage=getattr(provider,'last_usage',None),
                                     reported_model=getattr(provider,'reported_model',None),
                                     provider_attribution=getattr(provider,'last_provider',None),request_id=getattr(provider,'last_request_id',None),
                                     cost_usd=getattr(provider,'last_cost_usd',None),latency_seconds=getattr(provider,'last_latency_seconds',None),
                                     outcome_status='invalid' if isinstance(error,(CodexOutputError,OpenRouterResponseError)) else 'provider_failure',
                                     failure_category=getattr(error,'stage',type(error).__name__),finished_at=now())
                    save()
                if entry['status']!='completed':
                    if entry['status']=='started':
                        entry.update(status='failed',identity_status='FAILED',failure_category='uncertain_interrupted_attempt',finished_at=now())
                    status=entry.get('outcome_status','provider_failure')
                    state['outcomes'][key]=dict(base,status=status,failure_category=entry.get('failure_category','provider_failure'))
                else:
                    try:state['outcomes'][key]=dict(base,**normalize_output(variant['adapter'],entry['response'],row))
                    except (ValueError,TypeError,KeyError) as error:
                        state['outcomes'][key]=dict(base,status='invalid',failure_category=type(error).__name__)
                save()
                if config.provider=='openrouter' and state['outcomes'][key]['status'] in ('provider_failure','invalid'):
                    return finish()
                if config.failure_policy=='stop' and state['outcomes'][key]['status'] in ('provider_failure','invalid'):
                    return finish()
        return finish()
