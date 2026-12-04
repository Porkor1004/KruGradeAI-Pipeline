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
from krugradeai.openrouter_budget import BudgetExhausted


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
    names=('evaluation_runner.py','evaluation_recovery.py','evaluation_migration.py','evaluation_activation.py','evaluation_response_recovery.py','evaluation_renewal.py','evaluation_model2.py','evaluation_config.py','evaluation_adapters.py','evaluation_metrics.py','benchmark_preparation.py','benchmark_eligibility.py',
           'training_data.py','training.py','metrics.py','models.py','optimization_models.py',
           'codex_provider.py','openrouter_provider.py','openrouter_evaluation.py','openrouter_budget.py','openrouter_benchmark.py','model_configuration.py','model_routing.py','system_prompt_export.py','grader.py')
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


def recovered_failure_keys(directory,manifest,state):
    """A bare checkpoint flag can never authorize continuing after a failure."""
    if 'recovery.json' not in manifest['files']:return set()
    receipt=checked(directory/'recovery.json')
    anchor_inputs=manifest['files']['inputs.json'];anchor_code=manifest['code_hashes']
    extra_recovered=set()
    model_activation=checked(directory/'model2-activation.json') if 'model2-activation.json' in manifest['files'] else None
    def rewind_model_activation():
        nonlocal anchor_inputs,anchor_code,model_activation
        if model_activation is None:return
        r=model_activation
        if (digest((directory/'model2-activation.json').read_bytes())!=manifest['files']['model2-activation.json']
            or r.get('operator_confirmed') is not True or r.get('experiment_id')!=state['experiment_id']
            or r.get('new_inputs_sha256')!=anchor_inputs or r.get('new_code_hashes')!=anchor_code
            or r.get('model')!='anthropic/claude-fable-5.1' or r.get('after_attempts')!=50
            or digest(canonical(state['entries'][:50]))!=r['model1_entries_sha256']
            or digest(canonical({k:v for k,v in state['outcomes'].items() if k in {e['key'] for e in state['entries'][:50]}}))!=r['model1_outcomes_sha256']):
            raise ValueError('Model 2 activation receipt mismatch')
        anchor_inputs=r['old_inputs_sha256'];anchor_code=r['old_code_hashes'];model_activation=None
    recovery_names=[n for n in manifest['files'] if n=='response-recovery.json' or
                    (n.startswith('response-recovery-') and n.endswith('.json') and n[18:-5].isdigit())]
    recovery_names.sort(key=lambda n:2 if n=='response-recovery.json' else int(n[18:-5]),reverse=True)
    renewal=checked(directory/'authorization-renewal.json') if 'authorization-renewal.json' in manifest['files'] else None
    def rewind_renewal():
        nonlocal anchor_inputs,anchor_code,renewal
        if renewal is None:return
        if (digest((directory/'authorization-renewal.json').read_bytes())!=manifest['files']['authorization-renewal.json']
            or renewal.get('operator_confirmed') is not True or renewal.get('experiment_id')!=state['experiment_id']
            or renewal.get('new_inputs_sha256')!=anchor_inputs or renewal.get('new_code_hashes')!=anchor_code
            or renewal.get('model')!='google/gemini-4-argon' or renewal.get('maximum_record_position')!=50):
            raise ValueError('Authorization renewal receipt mismatch')
        anchor_inputs=renewal['old_inputs_sha256'];anchor_code=renewal['old_code_hashes'];renewal=None
    for recovery_name in recovery_names:
        position=2 if recovery_name=='response-recovery.json' else int(recovery_name[18:-5])
        if model_activation is not None and position<=50:rewind_model_activation()
        if renewal is not None and position<=renewal['after_attempts']:rewind_renewal()
        if digest((directory/recovery_name).read_bytes())!=manifest['files'][recovery_name]:
            raise ValueError('Response recovery receipt hash mismatch')
        recovered_response=checked(directory/recovery_name)
        if (recovered_response.get('operator_confirmed') is not True
            or recovered_response.get('experiment_id')!=state['experiment_id']
            or recovered_response.get('new_inputs_sha256')!=anchor_inputs
            or recovered_response.get('new_code_hashes')!=anchor_code
            or recovered_response.get('activation_sha256')!=manifest['files'].get('activation.json')):
            raise ValueError('Response recovery receipt mismatch')
        matching=[e for e in state['entries'] if e['key']==recovered_response['entry_key']]
        if (len(matching)!=1 or matching[0].get('accounting_reconciled') is not True
            or matching[0].get('cost_usd')!=recovered_response['actual_cost_usd']
            or matching[0].get('request_id')!=recovered_response['generation_id']):raise ValueError('Response recovery state mismatch')
        if recovered_response['disposition']=='charged_failed':
            if matching[0]['status']!='failed':raise ValueError('Response recovery disposition mismatch')
            extra_recovered.add(matching[0]['key'])
        elif recovered_response['disposition']=='accepted_prediction':
            if matching[0]['status']!='completed':raise ValueError('Response recovery disposition mismatch')
        else:raise ValueError('Unknown response recovery disposition')
        anchor_inputs=recovered_response['old_inputs_sha256'];anchor_code=recovered_response['old_code_hashes']
    rewind_model_activation()
    rewind_renewal()
    if 'activation.json' in manifest['files']:
        if digest((directory/'activation.json').read_bytes())!=manifest['files']['activation.json']:
            raise ValueError('Activation receipt hash mismatch')
        activation=checked(directory/'activation.json')
        if (activation.get('operator_confirmed') is not True or activation.get('experiment_id')!=state['experiment_id']
            or activation.get('new_inputs_sha256')!=anchor_inputs or activation.get('new_code_hashes')!=anchor_code
            or activation.get('migration_sha256')!=manifest['files'].get('migration.json')):
            raise ValueError('Activation receipt mismatch')
        anchor_inputs=activation['old_inputs_sha256'];anchor_code=activation['old_code_hashes']
    if 'migration.json' in manifest['files']:
        if digest((directory/'migration.json').read_bytes())!=manifest['files']['migration.json']:
            raise ValueError('Migration receipt hash mismatch')
        migration=checked(directory/'migration.json')
        if (migration.get('operator_confirmed') is not True or migration.get('experiment_id')!=state['experiment_id']
            or migration.get('new_inputs_sha256')!=anchor_inputs or migration.get('new_code_hashes')!=anchor_code
            or migration.get('recovery_sha256')!=manifest['files']['recovery.json']):
            raise ValueError('Migration receipt mismatch')
        anchor_inputs=migration['old_inputs_sha256'];anchor_code=migration['old_code_hashes']
    matches=[e for e in state['entries'] if e['key']==receipt.get('entry_key')]
    if (receipt.get('operator_confirmed') is not True or receipt.get('disposition')!='charged_failed_response_unavailable'
        or receipt.get('experiment_id')!=state['experiment_id'] or receipt.get('new_code_hashes')!=anchor_code
        or receipt.get('inputs_sha256')!=anchor_inputs or len(matches)!=1):
        raise ValueError('Recovery receipt mismatch')
    entry=matches[0]
    if (entry.get('accounting_reconciled') is not True or entry['status']!='failed'
        or entry.get('request_id')!=receipt.get('generation_id') or entry.get('cost_usd')!=receipt.get('actual_cost_usd')):
        raise ValueError('Recovery checkpoint mismatch')
    return {entry['key']}|extra_recovered


def _report(directory,manifest,state):
    config,rows,variants,dataset=_inputs(directory)
    outcomes=list(state['outcomes'].values())
    by_variant={p['name']:[o for o in outcomes if o['variant']==p['name']] for p in variants}
    comparisons={a['name']+' vs '+b['name']:paired_report(rows,by_variant[a['name']],by_variant[b['name']],
                a['prompt_sha256'],b['prompt_sha256']) for a,b in combinations(variants,2)}
    complete=len(outcomes)==len(rows)*len(variants)
    failures=any(o['status'] in ('invalid','provider_failure','unsupported') for o in outcomes)
    status=('completed_with_failures' if failures else 'completed') if complete else (
        'budget_exhausted' if state.get('stop_reason')=='budget_exhausted' or len(state['entries'])>=config.max_calls else 'interrupted')
    entries=state['entries']
    identity='FAILED' if any(e['status']=='failed' for e in entries) else ('VERIFIED' if entries and all(e.get('effective_model') for e in entries) else 'UNVERIFIED')
    supplemental={}
    if config.experiment_type=='model_comparison':
        from krugradeai.benchmark_preparation import benchmark_statistics
        supplemental=benchmark_statistics(rows,outcomes,entries,[v['name'] for v in variants])
    return dict(stop_reason=state.get('stop_reason'),benchmark_statistics=supplemental,status=status,experiment_id=manifest['experiment_id'],run_directory=str(directory),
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
    config,rows,variants,dataset=_inputs(directory)
    if config.provider=='openrouter':
        from krugradeai.openrouter_evaluation import initialize_secret_protection
        guard=initialize_secret_protection(config.openrouter)
        guard(dict(config=config.model_dump(mode='json'),rows=rows,variants=variants,dataset=dataset,state=state))
    result=_report(directory,manifest,state)
    if config.provider=='openrouter':guard(result)
    return result


def validate_evaluation(config):
    """Read data/prompt snapshots only; never construct a provider or read credentials."""
    if config.benchmark_profile:
        from krugradeai.benchmark_preparation import prepare
        return prepare(config)
    rows,metadata=load_records(config);variants=resolve_prompts(config)
    if config.pilot_profile:
        from krugradeai.openrouter_benchmark import validate_pilot
        validate_pilot(config,rows,variants)
    from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
    readiness=config.monetary_readiness()
    blockers=readiness['blockers']
    return dict(metadata,status='validated_offline',evidence_status=readiness['evidence_status'],ledger_verified=readiness['ledger_verified'],live_ready=not blockers,live_blockers=blockers,planned_calls=len(rows)*len(variants),max_calls=config.max_calls,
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


def run(config=None,*,resume=None,live=False,provider_factory=None,authorize_external_data=False,stop_after_records=None,only_model=None):
    if stop_after_records is not None and (type(stop_after_records) is not int or stop_after_records<1):
        raise ValueError('stop_after_records must be a positive integer')
    def check_preparation(settings):
        if settings.preparation_only:raise ValueError('preparation_only: inference is disabled')
        if settings.benchmark_profile:
            from krugradeai.benchmark_preparation import load_benchmark_records,FROZEN_V3
            load_benchmark_records(settings)
            if any(v['prompt_sha256']!=FROZEN_V3 or v['adapter']!='canonical_v1' for v in resolve_prompts(settings)):
                raise ValueError('frozen_v3_mismatch')
    if config is not None:check_preparation(EvaluationConfig.model_validate(config))
    def require_monetary_safety(settings, variants):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        if isinstance(settings.openrouter, EvaluationOpenRouterSettings):
            smoke=settings.openrouter.controlled_smoke
            models=[v['requested_model'] for v in variants]
            full=settings.openrouter.controlled_benchmark
            if full:
                from krugradeai.openrouter_evaluation import BENCHMARK_MODELS
                if (settings.benchmark_profile!='four_model_50' or settings.execution_order!='model_major'
                    or settings.max_calls!=200 or settings.benchmark_selection_sha256!=full.selection_sha256
                    or models!=list(BENCHMARK_MODELS)):
                    raise ValueError('Controlled benchmark scope mismatch')
            if smoke:
                if (settings.benchmark_profile!='four_model_50' or settings.execution_order!='model_major'
                    or settings.benchmark_selection_sha256!=smoke.selection_sha256 or models[0]!=smoke.model):
                    raise ValueError('Controlled smoke scope mismatch')
                models=[smoke.model]
            if settings.openrouter.readiness_errors(models):
                raise ValueError('Live execution blocked: approved monetary safeguards are incomplete')
    protection=None
    def prepare_protection(settings):
        if settings.provider in ('codex_cli','openrouter') and not live:raise ValueError('Live evaluation requires --live')
        if settings.provider=='openrouter':
            if not authorize_external_data:raise ValueError('External student-data authorization is required')
            from krugradeai.openrouter_evaluation import initialize_secret_protection
            return initialize_secret_protection(settings.openrouter)
        return None
    def verify_live_ledger(settings):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        if isinstance(settings.openrouter,EvaluationOpenRouterSettings):
            from krugradeai.openrouter_budget import BudgetLedger
            BudgetLedger(settings.openrouter).verify()
    def persist(path,value):
        if protection is None:
            write_json(path,value)
            return
        protection(value)
        serialized=canonical(value)+'\n'
        protection(serialized)
        path=Path(path);temporary=path.with_name(path.name+'.tmp')
        with temporary.open('w',encoding='utf8',newline='\n') as stream:
            stream.write(serialized);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    if resume:
        directory=Path(resume).resolve();manifest,state=_verify(directory)
        stored,rows,variants,dataset=_inputs(directory)
        if config is not None and config!=stored:raise ValueError('Resume configuration differs')
        config=stored
        check_preparation(config)
        require_monetary_safety(config,variants)
        protection=prepare_protection(config)
        if protection is not None:
            protection(dict(config=config.model_dump(mode='json'),rows=rows,variants=variants,dataset=dataset,state=state,manifest=manifest))
        verify_live_ledger(config)
        if manifest['code_hashes']!=code_hashes():raise ValueError('Evaluator code changed; resume requires original code')
    else:
        config=EvaluationConfig.model_validate(config)
        rows,dataset=load_records(config);variants=resolve_prompts(config)
        require_monetary_safety(config,variants)
        if config.pilot_profile:
            from krugradeai.openrouter_benchmark import validate_pilot
            validate_pilot(config,rows,variants)
        directory=Path(config.output_directory).resolve()/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:10])
        if config.provider in ('codex_cli','openrouter') and not live:raise ValueError('Live evaluation requires --live')
        if config.provider=='openrouter' and not authorize_external_data:raise ValueError('External student-data authorization is required')
        protection=prepare_protection(config)
        inputs=dict(config=config.model_dump(mode='json'),rows=rows,variants=variants,dataset=dataset)
        if config.mock_responses:
            inputs['mock_responses']=json.loads(Path(config.mock_responses).read_text(encoding='utf8'))
        if protection is not None:protection(inputs)
        verify_live_ledger(config)
        directory.mkdir(parents=True,exist_ok=False)
        persist(directory/'inputs.json',inputs)
        manifest=dict(experiment_id=directory.name,created_at=now(),code_hashes=code_hashes(),
                      files={'inputs.json':digest((directory/'inputs.json').read_bytes())})
        persist(directory/'manifest.json',seal(manifest))
        state=dict(experiment_id=directory.name,entries=[],outcomes={})
        persist(directory/'checkpoint.json',seal(state))
    if config.pilot_profile:
        from krugradeai.openrouter_benchmark import validate_pilot
        validate_pilot(config,rows,variants)
    if config.provider in ('codex_cli','openrouter') and not live:raise ValueError('Live resume requires --live')
    if config.provider=='openrouter' and not authorize_external_data:raise ValueError('External student-data authorization is required')
    if provider_factory is not None and config.provider!='mock':raise ValueError('Injected providers require mock configuration')
    with writer_lock(directory):
        # Re-read only after acquiring the writer lock, preventing stale concurrent resume.
        manifest,state=_verify(directory)
        secret_guards=[protection] if protection is not None else []
        if protection is not None:protection(dict(manifest=manifest,state=state))
        def guard_persistence(value):
            for guard in secret_guards:
                guard(value)
                guard(canonical(value))
        def save():
            guard_persistence(state)
            persist(directory/'checkpoint.json',seal(state))
        def finish():
            report=_report(directory,manifest,state)
            guard_persistence(report)
            guard_persistence(state)
            persist(directory/'outcomes.json',seal({'outcomes':list(state['outcomes'].values())}))
            persist(directory/'results.json',report)
            persist(directory/'provider-call-ledger.json',seal({'entries':state['entries']}))
            return report
        existing={e['key']:e for e in state['entries']}
        recovered=recovered_failure_keys(directory,manifest,state)
        if 'model2-activation.json' in manifest['files']:
            scope=checked(directory/'model2-activation.json')['model']
            if only_model not in (None,scope):raise ValueError('Activation is Model 2 only')
            only_model=scope
        elif 'authorization-renewal.json' in manifest['files']:
            scope=checked(directory/'authorization-renewal.json')['model']
            if only_model not in (None,scope):raise ValueError('Renewed authorization is Model 1 only')
            only_model=scope
        if 'response-recovery.json' in manifest['files'] and 'model2-activation.json' not in manifest['files']:
            scope=checked(directory/'response-recovery.json')['continuation_model']
            if only_model not in (None,scope):raise ValueError('Continuation is restricted to the recovered model')
            only_model=scope
        if only_model is not None and only_model not in [v['requested_model'] for v in variants]:
            raise ValueError('Requested execution model is not in the frozen benchmark')
        if config.execution_order=='model_major' and any(o['status'] in ('invalid','provider_failure','unsupported') and key not in recovered for key,o in state['outcomes'].items()):
            state['stop_reason']='prior_model_failure';save();return finish()
        state.pop('stop_reason',None)
        if config.execution_order=='model_major':
            batches=(((position,row,variant) for position,row in enumerate(rows)) for variant in variants)
        else:
            batches=(((position,row,variant) for variant in variants) for position,row in enumerate(rows))
        for batch in batches:
            for position,row,variant in batch:
                if only_model is not None and variant['requested_model']!=only_model:continue
                smoke=getattr(config.openrouter,'controlled_smoke',None)
                if smoke and (position>=5 or variant['requested_model']!=smoke.model):
                    state['stop_reason']='authorized_smoke_complete';save();return finish()
                if stop_after_records is not None and position>=stop_after_records:return finish()
                if config.execution_order=='model_major' and position>=5:
                    smoke_keys=[digest(canonical([variant['name'],r['id']])) for r in rows[:5]]
                    if any(state['outcomes'].get(k,{}).get('status') not in ('direct','human_review')
                           and k not in recovered for k in smoke_keys):
                        state['stop_reason']='smoke_validation_failed';save();return finish()
                key=digest(canonical([variant['name'],row['id']]))
                if key in state['outcomes']:continue
                base=dict(variant=variant['name'],record_id=row['id'],score=None)
                if not row['response']['text'].strip():
                    state['outcomes'][key]=dict(base,status='human_review',reason='Empty student answer');save();continue
                try:request=build_request(variant['adapter'],variant['text'],row)
                except UnsupportedInput as error:
                    state['outcomes'][key]=dict(base,status='unsupported',failure_category=str(error));save();continue
                provider=None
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
                        if hasattr(provider,'defer_completion'):
                            provider.defer_completion=True
                            provider.credential_loader=protection.credential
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
                        if hasattr(provider,'assert_safe'):provider.assert_safe(entry)
                    except BudgetExhausted:
                        # reserve() rejected before transport: not a billable attempt.
                        state['entries'].remove(entry);existing.pop(key,None)
                        state['stop_reason']='budget_exhausted';save();return finish()
                    except Exception as error:
                        entry.pop('response',None);entry.pop('response_sha256',None)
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
                    if provider is not None and config.provider=='openrouter':
                        entry['failure_categories']=getattr(provider,'last_failures',[])
                        entry['response_evidence']=getattr(provider,'last_response_evidence',None)
                    try:save()
                    except BaseException:
                        if hasattr(provider,'fail_request'):provider.fail_request()
                        raise
                if entry['status']!='completed':
                    if entry['status']=='started':
                        entry.update(status='failed',identity_status='FAILED',failure_category='uncertain_interrupted_attempt',finished_at=now())
                    status=entry.get('outcome_status','provider_failure')
                    state['outcomes'][key]=dict(base,status=status,failure_category=entry.get('failure_category','provider_failure'))
                else:
                    try:state['outcomes'][key]=dict(base,**normalize_output(variant['adapter'],entry['response'],row))
                    except (ValueError,TypeError,KeyError) as error:
                        state['outcomes'][key]=dict(base,status='invalid',failure_category=type(error).__name__)
                if entry['status']=='completed' and hasattr(provider,'assert_safe'):
                    provider.assert_safe(state['outcomes'][key])
                try:
                    save()
                    if hasattr(provider,'complete_request') and entry['status']=='completed':
                        if state['outcomes'][key]['status'] in ('direct','human_review'):provider.complete_request()
                        else:provider.fail_request()
                except BaseException:
                    if hasattr(provider,'fail_request'):provider.fail_request()
                    raise
                if config.provider=='openrouter' and state['outcomes'][key]['status'] in ('provider_failure','invalid'):
                    return finish()
                if config.failure_policy=='stop' and state['outcomes'][key]['status'] in ('provider_failure','invalid'):
                    return finish()
        return finish()
