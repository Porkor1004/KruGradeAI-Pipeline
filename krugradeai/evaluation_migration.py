"""Explicit offline 5-to-200 policy migration; no network or inference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from decimal import Decimal
from krugradeai.openrouter_budget import BudgetLedger,BudgetError
from krugradeai.openrouter_evaluation import (ControlledBenchmark,EvaluationOpenRouterProvider,
    BENCHMARK_MODELS,initialize_secret_protection)
from krugradeai.evaluation_config import EvaluationConfig,load_records
from krugradeai.evaluation_adapters import build_request
from krugradeai.training import checked,seal
from krugradeai.training_data import canonical,digest


def request_hashes(settings,rows,variants):
    result={}
    for variant in variants:
        model=variant['requested_model'];price=settings.model_pricing[model]
        provider=EvaluationOpenRouterProvider(model=model,settings=settings,reasoning_effort='high')
        provider.system_prompt=variant['text'];hashes=[]
        def ceiling(value):
            number=float(value)
            return math.nextafter(number,0) if Decimal(str(number))>value else number
        for row in rows:
            body=provider.payload(build_request(variant['adapter'],variant['text'],row))
            body['provider']['max_price']={'prompt':ceiling(price.input_usd_per_million),
                'completion':ceiling(price.output_usd_per_million),'request':0}
            hashes.append(digest(json.dumps(body,sort_keys=True,ensure_ascii=False)))
        result[model]=hashes
    return result


def expand_settings(config,rows,variants,approval):
    old=config.openrouter;smoke=old.controlled_smoke
    if not smoke or old.controlled_benchmark:raise BudgetError()
    if (approval.get('operator_approved') is not True or approval.get('maximum_primary_attempts')!=200
        or approval.get('credential_sha256')!=old.provider_spending_protection.credential_sha256
        or approval.get('selection_sha256')!=smoke.selection_sha256
        or approval.get('provider_limit_usd')!='15' or approval.get('cumulative_key_usage_stop_usd')!='12'):
        raise BudgetError()
    hashes=request_hashes(old,rows,variants)
    policy=ControlledBenchmark(operator_approved=True,no_hard_ceiling_acknowledged=smoke.no_hard_ceiling_acknowledged,
        approval_sha256=digest(canonical(approval)),selection_sha256=smoke.selection_sha256,
        baseline_key_usage=smoke.baseline_key_usage,expires_at=smoke.expires_at,
        request_sha256=hashes,retention_accepted=approval['retention_accepted'],
        byok_excluded_by_operator=approval['byok_excluded_by_operator'])
    policies={m:p.model_copy(update={'max_cost_usd':Decimal(15)}) for m,p in old.model_policies.items()}
    return old.model_copy(update={'max_cost_usd':Decimal(15),'controlled_smoke':None,
        'controlled_benchmark':policy,'model_policies':policies})


def durable_write(path,data,guard):
    guard(data.decode('utf8'))
    guard(json.loads(data))
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def encoded(value):return (canonical(value)+'\n').encode('utf8')


def apply_staged(directory,guard):
    """Repeat an interrupted explicit migration; never repair during evaluation."""
    from krugradeai.evaluation_runner import code_hashes
    stage=directory/'policy-migration';journal=checked(stage/'journal.json');guard(journal)
    if journal['new_code_hashes']!=code_hashes():raise BudgetError()
    blobs={}
    for name,sha in journal['stage_files'].items():
        if name not in ('old-inputs.json','new-inputs.json','old-manifest.json','new-manifest.json','migration.json'):raise BudgetError()
        data=(stage/name).read_bytes()
        if digest(data)!=sha:raise BudgetError()
        guard(json.loads(data));guard(data.decode('utf8'));blobs[name]=data
    old=EvaluationConfig.model_validate(json.loads(blobs['old-inputs.json'])['config'])
    new=EvaluationConfig.model_validate(json.loads(blobs['new-inputs.json'])['config'])
    if digest((directory/'checkpoint.json').read_bytes())!=journal['checkpoint_sha256']:raise BudgetError()
    if digest((directory/'recovery.json').read_bytes())!=journal['recovery_sha256']:raise BudgetError()
    for name in ('inputs.json','manifest.json'):
        current=(directory/name).read_bytes()
        if current not in (blobs['old-'+name],blobs['new-'+name]):raise BudgetError()
    if (directory/'migration.json').exists() and (directory/'migration.json').read_bytes()!=blobs['migration.json']:raise BudgetError()
    def persist():
        durable_write(directory/'migration.json',blobs['migration.json'],guard)
        durable_write(directory/'inputs.json',blobs['new-inputs.json'],guard)
        durable_write(directory/'manifest.json',blobs['new-manifest.json'],guard)
    try:BudgetLedger(new.openrouter).verify()
    except BudgetError:
        BudgetLedger(old.openrouter).migrate_policy(new.openrouter,persist,operator_confirmed=True,
            expected_charges_sha256=json.loads(blobs['migration.json'])['charges_sha256'])
    else:
        # A committed migration must already have its complete durable artifacts.
        if any((directory/name).read_bytes()!=blobs['new-'+name] for name in ('inputs.json','manifest.json')):raise BudgetError()
    BudgetLedger(new.openrouter).verify()
    return new


def migrate_run(directory,approval,*,operator_confirmed=False):
    if not operator_confirmed:raise BudgetError()
    from krugradeai.evaluation_runner import (_verify,_inputs,writer_lock,code_hashes,recovered_failure_keys,resolve_prompts)
    directory=Path(directory).resolve()
    with writer_lock(directory):
        stage=directory/'policy-migration'
        if (stage/'journal.json').exists():
            old=EvaluationConfig.model_validate(json.loads((stage/'old-inputs.json').read_text())['config'])
            guard=initialize_secret_protection(old.openrouter)
            result=apply_staged(directory,guard)
        else:
            manifest,state=_verify(directory);config,rows,variants,dataset=_inputs(directory)
            guard=initialize_secret_protection(config.openrouter)
            guard(dict(manifest=manifest,state=state,config=config.model_dump(mode='json'),rows=rows,variants=variants,dataset=dataset,approval=approval))
            if (config.benchmark_profile!='four_model_50' or config.execution_order!='model_major'
                or len(rows)!=50 or len({r['id'] for r in rows})!=50
                or [v['requested_model'] for v in variants]!=list(BENCHMARK_MODELS)
                or load_records(config)[0]!=rows or resolve_prompts(config)!=variants):raise BudgetError()
            recovered=recovered_failure_keys(directory,manifest,state)
            if len(recovered)!=1 or len(state['entries'])!=1:raise BudgetError()
            entry=state['entries'][0]
            if (entry['key']!=digest(canonical([variants[0]['name'],rows[0]['id']]))
                or entry['key'] not in recovered or Decimal(entry['cost_usd'])!=Decimal('.02546')):raise BudgetError()
            old_ledger=BudgetLedger(config.openrouter);old_ledger.verify()
            new_settings=expand_settings(config,rows,variants,approval)
            new_config=config.model_copy(update={'openrouter':new_settings,'preparation_only':True})
            new_config=EvaluationConfig.model_validate(new_config.model_dump())
            if request_hashes(new_settings,rows,variants)!=new_settings.controlled_benchmark.request_sha256:raise BudgetError()
            with old_ledger.transaction() as db:
                charges=db.execute('SELECT request_id,reserved,actual,status FROM charges ORDER BY request_id').fetchall()
                if (len(charges)!=1 or charges[0][0]!=new_settings.controlled_benchmark.ordered_requests()[0]
                    or Decimal(charges[0][2])!=Decimal('.02546') or charges[0][3]!='settled'):raise BudgetError()
            old_inputs=(directory/'inputs.json').read_bytes();old_manifest=(directory/'manifest.json').read_bytes()
            inputs=json.loads(old_inputs);inputs['config']=new_config.model_dump(mode='json');new_inputs=encoded(inputs)
            receipt=dict(operator_confirmed=True,experiment_id=state['experiment_id'],
                old_inputs_sha256=digest(old_inputs),new_inputs_sha256=digest(new_inputs),
                old_code_hashes=manifest['code_hashes'],new_code_hashes=code_hashes(),
                recovery_sha256=manifest['files']['recovery.json'],checkpoint_sha256=digest((directory/'checkpoint.json').read_bytes()),
                old_policy_fingerprint=old_ledger.policy,new_policy_fingerprint=BudgetLedger(new_settings).policy,
                charges_sha256=digest(canonical(charges)),approval=approval,maximum_primary_attempts=200,
                previous_charge_usd='0.02546',next_record_position=2,preparation_only=True)
            migration=encoded(seal(receipt));manifest['files']['migration.json']=digest(migration)
            manifest['files']['inputs.json']=digest(new_inputs);manifest['code_hashes']=code_hashes()
            blobs={'old-inputs.json':old_inputs,'new-inputs.json':new_inputs,'old-manifest.json':old_manifest,
                   'new-manifest.json':encoded(seal(manifest)),'migration.json':migration}
            stage.mkdir(exist_ok=True)
            for name,data in blobs.items():
                target=stage/name
                if target.exists() and target.read_bytes()!=data:raise BudgetError()
                durable_write(target,data,guard)
            journal=dict(stage_files={n:digest(b) for n,b in blobs.items()},new_code_hashes=code_hashes(),
                checkpoint_sha256=receipt['checkpoint_sha256'],recovery_sha256=receipt['recovery_sha256'])
            durable_write(stage/'journal.json',encoded(seal(journal)),guard)
            result=apply_staged(directory,guard)
        manifest,state=_verify(directory)
        if len(recovered_failure_keys(directory,manifest,state))!=1:raise BudgetError()
        return dict(status='migrated_offline',ledger_integrity='PASS',preserved_charge_usd='0.02546',
            primary_attempts=1,next_record_position=2,maximum_primary_attempts=200,
            preparation_only=result.preparation_only,readiness_errors=result.openrouter.readiness_errors(list(BENCHMARK_MODELS)),new_inference_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True);parser.add_argument('--attestation',required=True)
    parser.add_argument('--operator-confirmed',required=True,action='store_true');args=parser.parse_args()
    try:result=migrate_run(args.run,json.loads(Path(args.attestation).read_text(encoding='utf8')),operator_confirmed=args.operator_confirmed)
    except Exception:parser.exit(1,'Offline migration blocked; no inference or ledger reset. Preserve staging for explicit recovery.\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
