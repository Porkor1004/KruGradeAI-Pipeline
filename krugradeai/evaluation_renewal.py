"""Explicit, audited Model 1 expiry renewal. No inference or ledger initialization."""
import argparse
import json
from datetime import datetime,timezone
from decimal import Decimal
from pathlib import Path
from krugradeai.training import checked,seal
from krugradeai.training_data import canonical,digest
from krugradeai.evaluation_config import EvaluationConfig,load_records
from krugradeai.evaluation_migration import durable_write,encoded,request_hashes
from krugradeai.openrouter_budget import BudgetLedger,BudgetError,amount
from krugradeai.openrouter_evaluation import initialize_secret_protection,authenticated_metadata,smoke_key_usage

MODEL='google/gemini-4-argon'


def renew_run(directory,expires_at,*,operator_confirmed=False):
    if not operator_confirmed or not expires_at.tzinfo or expires_at<=datetime.now(timezone.utc):raise BudgetError()
    from krugradeai.evaluation_runner import _verify,_inputs,writer_lock,code_hashes,recovered_failure_keys,resolve_prompts
    directory=Path(directory).resolve()
    with writer_lock(directory):
        stage=directory/'authorization-renewal-stage'
        names=('old-inputs.json','new-inputs.json','old-manifest.json','new-manifest.json','authorization-renewal.json')
        if (stage/'journal.json').exists():
            journal=checked(stage/'journal.json');blobs={n:(stage/n).read_bytes() for n in names}
            if journal['new_code_hashes']!=code_hashes() or {n:digest(b) for n,b in blobs.items()}!=journal['stage_files']:raise BudgetError()
            old=EvaluationConfig.model_validate(json.loads(blobs['old-inputs.json'])['config'])
            new=EvaluationConfig.model_validate(json.loads(blobs['new-inputs.json'])['config'])
            receipt=json.loads(blobs['authorization-renewal.json'])
            if new.openrouter.controlled_benchmark.expires_at!=expires_at:raise BudgetError()
            guard=initialize_secret_protection(old.openrouter)
            for b in blobs.values():guard(b.decode());guard(json.loads(b))
            for n in ('inputs.json','manifest.json'):
                if (directory/n).read_bytes() not in (blobs['old-'+n],blobs['new-'+n]):raise BudgetError()
            for n,sha in journal['unchanged'].items():
                if digest((directory/n).read_bytes())!=sha:raise BudgetError()
        else:
            manifest,state=_verify(directory);old,rows,variants,_=_inputs(directory)
            guard=initialize_secret_protection(old.openrouter)
            guard(dict(config=old.model_dump(mode='json'),manifest=manifest,state=state,rows=rows,variants=variants))
            if 'authorization-renewal.json' in manifest['files'] or not recovered_failure_keys(directory,manifest,state):raise BudgetError()
            p=old.openrouter.controlled_benchmark
            if not p or old.preparation_only or old.benchmark_profile!='four_model_50' or len(state['entries'])>50:raise BudgetError()
            if load_records(old)[0]!=rows or resolve_prompts(old)!=variants or request_hashes(old.openrouter,rows,variants)!=p.request_sha256:raise BudgetError()
            attestation=dict(source='Explicit user authorization: FINISH GEMINI 4 ARGON NOW',operator_approved=True,independently_verified=False,
                model=MODEL,expires_at=expires_at.isoformat(),credential_sha256=old.openrouter.provider_spending_protection.credential_sha256,
                selection_sha256=p.selection_sha256,prompt_sha256=variants[0]['prompt_sha256'],provider_endpoint=old.openrouter.model_policies[MODEL].endpoint,
                maximum_record_position=50,provider_limit_usd='15',cumulative_key_usage_stop_usd='12',replay_authorized=False)
            settings=old.openrouter.model_copy(update={'controlled_benchmark':p.model_copy(update={'expires_at':expires_at,'approval_sha256':digest(canonical(attestation))})})
            if settings.readiness_errors([MODEL]):raise BudgetError()
            new=old.model_copy(update={'openrouter':settings})
            ledger=BudgetLedger(old.openrouter);ledger.verify()
            with ledger.transaction() as db:charges=db.execute('SELECT request_id,reserved,actual,status FROM charges ORDER BY request_id').fetchall()
            snapshot=authenticated_metadata('key',guard.credential(),guard);usage=smoke_key_usage(snapshot)
            if abs(usage-p.baseline_key_usage-sum((amount(r[2]) for r in charges),Decimal(0)))>Decimal('.000000001'):raise BudgetError()
            inputs=json.loads((directory/'inputs.json').read_bytes());inputs['config']=new.model_dump(mode='json');new_inputs=encoded(inputs)
            receipt=dict(operator_confirmed=True,experiment_id=state['experiment_id'],attestation=attestation,model=MODEL,maximum_record_position=50,
                after_attempts=len(state['entries']),old_expiry=p.expires_at.isoformat(),new_expiry=expires_at.isoformat(),
                old_inputs_sha256=manifest['files']['inputs.json'],new_inputs_sha256=digest(new_inputs),old_code_hashes=manifest['code_hashes'],new_code_hashes=code_hashes(),
                charges_sha256=digest(canonical(charges)),old_policy_fingerprint=ledger.policy,new_policy_fingerprint=BudgetLedger(settings).policy)
            old_manifest=(directory/'manifest.json').read_bytes();renewal=encoded(seal(receipt))
            manifest['files']['authorization-renewal.json']=digest(renewal);manifest['files']['inputs.json']=digest(new_inputs);manifest['code_hashes']=code_hashes()
            blobs=dict(zip(names,[(directory/'inputs.json').read_bytes(),new_inputs,old_manifest,encoded(seal(manifest)),renewal]))
            unchanged={n:digest((directory/n).read_bytes()) for n in json.loads(old_manifest)['files'] if n!='inputs.json'}
            unchanged['checkpoint.json']=digest((directory/'checkpoint.json').read_bytes())
            journal=dict(new_code_hashes=code_hashes(),stage_files={n:digest(b) for n,b in blobs.items()},unchanged=unchanged)
            stage.mkdir(exist_ok=True)
            for n,b in blobs.items():
                if (stage/n).exists() and (stage/n).read_bytes()!=b:raise BudgetError()
                durable_write(stage/n,b,guard)
            durable_write(stage/'journal.json',encoded(seal(journal)),guard)
        def persist():
            durable_write(directory/'authorization-renewal.json',blobs['authorization-renewal.json'],guard)
            durable_write(directory/'inputs.json',blobs['new-inputs.json'],guard)
            durable_write(directory/'manifest.json',blobs['new-manifest.json'],guard)
        try:BudgetLedger(new.openrouter).verify()
        except BudgetError:BudgetLedger(old.openrouter).renew_authorization(new.openrouter,persist,operator_confirmed=True,expected_charges_sha256=receipt['charges_sha256'])
        else:
            if any((directory/n).read_bytes()!=blobs['new-'+n] for n in ('inputs.json','manifest.json')):raise BudgetError()
        m,s=_verify(directory);recovered_failure_keys(directory,m,s)
        return dict(status='renewed',model=MODEL,expires_at=expires_at.isoformat(),preserved_attempts=len(s['entries']),new_inference_calls=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--expires-at',required=True);p.add_argument('--operator-confirmed',required=True,action='store_true');a=p.parse_args()
    try:result=renew_run(a.run,datetime.fromisoformat(a.expires_at),operator_confirmed=a.operator_confirmed)
    except Exception:p.exit(1,'Authorization renewal blocked; preserve ledger and staging. No inference attempted.\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
