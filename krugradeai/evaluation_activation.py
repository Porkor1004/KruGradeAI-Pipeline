"""Explicit approval-only activation of the migrated benchmark. No inference."""
import argparse
import json
from pathlib import Path
from decimal import Decimal
from krugradeai.training import checked,seal
from krugradeai.training_data import canonical,digest
from krugradeai.evaluation_migration import durable_write,encoded,request_hashes
from krugradeai.evaluation_config import EvaluationConfig,load_records
from krugradeai.openrouter_budget import BudgetLedger,BudgetError,amount
from krugradeai.openrouter_evaluation import initialize_secret_protection,authenticated_metadata,smoke_key_usage,BENCHMARK_MODELS,bind_pricing_evidence


def activate_run(directory,attestation,*,operator_confirmed=False,pricing_evidence=None):
    if not operator_confirmed:raise BudgetError()
    from krugradeai.evaluation_runner import _verify,_inputs,writer_lock,code_hashes,recovered_failure_keys,resolve_prompts
    directory=Path(directory).resolve()
    with writer_lock(directory):
        stage=directory/'policy-activation'
        if (stage/'journal.json').exists():
            journal=checked(stage/'journal.json')
            if journal['new_code_hashes']!=code_hashes():raise BudgetError()
            blobs={n:(stage/n).read_bytes() for n in ('old-inputs.json','new-inputs.json','old-manifest.json','new-manifest.json','activation.json')}
            if {n:digest(b) for n,b in blobs.items()}!=journal['stage_files']:raise BudgetError()
            old=EvaluationConfig.model_validate(json.loads(blobs['old-inputs.json'])['config'])
            new=EvaluationConfig.model_validate(json.loads(blobs['new-inputs.json'])['config'])
            guard=initialize_secret_protection(old.openrouter)
            receipt=json.loads(blobs['activation.json'])
            if receipt['attestation']!=attestation or receipt.get('pricing_evidence')!=pricing_evidence:raise BudgetError()
            for b in blobs.values():guard(b.decode('utf8'));guard(json.loads(b))
            for name in ('inputs.json','manifest.json'):
                if (directory/name).read_bytes() not in (blobs['old-'+name],blobs['new-'+name]):raise BudgetError()
            for name in ('checkpoint.json','migration.json','recovery.json'):
                if digest((directory/name).read_bytes())!=journal['unchanged'][name]:raise BudgetError()
        else:
            manifest,state=_verify(directory);old,rows,variants,dataset=_inputs(directory)
            guard=initialize_secret_protection(old.openrouter)
            guard(dict(attestation=attestation,manifest=manifest,state=state,rows=rows,variants=variants,config=old.model_dump(mode='json')))
            policy=old.openrouter.controlled_benchmark
            if not old.preparation_only or not policy or 'migration.json' not in manifest['files']:raise BudgetError()
            if len(recovered_failure_keys(directory,manifest,state))!=1:raise BudgetError()
            if load_records(old)[0]!=rows or resolve_prompts(old)!=variants:raise BudgetError()
            if (attestation.get('operator_approved') is not True or attestation.get('independently_verified') is not False
                or attestation.get('credential_sha256')!=old.openrouter.provider_spending_protection.credential_sha256
                or attestation.get('selection_sha256')!=policy.selection_sha256
                or attestation.get('expires_at')!=policy.expires_at.isoformat()
                or attestation.get('maximum_primary_attempts')!=200 or attestation.get('provider_limit_usd')!='15'
                or attestation.get('cumulative_key_usage_stop_usd')!='12'
                or attestation.get('retention_accepted')!=policy.retention_accepted
                or attestation.get('provider_routes')!={m:p.endpoint for m,p in old.openrouter.model_policies.items()}
                or attestation.get('byok_excluded_by_operator')!={m:True for m in BENCHMARK_MODELS}):raise BudgetError()
            active=policy.model_copy(update={'byok_excluded_by_operator':attestation['byok_excluded_by_operator'],'approval_sha256':digest(canonical(attestation))})
            settings=old.openrouter.model_copy(update={'controlled_benchmark':active})
            if pricing_evidence is not None:settings=bind_pricing_evidence(settings,pricing_evidence)
            if settings.readiness_errors(list(BENCHMARK_MODELS)):raise BudgetError()
            if request_hashes(settings,rows,variants)!=active.request_sha256:raise BudgetError()
            new=old.model_copy(update={'openrouter':settings,'preparation_only':False})
            ledger=BudgetLedger(old.openrouter);ledger.verify()
            with ledger.transaction() as db:charges=db.execute('SELECT request_id,reserved,actual,status FROM charges ORDER BY request_id').fetchall()
            snapshot=authenticated_metadata('key',guard.credential(),guard);usage=smoke_key_usage(snapshot)
            if abs(usage-policy.baseline_key_usage-sum((amount(r[2]) for r in charges),Decimal(0)))>Decimal('.000000001'):raise BudgetError()
            inputs=json.loads((directory/'inputs.json').read_bytes());inputs['config']=new.model_dump(mode='json');new_inputs=encoded(inputs)
            receipt=dict(operator_confirmed=True,experiment_id=state['experiment_id'],attestation=attestation,pricing_evidence=pricing_evidence,
                old_inputs_sha256=manifest['files']['inputs.json'],new_inputs_sha256=digest(new_inputs),
                old_code_hashes=manifest['code_hashes'],new_code_hashes=code_hashes(),
                migration_sha256=manifest['files']['migration.json'],charges_sha256=digest(canonical(charges)),
                old_policy_fingerprint=ledger.policy,new_policy_fingerprint=BudgetLedger(settings).policy,
                observed_key_usage=str(usage),remaining_key_allowance=str(snapshot['limit_remaining']),expiry_extended=False)
            old_manifest=(directory/'manifest.json').read_bytes()
            activation=encoded(seal(receipt));manifest['files']['activation.json']=digest(activation)
            manifest['files']['inputs.json']=digest(new_inputs);manifest['code_hashes']=code_hashes()
            blobs={'old-inputs.json':(directory/'inputs.json').read_bytes(),'new-inputs.json':new_inputs,
                'old-manifest.json':old_manifest,'new-manifest.json':encoded(seal(manifest)),'activation.json':activation}
            journal=dict(new_code_hashes=code_hashes(),stage_files={n:digest(b) for n,b in blobs.items()},
                unchanged={n:digest((directory/n).read_bytes()) for n in ('checkpoint.json','migration.json','recovery.json')})
            stage.mkdir(exist_ok=True)
            for name,data in blobs.items():
                if (stage/name).exists() and (stage/name).read_bytes()!=data:raise BudgetError()
                durable_write(stage/name,data,guard)
            durable_write(stage/'journal.json',encoded(seal(journal)),guard)
        def persist():
            durable_write(directory/'activation.json',blobs['activation.json'],guard)
            durable_write(directory/'inputs.json',blobs['new-inputs.json'],guard)
            durable_write(directory/'manifest.json',blobs['new-manifest.json'],guard)
        try:BudgetLedger(new.openrouter).verify()
        except BudgetError:
            BudgetLedger(old.openrouter).activate_policy(new.openrouter,persist,operator_confirmed=True,
                expected_charges_sha256=receipt['charges_sha256'],pricing_evidence=pricing_evidence)
        else:
            if any((directory/n).read_bytes()!=blobs['new-'+n] for n in ('inputs.json','manifest.json')):raise BudgetError()
        m,s=_verify(directory)
        if len(recovered_failure_keys(directory,m,s))!=1:raise BudgetError()
        return dict(status='activated',new_inference_calls=0,preparation_only=False,expires_at=new.openrouter.controlled_benchmark.expires_at.isoformat())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    parser.add_argument('--pricing-evidence');parser.add_argument('--attestation',required=True);parser.add_argument('--operator-confirmed',action='store_true',required=True)
    args=parser.parse_args()
    try:result=activate_run(args.run,json.loads(Path(args.attestation).read_text()),operator_confirmed=args.operator_confirmed,pricing_evidence=json.loads(Path(args.pricing_evidence).read_text()) if args.pricing_evidence else None)
    except Exception:parser.exit(1,'Activation blocked; preserve ledger and staging. No inference attempted.\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
