"""Explicit Model 2 activation in a separate continuation, preserving Model 1 files."""
import argparse
import json
from datetime import datetime,timezone
from decimal import Decimal
from pathlib import Path
from krugradeai.training import checked,seal
from krugradeai.training_data import canonical,digest
from krugradeai.evaluation_config import EvaluationConfig,load_records
from krugradeai.evaluation_migration import encoded,durable_write,request_hashes
from krugradeai.openrouter_budget import BudgetLedger,BudgetError,amount
from krugradeai.openrouter_evaluation import initialize_secret_protection,authenticated_metadata,smoke_key_usage

MODEL='anthropic/claude-fable-5.1'


def activate_model2(parent,directory,expires_at,*,operator_confirmed=False):
    from krugradeai.evaluation_runner import _verify,_inputs,writer_lock,code_hashes,recovered_failure_keys,resolve_prompts
    parent=Path(parent).resolve();directory=Path(directory).resolve()
    if not operator_confirmed or not expires_at.tzinfo or expires_at<=datetime.now(timezone.utc):raise BudgetError()
    if directory==parent or directory.is_relative_to(parent) or parent.is_relative_to(directory):raise BudgetError()
    with writer_lock(parent):
        pm,ps=_verify(parent);old,rows,variants,_=_inputs(parent)
        guard=initialize_secret_protection(old.openrouter)
        guard(dict(manifest=pm,state=ps,config=old.model_dump(mode='json'),rows=rows,variants=variants))
        if len(ps['entries'])!=50 or any(e['requested_model']!='google/gemini-4-argon' for e in ps['entries']):raise BudgetError()
        recovered_failure_keys(parent,pm,ps)
        if load_records(old)[0]!=rows or resolve_prompts(old)!=variants:raise BudgetError()
        p=old.openrouter.controlled_benchmark
        if not p or old.preparation_only or old.benchmark_profile!='four_model_50':raise BudgetError()
        if request_hashes(old.openrouter,rows,variants)!=p.request_sha256:raise BudgetError()
        evidence=dict(source='Submitted user request: RUN MODEL 2 CLAUDE FABLE 5.1',operator_approved=True,independently_verified=False,
            model=MODEL,expires_at=expires_at.isoformat(),credential_sha256=old.openrouter.provider_spending_protection.credential_sha256,
            selection_sha256=p.selection_sha256,prompt_sha256=variants[1]['prompt_sha256'],provider_endpoint='anthropic',
            retention_accepted=p.retention_accepted[MODEL],byok_excluded_by_operator=p.byok_excluded_by_operator[MODEL],
            maximum_primary_attempts=50,provider_limit_usd='15',cumulative_key_usage_stop_usd='12',replay_authorized=False)
        settings=old.openrouter.model_copy(update={'controlled_benchmark':p.model_copy(update={'expires_at':expires_at,'approval_sha256':digest(canonical(evidence))})})
        if settings.readiness_errors([MODEL]):raise BudgetError()
        new=old.model_copy(update={'openrouter':settings})
        stage=directory/'model2-activation-stage'
        if (stage/'journal.json').exists():
            journal=checked(stage/'journal.json')
            if journal['new_code_hashes']!=code_hashes():raise BudgetError()
            blobs={n:(stage/n).read_bytes() for n in journal['stage_files']}
            if {n:digest(b) for n,b in blobs.items()}!=journal['stage_files']:raise BudgetError()
            receipt=json.loads(blobs['model2-activation.json'])
            if receipt['attestation']!=evidence or receipt['parent_checkpoint_sha256']!=digest((parent/'checkpoint.json').read_bytes()) or receipt['parent_manifest_sha256']!=digest((parent/'manifest.json').read_bytes()):raise BudgetError()
            for b in blobs.values():guard(b.decode());guard(json.loads(b))
            for n in ('inputs.json','manifest.json'):
                if (directory/n).read_bytes() not in (blobs['old-'+n],blobs['new-'+n]):raise BudgetError()
            for n,sha in journal['unchanged'].items():
                if digest((directory/n).read_bytes())!=sha:raise BudgetError()
        else:
            if directory.exists():raise BudgetError()
            ledger=BudgetLedger(old.openrouter);ledger.verify()
            with ledger.transaction() as db:charges=db.execute('SELECT request_id,reserved,actual,status FROM charges ORDER BY request_id').fetchall()
            snapshot=authenticated_metadata('key',guard.credential(),guard);usage=smoke_key_usage(snapshot)
            if abs(usage-p.baseline_key_usage-sum((amount(r[2]) for r in charges),Decimal(0)))>Decimal('.000000001'):raise BudgetError()
            names=set(pm['files'])|{'checkpoint.json','results.json','outcomes.json','provider-call-ledger.json'}
            names.update(e['response_evidence']['file'] for e in ps['entries'] if e.get('response_evidence'))
            source={}
            for n in names:
                target=(parent/n).resolve()
                if not target.is_relative_to(parent):raise BudgetError()
                source[n]=target.read_bytes();guard(source[n].decode());guard(json.loads(source[n]))
            inputs=json.loads(source['inputs.json']);inputs['config']=new.model_dump(mode='json');new_inputs=encoded(inputs)
            receipt=dict(operator_confirmed=True,experiment_id=ps['experiment_id'],attestation=evidence,model=MODEL,after_attempts=50,
                parent_run=str(parent),parent_checkpoint_sha256=digest(source['checkpoint.json']),parent_manifest_sha256=digest((parent/'manifest.json').read_bytes()),
                model1_entries_sha256=digest(canonical(ps['entries'])),model1_outcomes_sha256=digest(canonical(ps['outcomes'])),
                old_inputs_sha256=pm['files']['inputs.json'],new_inputs_sha256=digest(new_inputs),old_code_hashes=pm['code_hashes'],new_code_hashes=code_hashes(),
                charges_sha256=digest(canonical(charges)),old_policy_fingerprint=ledger.policy,new_policy_fingerprint=BudgetLedger(settings).policy)
            manifest=json.loads(canonical(pm));activation=encoded(seal(receipt))
            manifest['files']['model2-activation.json']=digest(activation);manifest['files']['inputs.json']=digest(new_inputs);manifest['code_hashes']=code_hashes()
            blobs={'old-inputs.json':source['inputs.json'],'new-inputs.json':new_inputs,'old-manifest.json':(parent/'manifest.json').read_bytes(),'new-manifest.json':encoded(seal(manifest)),'model2-activation.json':activation}
            directory.mkdir(parents=True)
            for n,b in source.items():durable_write(directory/n,b,guard)
            durable_write(directory/'manifest.json',blobs['old-manifest.json'],guard)
            stage.mkdir()
            for n,b in blobs.items():durable_write(stage/n,b,guard)
            journal=dict(new_code_hashes=code_hashes(),stage_files={n:digest(b) for n,b in blobs.items()},unchanged={n:digest(b) for n,b in source.items() if n!='inputs.json'})
            durable_write(stage/'journal.json',encoded(seal(journal)),guard)
        with writer_lock(directory):
            def persist():
                durable_write(directory/'model2-activation.json',blobs['model2-activation.json'],guard)
                durable_write(directory/'inputs.json',blobs['new-inputs.json'],guard)
                durable_write(directory/'manifest.json',blobs['new-manifest.json'],guard)
            try:BudgetLedger(settings).verify()
            except BudgetError:BudgetLedger(old.openrouter).renew_authorization(settings,persist,operator_confirmed=True,expected_charges_sha256=receipt['charges_sha256'],model=MODEL)
            else:
                if any((directory/n).read_bytes()!=blobs['new-'+n] for n in ('inputs.json','manifest.json')):raise BudgetError()
            m,s=_verify(directory);recovered_failure_keys(directory,m,s)
        return dict(status='activated',model=MODEL,expires_at=expires_at.isoformat(),preserved_model1_attempts=50,model2_attempts=0,new_inference_calls=0,run_directory=str(directory))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True);p.add_argument('--run',required=True);p.add_argument('--expires-at',required=True);p.add_argument('--operator-confirmed',required=True,action='store_true');a=p.parse_args()
    try:result=activate_model2(a.parent,a.run,datetime.fromisoformat(a.expires_at),operator_confirmed=a.operator_confirmed)
    except Exception:p.exit(1,'Model 2 activation blocked; preserve ledger and staging. No inference attempted.\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
