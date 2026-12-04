"""Recover the saved paid second response; GET metadata only, never inference."""
import argparse
import json
import hashlib
from decimal import Decimal
from pathlib import Path
from krugradeai.training import checked,seal
from krugradeai.training_data import canonical,digest
from krugradeai.evaluation_migration import encoded,durable_write,request_hashes
from krugradeai.evaluation_config import load_records
from krugradeai.evaluation_adapters import build_request,normalize_output
from krugradeai.openrouter_budget import BudgetLedger,BudgetError,amount
from krugradeai.openrouter_evaluation import (initialize_secret_protection,generation_metadata,
    authenticated_metadata,smoke_key_usage,verify_generation_response,inline_generation_metadata,EvaluationOpenRouterProvider,OpenRouterResponseError)

MODEL='google/gemini-4-argon'


def recover_saved(directory,*,operator_confirmed=False,position=2):
    if not operator_confirmed or type(position) is not int or not 2<=position<=100:raise BudgetError()
    receipt_name='response-recovery.json' if position==2 else 'response-recovery-'+str(position)+'.json'
    from krugradeai.evaluation_runner import _verify,_inputs,writer_lock,code_hashes,recovered_failure_keys,resolve_prompts,_report
    directory=Path(directory).resolve()
    with writer_lock(directory):
        manifest,state=_verify(directory);config,rows,variants,dataset=_inputs(directory)
        model=MODEL if position<=50 else 'anthropic/claude-fable-5.1'
        model_index=(position-1)//50;record_index=(position-1)%50
        if model_index==1 and ('model2-activation.json' not in manifest['files'] or checked(directory/'model2-activation.json')['model']!=model):raise BudgetError()
        guard=initialize_secret_protection(config.openrouter)
        guard(dict(manifest=manifest,state=state,config=config.model_dump(mode='json'),rows=rows,variants=variants,dataset=dataset))
        backup=directory/('response-recovery-originals' if position==2 else 'response-recovery-'+str(position)+'-originals')
        if (directory/receipt_name).exists():
            receipt=checked(directory/receipt_name)
            if receipt['new_code_hashes']!=code_hashes():raise BudgetError()
            try:BudgetLedger(config.openrouter).verify()
            except BudgetError:
                state=checked(backup/'checkpoint.json');manifest=checked(backup/'manifest.json')
                if digest((backup/'checkpoint.json').read_bytes())!=receipt['original_checkpoint_sha256']:raise BudgetError()
                if digest((backup/'manifest.json').read_bytes())!=receipt['original_manifest_sha256']:raise BudgetError()
            else:
                if receipt_name not in manifest['files']:raise BudgetError()
                recovered_failure_keys(directory,manifest,state)
                return dict(status='already_recovered',new_inference_calls=0)
        if len(state['entries'])!=position or not recovered_failure_keys(directory,manifest,state):raise BudgetError()
        if config.benchmark_profile!='four_model_50' or not config.openrouter.controlled_benchmark:raise BudgetError()
        if load_records(config)[0]!=rows or resolve_prompts(config)!=variants:raise BudgetError()
        entry=state['entries'][position-1];row=rows[record_index];variant=variants[model_index]
        if entry['requested_model']!=model or entry['status']!='failed' or entry['record_id']!=row['id']:raise BudgetError()
        if entry['request_sha256']!=digest(build_request(variant['adapter'],variant['text'],row)):raise BudgetError()
        evidence=entry.get('response_evidence') or {};path=(directory/evidence.get('file','')).resolve()
        if not path.is_relative_to(directory) or not path.name.startswith('response-'):raise BudgetError()
        saved=path.read_bytes()
        if digest(saved)!=evidence.get('sha256'):raise BudgetError()
        response=json.loads(saved);guard(response)
        if response.get('id')!=entry.get('request_id'):raise BudgetError()
        expected=request_hashes(config.openrouter,rows,variants)[model][record_index]
        if evidence.get('request_body_sha256')!=expected:raise BudgetError()
        rid=hashlib.sha256(model.encode()).hexdigest()+':'+expected
        metadata=inline_generation_metadata(model,response)
        if metadata is None:metadata=generation_metadata(response['id'],guard.credential(),guard)
        guard(metadata)
        resolved=verify_generation_response(model,config.openrouter.model_policies[model],response,metadata)
        usage=response['usage'];cost=amount(usage.get('cost'))
        if cost!=amount(entry['cost_usd']):raise BudgetError()
        counts=[usage.get(k) for k in ('prompt_tokens','completion_tokens','total_tokens')]
        if not all(type(v) is int and v>=0 for v in counts) or counts[2]!=counts[0]+counts[1] or counts[1]>config.openrouter.max_tokens:raise BudgetError()
        reasoning=metadata.get('native_tokens_reasoning')
        if reasoning is not None and (type(reasoning) is not int or not 0<=reasoning<=counts[1]):raise BudgetError()
        price=config.openrouter.model_pricing[model]
        if cost>(counts[0]*price.input_usd_per_million+counts[1]*price.output_usd_per_million)/1000000+Decimal('.000000001'):raise BudgetError()
        provider=EvaluationOpenRouterProvider(model=model,settings=config.openrouter,reasoning_effort='high');provider._secret_guard=guard
        raw=None
        try:
            raw=provider.validate_content(response)
            outcome=normalize_output(variant['adapter'],raw,row)
            if metadata.get('finish_reason')!='stop':raise OpenRouterResponseError('incomplete_output')
        except (OpenRouterResponseError,ValueError,TypeError,KeyError):
            outcome=dict(status='invalid',score=None,failure_category='recovered_invalid_grading_output');raw=None
        guard(outcome)
        snapshot=authenticated_metadata('key',guard.credential(),guard);observed=smoke_key_usage(snapshot)
        original_checkpoint=(backup/'checkpoint.json').read_bytes() if (backup/'checkpoint.json').exists() else (directory/'checkpoint.json').read_bytes()
        original_manifest=(backup/'manifest.json').read_bytes() if (backup/'manifest.json').exists() else (directory/'manifest.json').read_bytes()
        receipt=dict(operator_confirmed=True,source='User-authorized saved-response recovery for '+model,experiment_id=state['experiment_id'],
            disposition='accepted_prediction' if raw is not None else 'charged_failed',entry_key=entry['key'],
            generation_id=entry['request_id'],actual_cost_usd=str(cost),response_evidence=evidence,
            old_inputs_sha256=manifest['files']['inputs.json'],new_inputs_sha256=manifest['files']['inputs.json'],
            old_code_hashes=manifest['code_hashes'],new_code_hashes=code_hashes(),activation_sha256=manifest['files']['activation.json'],
            original_checkpoint_sha256=digest(original_checkpoint),original_manifest_sha256=digest(original_manifest),
            continuation_model=model,maximum_record_position=50,authorization_expiry=config.openrouter.controlled_benchmark.expires_at.isoformat(),
            expiry_extended=False,credential_sha256=config.openrouter.provider_spending_protection.credential_sha256,
            generation_metadata=metadata,observed_key_usage=str(observed),original_failure_category=entry.get('failure_category'))
        backup.mkdir(exist_ok=True)
        for name in ('checkpoint.json','manifest.json','results.json','outcomes.json','provider-call-ledger.json'):
            target=backup/name
            if not target.exists():durable_write(target,(directory/name).read_bytes(),guard)
        entry.update(accounting_reconciled=True,original_failure_category=entry.get('failure_category'),
            recovery_status=receipt['disposition'],effective_model=resolved,identity_status='VERIFIED',
            original_failure_categories=entry.get('failure_categories',[]),failure_categories=[])
        entry['usage'].update(reasoning_tokens=reasoning,service_tier='default',resolved_model=resolved,key_usage_after=str(observed),key_limit_remaining=str(snapshot['limit_remaining']))
        if raw is not None:
            entry.update(status='completed',response=raw,response_sha256=digest(raw));entry.pop('failure_category',None);entry.pop('error_type',None)
        else:entry.update(status='failed',failure_category='recovered_invalid_grading_output')
        state['outcomes'][entry['key']]=dict(variant=variant['name'],record_id=row['id'],**outcome)
        state['stop_reason']='saved_response_reconciled_model'+str(model_index+1)+'_only'
        def persist():
            durable_write(directory/receipt_name,encoded(seal(receipt)),guard)
            durable_write(directory/'checkpoint.json',encoded(seal(state)),guard)
            manifest['files'][receipt_name]=digest((directory/receipt_name).read_bytes())
            manifest['code_hashes']=code_hashes();durable_write(directory/'manifest.json',encoded(seal(manifest)),guard)
        ledger=BudgetLedger(config.openrouter);ledger.recover_charge(rid,cost,observed,persist,operator_confirmed=True);ledger.verify()
        report=_report(directory,manifest,state)
        durable_write(directory/'results.json',encoded(report),guard)
        durable_write(directory/'outcomes.json',encoded(seal({'outcomes':list(state['outcomes'].values())})),guard)
        durable_write(directory/'provider-call-ledger.json',encoded(seal({'entries':state['entries']})),guard)
        return dict(status=receipt['disposition'],prediction_accepted=outcome['status']=='direct',score=outcome.get('score'),
            cost_usd=str(cost),next_record_position=record_index+2,continuation_model=model,new_inference_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    parser.add_argument('--position',type=int,default=2);parser.add_argument('--operator-confirmed',required=True,action='store_true');args=parser.parse_args()
    try:result=recover_saved(args.run,operator_confirmed=args.operator_confirmed,position=args.position)
    except Exception:parser.exit(1,'Saved-response recovery blocked; preserve reservation. No inference attempted.\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
