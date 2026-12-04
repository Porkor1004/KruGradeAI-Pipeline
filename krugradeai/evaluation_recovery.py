"""Explicit charged-failure recovery. Read-only HTTP only; never inference/replay."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from krugradeai.openrouter_budget import BudgetLedger,BudgetError,amount
from krugradeai.openrouter_evaluation import (initialize_secret_protection,authenticated_metadata,
    verify_model_identity,smoke_key_usage,EvaluationOpenRouterProvider,OpenRouterEvaluationError)
from krugradeai.training import checked,seal,write_json
from krugradeai.training_data import digest,canonical


def recover_unavailable(directory,*,operator_confirmed=False,dry_run=False):
    if not operator_confirmed:raise BudgetError()
    from krugradeai.evaluation_runner import (_verify,_inputs,writer_lock,code_hashes,
        recovered_failure_keys,_report,resolve_prompts)
    from krugradeai.evaluation_config import load_records
    from krugradeai.evaluation_adapters import build_request
    directory=Path(directory).resolve()
    with writer_lock(directory):
        manifest,state=_verify(directory);config,rows,variants,dataset=_inputs(directory)
        guard=initialize_secret_protection(config.openrouter)
        guard(dict(manifest=manifest,state=state,config=config.model_dump(mode='json'),rows=rows,variants=variants,dataset=dataset))
        prior_receipt=None
        if recovered_failure_keys(directory,manifest,state):
            prior_receipt=checked(directory/'recovery.json')
            try:BudgetLedger(config.openrouter).verify()
            except BudgetError:pass  # Interrupted recovery must repeat all evidence checks.
            else:return dict(status='already_reconciled',new_inference_calls=0)
        if config.benchmark_profile!='four_model_50' or not config.openrouter.controlled_smoke or len(state['entries'])!=1:
            raise BudgetError()
        if load_records(config)[0]!=rows:raise BudgetError()
        if resolve_prompts(config)!=variants:raise BudgetError()
        entry=state['entries'][0];variant=variants[0];row=rows[0]
        if entry['status']!='failed' or entry.get('response') or entry.get('response_evidence'):raise BudgetError()
        request=build_request(variant['adapter'],variant['text'],row)
        if entry['key']!=digest(canonical([variant['name'],row['id']])) or entry['request_sha256']!=digest(request):raise BudgetError()
        if entry['requested_model']!=config.openrouter.controlled_smoke.model:raise BudgetError()
        provider=EvaluationOpenRouterProvider(model=entry['requested_model'],settings=config.openrouter,reasoning_effort='high')
        provider.system_prompt=variant['text'];body=provider.payload(request)
        body['provider']['max_price']={'prompt':4.0,'completion':20.0,'request':0}
        body_hash=digest(json.dumps(body,sort_keys=True,ensure_ascii=False))
        if body_hash!=config.openrouter.controlled_smoke.request_sha256[0]:raise BudgetError()
        if list(directory.glob('response-*.json')):raise BudgetError()
        generation=authenticated_metadata('generation?id='+quote(entry['request_id'],safe=''),guard.credential(),guard)
        resolved=verify_model_identity(entry['requested_model'],generation.get('model'))
        usage=entry['usage'];cost=amount(entry['cost_usd'])
        if (generation.get('id')!=entry['request_id'] or generation.get('provider_name')!='Google AI Studio'
            or generation.get('service_tier')!='default' or generation.get('is_byok') is not False
            or amount(generation.get('total_cost'))!=cost
            or generation.get('native_tokens_prompt')!=usage['prompt_tokens']
            or generation.get('native_tokens_completion')!=usage['completion_tokens']
            or usage['total_tokens']!=usage['prompt_tokens']+usage['completion_tokens']):raise BudgetError()
        try:
            authenticated_metadata('generation/content?id='+quote(entry['request_id'],safe=''),guard.credential(),guard)
        except OpenRouterEvaluationError as error:
            if error.stage!='metadata_http_404':raise
        else:raise ValueError('Stored content exists; use validated-prediction recovery instead')
        key_snapshot=authenticated_metadata('key',guard.credential(),guard);observed=smoke_key_usage(key_snapshot)
        rid=hashlib.sha256(entry['requested_model'].encode()).hexdigest()+':'+body_hash
        ledger=BudgetLedger(config.openrouter)
        receipt=dict(operator_confirmed=True,disposition='charged_failed_response_unavailable',
            experiment_id=state['experiment_id'],entry_key=entry['key'],generation_id=entry['request_id'],
            actual_cost_usd=str(cost),inputs_sha256=manifest['files']['inputs.json'],new_code_hashes=code_hashes(),
            original_manifest_sha256=digest((directory/'manifest.json').read_bytes()),
            original_checkpoint_sha256=digest((directory/'checkpoint.json').read_bytes()),
            requested_model=entry['requested_model'],resolved_model=resolved,
            generation_metadata={k:generation.get(k) for k in ('id','model','provider_name','service_tier','is_byok','total_cost','native_tokens_prompt','native_tokens_completion','native_tokens_reasoning','finish_reason')},
            observed_key_usage=str(observed),content_retrieval_http_status=404,original_failure_category=entry.get('original_failure_category',entry.get('failure_category')))
        if prior_receipt:
            for field in ('original_manifest_sha256','original_checkpoint_sha256'):receipt[field]=prior_receipt[field]
        guard(receipt)
        if dry_run:
            # Validate all financial preconditions without changing either ledger or files.
            class DryRunComplete(Exception):pass
            reached=[]
            def validated():reached.append(True);raise DryRunComplete()
            try:ledger.recover_charge(rid,cost,observed,validated,operator_confirmed=True)
            except BudgetError:
                if not reached:raise
            return dict(status='verified_charged_failure',cost_usd=str(cost),prediction_recoverable=False,next_record_position=2,new_inference_calls=0)
        backup=directory/'recovery-originals';backup.mkdir(exist_ok=True)
        for name in ('manifest.json','checkpoint.json','inputs.json','outcomes.json','results.json','provider-call-ledger.json','invocations.jsonl'):
            source=directory/name;target=backup/name
            if not target.exists():
                text=source.read_text(encoding='utf-8');guard(text)
                if name.endswith('.jsonl'):
                    for line in text.splitlines():guard(json.loads(line))
                else:guard(json.loads(text))
                with target.open('x',encoding='utf-8',newline='') as stream:stream.write(text);stream.flush();__import__('os').fsync(stream.fileno())
        entry.update(accounting_reconciled=True,recovery_status='charged_failed_response_unavailable',
            effective_model=resolved,identity_status='VERIFIED',original_failure_category=entry.get('original_failure_category',entry.get('failure_category')),
            failure_category='response_unavailable_after_charged_attempt')
        state['outcomes'][entry['key']]['failure_category']='response_unavailable_after_charged_attempt'
        state['stop_reason']='charged_failure_reconciled'
        def persist():
            guard(state);guard(receipt)
            write_json(directory/'recovery.json',seal(receipt))
            write_json(directory/'checkpoint.json',seal(state))
            manifest['files']['recovery.json']=digest((directory/'recovery.json').read_bytes())
            manifest['code_hashes']=code_hashes();guard(manifest)
            write_json(directory/'manifest.json',seal(manifest))
        ledger.recover_charge(rid,cost,observed,persist,operator_confirmed=True)
        ledger.verify()
        report=_report(directory,manifest,state);guard(report)
        write_json(directory/'results.json',report)
        write_json(directory/'outcomes.json',seal({'outcomes':list(state['outcomes'].values())}))
        write_json(directory/'provider-call-ledger.json',seal({'entries':state['entries']}))
        return dict(status='charged_failure_reconciled',cost_usd=str(cost),next_record_position=2,new_inference_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True);parser.add_argument('--operator-confirmed',action='store_true',required=True)
    parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
    try:print(json.dumps(recover_unavailable(args.run,operator_confirmed=args.operator_confirmed,dry_run=args.dry_run)))
    except Exception:parser.exit(1,'Recovery blocked; artifacts and accounting require review. No inference was attempted.\n')


if __name__=='__main__':main()
