"""Explicitly authorized, one-shot two-model pilot; never runs from preparation."""
import argparse
import json
from pathlib import Path
from krugradeai.evaluation_config import load_config,load_records
from krugradeai.evaluation_runner import run,resolve_prompts,writer_lock
from krugradeai.training import write_json,checked


def execute(path,*,authorized=False):
    if not authorized:raise ValueError('Explicit authorization to send these student records to OpenRouter is required')
    path=Path(path).resolve();plan=json.loads(path.read_text(encoding='utf8'))
    configs=[load_config(path.parent/name) for name in plan['evaluation_configs']]
    if len(configs)!=2:raise ValueError('Pilot requires exactly two models')
    loaded=[load_records(c) for c in configs]
    if any(len(rows)!=5 for rows,_ in loaded) or loaded[0][0]!=loaded[1][0]:raise ValueError('Exactly the same five records are required')
    if any(meta['split_sha256']!=plan['split_sha256'] for _,meta in loaded):raise ValueError('Prepared cohort changed')
    prompts=[resolve_prompts(c) for c in configs]
    if any(len(p)!=2 for p in prompts) or [(p['prompt_sha256'],p['adapter']) for p in prompts[0]]!=[(p['prompt_sha256'],p['adapter']) for p in prompts[1]]:
        raise ValueError('Prepared prompt pair differs')
    if [c.model for c in configs]!=plan['models']:raise ValueError('Requested model list changed')
    for c in configs:
        if c.provider!='openrouter' or c.split!='development' or c.max_calls!=10 or c.experiment_type!='prompt_comparison':raise ValueError('Unsafe pilot configuration')
        if c.openrouter.max_calls!=20 or c.openrouter.max_cost_usd>0.20:raise ValueError('Pilot budget invalid')
    if configs[0].openrouter.budget_directory!=configs[1].openrouter.budget_directory:raise ValueError('Models must share one spending ledger')
    budget=Path(configs[0].openrouter.budget_directory);budget.mkdir(parents=True,exist_ok=True)
    output=(path.parent/plan['output_directory']).resolve();output.mkdir(parents=True,exist_ok=True)
    with writer_lock(output):
        marker=output/'pilot-started.json'
        if marker.exists():raise ValueError('Pilot already attempted; no automatic replay')
        # Check enforcement before reading student text into any network payload.
        from krugradeai.openrouter_provider import private_key,request_json,decimal,BudgetError
        for c in configs:
            info=request_json('GET','/key',key=private_key(c.openrouter.key_file)).get('data',{})
            try:valid=0<decimal(info['limit_remaining'])<=c.openrouter.max_cost_usd and decimal(info['limit'])<=c.openrouter.max_cost_usd and 'limit_reset' in info and info['limit_reset'] is None
            except (ValueError,KeyError,TypeError):valid=False
            if not valid:raise BudgetError('Reliable server key cap is unavailable; real-data pilot not started')
        write_json(marker,dict(authorization='Explicit --authorize-external-data',models=plan['models'],max_calls=20,max_cost_usd='0.20'))
        results=[]
        for c in configs:
            result=run(c,live=True,authorize_external_data=True);results.append(result)
            current=checked(budget/'budget.json')['entries'] if (budget/'budget.json').exists() else []
            write_json(output/'pilot-results.json',{'runs':results,'real_data_transmission':'attempted_or_uncertain' if current else 'not_attempted'})
            if result['status']!='completed':break
        state=checked(budget/'budget.json') if (budget/'budget.json').exists() else {'entries':[]}
        summary=dict(status='completed' if len(results)==2 and all(r['status']=='completed' for r in results) else 'stopped',
            runs=results,grading_attempts=len(state['entries']),max_grading_calls=20,spending_ceiling_usd='0.20',
            real_data_transmission='attempted_or_uncertain' if state['entries'] else 'not_attempted',
            actual_cost_usd=str(sum((decimal(e['cost_usd']) for e in state['entries']),decimal(0))) if all(e.get('cost_usd') is not None for e in state['entries']) else None,
            company_mode='TEXT-MODE ADAPTED',production_equivalent=False)
        write_json(output/'pilot-results.json',summary)
        return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    parser.add_argument('--authorize-external-data',action='store_true');parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    try:
        if not args.live:raise ValueError('--live is required; preparation never implies authorization')
        result=execute(args.config,authorized=args.authorize_external_data)
        print(json.dumps(result,indent=2));return 0 if result['status']=='completed' else 1
    except Exception as error:
        print(json.dumps(dict(status='blocked',category=getattr(error,'stage',type(error).__name__),
            action='Check authorization, prepared hashes and a non-resetting OpenRouter key cap <= $0.20. No automatic retries.')))
        return 1


if __name__=='__main__':raise SystemExit(main())
