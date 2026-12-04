"""Stable Goal 1 command: python -m krugradeai train."""
import argparse
import json
from krugradeai.training_config import load_training_config
from krugradeai.training_data import load_dataset


def main(argv=None):
    parser=argparse.ArgumentParser(prog='python -m krugradeai')
    commands=parser.add_subparsers(dest='command',required=True)
    evaluate=commands.add_parser('evaluate',help='Evaluate fixed prompts on Development or Validation')
    evaluate.add_argument('--config')
    evaluate.add_argument('--resume')
    evaluate.add_argument('--inspect')
    evaluate.add_argument('--live',action='store_true')
    evaluate.add_argument('--authorize-external-data',action='store_true',help='Explicitly authorize sending selected records to an external API')
    evaluate.add_argument('--validate-only',action='store_true')
    evaluate.add_argument('--only-model',help='Execute only this existing model variant; preserve all other checkpoints')
    evaluate.add_argument('--stop-after-records',type=int,help='Pause at this record index (first model only in model-major order); resume preserves the full config')
    train=commands.add_parser('train',help='Optimize a reusable system prompt')
    train.add_argument('--dataset')
    train.add_argument('--config',help='JSON config; relative paths resolve beside this file')
    train.add_argument('--resume',help='Resume an interrupted run directory')
    train.add_argument('--resume-best',nargs='?',const='latest',help='Continue selected release path or latest in output_root')
    train.add_argument('--live',action='store_true')
    train.add_argument('--validate-only',action='store_true')
    for command in (train,evaluate):
        command.add_argument('--model',help='One-run primary role model')
        command.add_argument('--provider',choices=['codex_cli','mock','schema_mock']+(['openrouter'] if command is evaluate else []))
        command.add_argument('--reasoning-effort',choices=['none','minimal','low','medium','high','xhigh','max'])
        command.add_argument('--timeout-seconds',type=float)
        command.add_argument('--show-model-config',action='store_true')
    for role in ('grader','reflector','refiner','evaluation'):
        train.add_argument('--'+role+'-model')
    inspect=commands.add_parser('inspect'); inspect.add_argument('run')
    rollback=commands.add_parser('rollback'); rollback.add_argument('run')
    args=parser.parse_args(argv)
    try:
        overrides={}
        if args.command in ('train','evaluate'):
            for key in ('provider','reasoning_effort','timeout_seconds'):
                if getattr(args,key) is not None:overrides[key]=getattr(args,key)
            models={}
            if args.model:models['grader' if args.command=='train' else 'evaluation_grader']=args.model
            if args.command=='train':
                for role in ('grader','reflector','refiner','evaluation'):
                    value=getattr(args,role+'_model')
                    if value:models['validation_grader' if role=='evaluation' else role]=value
            if models:overrides['models']=models
            if args.resume and overrides:raise ValueError('Resume preserves saved routes; overrides require a new run')
            if args.show_model_config:
                from krugradeai.model_configuration import resolve_route
                from krugradeai.evaluation_config import load_config
                config=load_training_config(args.config,overrides=overrides) if args.command=='train' else load_config(args.config,overrides=overrides)
                roles=('grader','reflector','refiner','validation_grader') if args.command=='train' else ('evaluation_grader',)
                print(json.dumps({r:resolve_route(config,r).model_dump(mode='json') for r in roles},indent=2))
                return 0
        if args.command=='evaluate':
            from krugradeai.evaluation_runner import run, inspect_evaluation
            from krugradeai.evaluation_config import load_config, load_records
            if args.inspect:
                result=inspect_evaluation(args.inspect)
            else:
                if not args.config and not args.resume:parser.error('evaluate requires --config or --resume')
                config=load_config(args.config,overrides=overrides) if args.config else None
                if args.validate_only:
                    if config is None:parser.error('--validate-only requires --config')
                    if config.provider=='openrouter':
                        from krugradeai.evaluation_runner import validate_evaluation
                        result=validate_evaluation(config)
                    else:rows,result=load_records(config)
                else:result=run(config,resume=args.resume,live=args.live,authorize_external_data=args.authorize_external_data,stop_after_records=args.stop_after_records,only_model=args.only_model)
        elif args.command=='train':
            if not args.dataset and not args.resume: parser.error('--dataset or --resume is required')
            config=load_training_config(args.config,overrides=overrides) if args.config or not args.resume else None
            if args.validate_only:
                if not args.dataset: parser.error('--validate-only requires --dataset')
                config=config or load_training_config(args.config)
                data=load_dataset(args.dataset,seed=config.seed,validation_fraction=config.validation_fraction,
                                  grouping_policy=config.grouping_policy,
                                  require_validation=config.missing_validation=='error')
                result={k:v for k,v in data.items() if k not in ('development','validation')}
                result.update(development_count=len(data['development']),validation_count=len(data['validation']))
            else:
                from krugradeai.training import train as execute
                result=execute(args.dataset,config if args.config or not args.resume else None,
                               resume=args.resume,resume_best=args.resume_best,live=args.live)
        else:
            from krugradeai.training import inspect_run, rollback
            result=inspect_run(args.run) if args.command=='inspect' else rollback(args.run)
        print(json.dumps(result,indent=2,ensure_ascii=False))
        if args.command=='evaluate':
            if result.get('status') in ('failed','interrupted','budget_exhausted'):return 1
            if result.get('status')=='completed_with_failures':return 2
        return 1 if result.get('status')=='failed' else 0
    except Exception as error:
        # Do not echo Pydantic input values or provider payloads containing answers/secrets.
        print(json.dumps({'status':'failed','error_type':type(error).__name__,
                          'action':'Inspect run status and documented input/configuration contract.'}))
        return 1


if __name__=='__main__':
    raise SystemExit(main())
