"""Reusable training orchestration around the existing three-agent optimization loop."""
import json
import os
from decimal import Decimal
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from krugradeai.training_config import TrainingConfig
from krugradeai.training_data import canonical, digest, load_dataset, prepare_rows, typed, scope
from krugradeai.models import AdaptationRules, ReflectorOutput, GraderInput
from krugradeai.model_routing import ModelRoutingError
from krugradeai.grader import LLMGrader
from krugradeai.reflector import LLMReflector
from krugradeai.refiner import LLMRefiner
from krugradeai.optimization import OptimizationLoop
from krugradeai.optimization_models import ValidationConfig
from krugradeai.providers import LLMProvider
from krugradeai.prompts import GRADING_PROMPT
from krugradeai.system_prompt_export import SCOPE_POLICY, rule_lines, scope_key


def write_json(path, value):
    path=Path(path); temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',encoding='utf8',newline='\n') as stream:
        stream.write(canonical(value)+'\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def seal(value):
    return dict(value, sha256=digest(canonical(value)))


def checked(path):
    value=read_json(path); expected=value.pop('sha256')
    if digest(canonical(value))!=expected: raise ValueError('Artifact hash mismatch')
    return value


class Journal:
    """Write-ahead provider accounting; unknown outcomes can never be resent."""
    def __init__(self, directory, maximum, checkpoint=True):
        self.directory=directory; self.maximum=maximum; self.cursor=0
        self.path=directory/'call-checkpoint.json'; self.checkpoint=checkpoint
        self.entries=checked(self.path)['entries'] if self.path.exists() else []
        self.halted=False
    def save(self):
        write_json(self.path,seal({'entries':self.entries}))


class JournalProvider(LLMProvider):
    def __init__(self,provider,journal,role,model):
        self.provider,self.journal,self.role,self.model=provider,journal,role,model
    def generate(self,request):
        j=self.journal
        key=digest(canonical([self.role,self.model,request])); index=j.cursor; j.cursor+=1
        if j.halted: raise ModelRoutingError('Provider session stopped after a failed attempt')
        if index<len(j.entries):
            entry=j.entries[index]
            if entry['request_sha256']!=key: raise ModelRoutingError('Resume request/configuration mismatch')
            if entry['status']!='completed':
                j.halted=True
                raise ModelRoutingError('Failed or uncertain call cannot be retried on resume; inspect checkpoint')
            return entry['response']
        if len(j.entries)>=j.maximum:
            j.halted=True
            raise ModelRoutingError('Hard LLM call budget exhausted')
        entry=dict(index=index,role=self.role,requested_model=self.model,actual_model=None,effective_model=None,
                   identity_status='UNVERIFIED',request_sha256=key,status='started',provider=getattr(self.provider,'resolved_configuration',{}).get('provider','mock'),
                   resolved_configuration=getattr(self.provider,'resolved_configuration',{}),timestamp=datetime.now(timezone.utc).isoformat())
        j.entries.append(entry); j.save()
        try:
            response=self.provider.generate(request)
        except Exception as error:
            entry.update(status='failed',error_type=type(error).__name__,identity_status='FAILED',failure_category=getattr(error,'stage',type(error).__name__))
            j.save(); j.halted=True
            raise ModelRoutingError('Provider attempt failed; no retry') from error
        entry.update(status='completed',response=response,response_sha256=digest(response),
                     actual_model=getattr(self.provider,'effective_model',None),effective_model=getattr(self.provider,'effective_model',None))
        if entry['actual_model'] is not None: entry['identity_status']='VERIFIED'
        j.save()
        return response


def verify_run(directory, release=False):
    directory=Path(directory).resolve()
    manifest=checked(directory/'run-manifest.json')
    for name, expected in manifest['files'].items():
        if digest((directory/name).read_bytes())!=expected: raise ValueError('Run input hash mismatch')
    if not (directory/'call-checkpoint.json').exists():
        raise ValueError('Missing call checkpoint; cannot establish safe attempt accounting')
    for entry in checked(directory/'call-checkpoint.json')['entries']:
        if entry['status']=='completed' and digest(entry['response'])!=entry['response_sha256']:
            raise ValueError('Checkpoint response hash mismatch')
    if release:
        selected=checked(directory/'release.json')
        for name, expected in selected['files'].items():
            if digest((directory/name).read_bytes())!=expected: raise ValueError('Release hash mismatch')
        return selected
    return manifest


def inspect_run(directory):
    directory=Path(directory).resolve()
    verify_run(directory,release=(directory/'release.json').exists())
    return read_json(directory/'status.json')


def rollback(directory):
    directory=Path(directory).resolve(); release=verify_run(directory,release=True)
    if not release['parent_run']: raise ValueError('This release has no parent')
    parent=Path(release['parent_run']); previous=verify_run(parent,release=True)
    if previous['prompt_sha256']!=release['parent_prompt_sha256']: raise ValueError('Parent prompt changed')
    write_json(directory.parent/'latest.json',{'selected_run':str(parent),'prompt_sha256':previous['prompt_sha256']})
    return {'selected_run':str(parent),'prompt_sha256':previous['prompt_sha256']}


def _parent(config,resume_best):
    if not resume_best: return None,None
    if resume_best=='latest': resume_best=read_json(Path(config.output_root)/'latest.json')['selected_run']
    directory=Path(resume_best).resolve()
    if directory.is_file(): directory=directory.parent
    return directory,verify_run(directory,release=True)


def _scope_block(question,rubric,rules,forbidden):
    lines=rule_lines(rules,rubric,forbidden)
    return ('scope_key: '+scope_key(question,rubric)+'\nquestion.id: '+question.id+
            '\nrubric.id: '+rubric.id+'\n'+'\n'.join(lines))


class ScopedPromptProvider(LLMProvider):
    """Evaluate instructions in the same system-prefix location used by the export."""
    def __init__(self,provider,base): self.provider,self.base=provider,base
    def generate(self,request):
        item=GraderInput.model_validate_json(request.split('\nINPUT_JSON\n',1)[1])
        instructions=self.base
        if item.adaptation_rules.rules:
            block=_scope_block(item.question,item.rubric,item.adaptation_rules,[item.response.text])
            instructions=instructions.rstrip()+'\n\n'+SCOPE_POLICY+'\n\n'+block+'\n'
        payload=item.model_dump(mode='json')
        payload['scope_key']=scope_key(item.question,item.rubric)
        return self.provider.generate(instructions+'\nINPUT_JSON\n'+canonical(payload))


def _compose(base,selected,rows):
    blocks=[]
    for key in sorted(selected):
        rules=AdaptationRules.model_validate(selected[key])
        if not rules.rules: continue
        group=[typed(r) for r in rows if scope(r)==key]
        record=group[0]
        forbidden=[r.response.text for r in group if r.response.text.strip()]
        blocks.append(_scope_block(record.question,record.rubric,rules,forbidden))
    return base if not blocks else base.rstrip()+'\n\n'+SCOPE_POLICY+'\n\n'+'\n\n'.join(blocks)+'\n'


def train(dataset, config=None, *, resume=None, resume_best=None, live=False, provider_factory=None):
    if resume and resume_best: raise ValueError('Resume and incremental training are distinct operations')
    parent=None; parent_release=None
    if resume:
        directory=Path(resume).resolve(); manifest=verify_run(directory)
        saved=TrainingConfig.model_validate(read_json(directory/'configuration.json'))
        if config is not None and config!=saved: raise ValueError('Resume configuration differs from checkpoint')
        config=saved
        if not config.enable_checkpoint: raise ValueError('Resume was disabled for this run')
        data=read_json(directory/'dataset.json'); base=(directory/'base-prompt.txt').read_text(encoding='utf8')
        initial=read_json(directory/'initial-rules.json')
        parent=manifest['parent_run']; parent_release=manifest.get('parent_release')
        if parent and verify_run(parent,release=True)!=parent_release:
            raise ValueError('Parent release differs from the saved lineage')
        if dataset:
            current=load_dataset(dataset,seed=config.seed,validation_fraction=config.validation_fraction,grouping_policy=config.grouping_policy)
            if current['source_hashes']!=manifest['source_hashes']: raise ValueError('Dataset source changed since checkpoint')
        if (directory/'release.json').exists(): return inspect_run(directory)
    else:
        config=config or TrainingConfig()
        parent,parent_release=_parent(config,resume_best)
        if parent and config.prompt_file: raise ValueError('Incremental training inherits the verified parent base prompt')
        data=load_dataset(dataset,seed=config.seed,validation_fraction=config.validation_fraction,
                          grouping_policy=config.grouping_policy,
                          require_validation=not bool(parent) and config.missing_validation=='error')
        initial={}
        if parent:
            old=read_json(parent/'dataset.json')
            incoming=data
            data=prepare_rows(old['development']+old['validation']+incoming['development']+incoming['validation'],
                              require_validation=config.missing_validation=='error')
            data['source_hashes']=incoming['source_hashes']
            data['new_record_count']=len(data['development'])+len(data['validation'])-len(old['development'])-len(old['validation'])
            initial=read_json(parent/'selected-rules.json')
            base=(parent/'base-prompt.txt').read_text(encoding='utf8')
        else:
            base=Path(config.prompt_file).read_text(encoding='utf8') if config.prompt_file else GRADING_PROMPT
        if not base.strip() or '\nINPUT_JSON\n' in base: raise ValueError('Initial prompt must contain instructions only')
        if config.runtime=='codex_cli' and not live: raise ValueError('Real provider requires --live')
        root=Path(config.output_root).resolve(); root.mkdir(parents=True,exist_ok=True)
        directory=root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:10])
        directory.mkdir()
        write_json(directory/'configuration.json',config.model_dump(mode='json'))
        write_json(directory/'dataset.json',data); write_json(directory/'initial-rules.json',initial)
        write_json(directory/'call-checkpoint.json',seal({'entries':[]}))
        (directory/'base-prompt.txt').write_text(base,encoding='utf8',newline='\n')
        manifest=dict(parent_run=str(parent) if parent else None,parent_release=parent_release,
                      source_hashes=data['source_hashes'],files={name:digest((directory/name).read_bytes())
                      for name in ('configuration.json','dataset.json','initial-rules.json','base-prompt.txt')})
        write_json(directory/'run-manifest.json',seal(manifest))
    if config.runtime=='codex_cli' and not live: raise ValueError('Real provider requires --live even on resume')
    # Exclusive OS lock, released automatically on crash. Never remove another process's lock.
    lock=(directory/'run.lock').open('a+b')
    try:
        lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        lock.close(); raise ValueError('Run is already active') from None
    journal=Journal(directory,config.max_calls,config.enable_checkpoint)
    def provider(role):
        from krugradeai.model_configuration import resolve_route, create_provider
        route=resolve_route(config,role); model=route.model
        if provider_factory:
            backend=provider_factory(role,model)
        else:
            backend=create_provider(config,role,output_model={'reflector':ReflectorOutput,'refiner':AdaptationRules}.get(role),
                                    invocation_log=directory/'provider-invocations.jsonl')
        return JournalProvider(backend,journal,role,model)
    status=dict(status='running',run_directory=str(directory),runtime=config.runtime,
                dataset_sha256=data['fingerprint'],development_count=len(data['development']),
                validation_count=len(data['validation']),heldout_loaded=False,
                parent_run=str(parent) if parent else None,
                parent_prompt_sha256=parent_release['prompt_sha256'] if parent_release else None)
    def save_status():
        status.update(provider_attempts=len(journal.entries),
                      failed_attempts=sum(e['status']!='completed' for e in journal.entries),
                      refiner_calls=sum(e['role']=='refiner' for e in journal.entries),
                      utc_timestamp=datetime.now(timezone.utc).isoformat())
        write_json(directory/'status.json',status)
    try:
        save_status()
        grader=LLMGrader(ScopedPromptProvider(provider('grader'),base))
        validation=LLMGrader(ScopedPromptProvider(provider('validation_grader'),base))
        reflector=LLMReflector(provider('reflector')); refiner=LLMRefiner(provider('refiner'))
        results=[]; selected={}; versions={}; decisions={}
        inherited_validation={r['id'] for r in read_json(Path(parent)/'dataset.json')['validation']} if parent else set()
        val_scopes={scope(r) for r in data['validation']}
        if not val_scopes: raise ValueError('At least one scope needs Validation')
        status['scopes_skipped_no_validation']=[]
        for key in sorted({scope(r) for r in data['development']}):
            if key not in val_scopes:
                if config.missing_validation!='retain_parent': raise ValueError('Missing Validation scope')
                selected[key]=initial.get(key,{'rules':[]})
                status['scopes_skipped_no_validation'].append(key)
                continue
            dev=tuple(typed(r) for r in data['development'] if scope(r)==key)
            val=tuple(typed(r) for r in data['validation'] if scope(r)==key)
            def checkpoint(rubric,iteration):
                if config.enable_checkpoint:
                    write_json(directory/'optimization-checkpoint.json',seal(dict(scope=key,iteration=iteration.model_dump(mode='json'))))
            loop=OptimizationLoop(grader=grader,reflector=reflector,refiner=refiner,
                validation_grader=validation,max_iterations=config.max_iterations,
                validation_config=ValidationConfig(patience=config.patience,allow_provisional_labels=True),
                review_policy='supported_evidence_only',checkpoint_observer=checkpoint)
            result=loop.run(dev,AdaptationRules.model_validate(initial.get(key,{'rules':[]})),validation_records=val)
            path=result.paths[0]; results.append(result.model_dump(mode='json'))
            write_json(directory/'optimization.json',results)
            if path.validation.best_version is None or any(h.failures for h in path.history) or path.validation.failure_count:
                raise ValueError('Incomplete/failed optimization cannot publish a selected release')
            inherited={r.id:r for r in val if r.id in inherited_validation}
            def inherited_error(evaluation):
                outcomes={r.record_id:r for r in evaluation.records}
                if not inherited: return Decimal(0)
                if any(outcomes[rid].grading is None for rid in inherited): return None
                return sum(abs(outcomes[rid].grading.grader_output.total_score-r.ta_output.total_score)
                           for rid,r in inherited.items())/len(inherited)
            baseline_error=inherited_error(path.validation.evaluations[0])
            allowed=[e for e in path.validation.evaluations if e.eligible and
                     (not inherited or (baseline_error is not None and inherited_error(e) is not None
                                        and inherited_error(e)<=baseline_error))]
            if not allowed: raise ValueError('Parent Validation cannot establish a non-regressing selection')
            chosen=min(allowed,key=lambda e:(e.comparison_metrics.mae,e.version))
            selected[key]=path.rule_versions[chosen.version].rules.model_dump(mode='json'); versions[key]=chosen.version
            decisions[key]=dict(unconstrained_best_version=path.validation.best_version,selected_version=chosen.version,
                inherited_validation_count=len(inherited),inherited_baseline_mae=str(baseline_error),
                inherited_selected_mae=str(inherited_error(chosen)),
                policy='lowest pooled MAE with no inherited Validation MAE regression; earliest version breaks ties')
        prompt=_compose(base,selected,data['development']+data['validation'])
        (directory/'system-prompt.txt').write_text(prompt,encoding='utf8',newline='\n')
        write_json(directory/'selected-rules.json',selected)
        write_json(directory/'selection.json',decisions)
        status.update(status='completed',selected_versions=versions,
            candidate_count=sum(len(p['rule_versions'])-1 for r in results for p in r['paths']),
            human_reviews=sum(len(h['human_reviews']) for r in results for p in r['paths'] for h in p['history']),
            prompt_sha256=digest((directory/'system-prompt.txt').read_bytes()),
            system_prompt=str(directory/'system-prompt.txt'))
        save_status()
        release=dict(parent_run=status['parent_run'],parent_prompt_sha256=status['parent_prompt_sha256'],
            prompt_sha256=status['prompt_sha256'],selected_versions=versions,
            files={name:digest((directory/name).read_bytes()) for name in
                ('selected-rules.json','selection.json','system-prompt.txt','optimization.json','dataset.json','base-prompt.txt','status.json')})
        write_json(directory/'release.json',seal(release))
        write_json(directory.parent/'latest.json',{'selected_run':str(directory),'prompt_sha256':status['prompt_sha256']})
    except (KeyboardInterrupt,SystemExit):
        status['status']='interrupted'; save_status(); raise
    except Exception as error:
        status.update(status='failed',error_type=type(error).__name__); save_status()
    finally:
        lock.close()
    return status
