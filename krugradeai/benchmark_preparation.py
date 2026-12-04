"""Offline-only preparation. Never resolves credentials, initializes ledgers or sends requests."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random

MODELS=(
    'google/gemini-4-argon','anthropic/claude-fable-5.1','google/gemini-4-neon',
    'anthropic/claude-opus-5','anthropic/claude-fable-5','anthropic/claude-opus-5.5',
    'google/gemini-3.8-flash','anthropic/claude-opus-4.6','anthropic/claude-fable-5.2',
    'z-ai/glm-5.3-flash')
FROZEN_V3='449769f78905c5f93f7b50a7339ea75e93a36e103f257294cc86f177b90722a4'
FOUR_MODELS=(MODELS[0],MODELS[1],MODELS[6],MODELS[9])


def select_ta50(rows, seed=42):
    """Hamilton quotas by subject/question/rubric, then normalized score quintile.

    Seeded SHA-256 ordering makes ties independent of source order and Python RNG.
    This is a comparison subset, not a new train/test split; partial attempts are allowed.
    """
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate_parent_record')
    eligible=[r for r in rows if
        r['provenance'].get('answer_origin')=='original_student' and
        r['provenance'].get('score_origin')=='original_ta' and
        r['provenance'].get('label_origin')=='human_derived' and
        r.get('source_metadata',{}).get('benchmark_eligibility',{}).get('eligible') is True and
        'A' in r['source_metadata']['benchmark_eligibility'].get('cohorts',[])]
    if len(eligible)<50:raise ValueError('fewer_than_50_original_ta_records')
    def rank(value):return hashlib.sha256(json.dumps([seed,value],sort_keys=True).encode()).hexdigest()
    def allocate(groups,count):
        total=sum(map(len,groups.values()))
        quotas={k:count*len(v)//total for k,v in groups.items()}
        remainder=sorted(groups,key=lambda k:(-(count*len(groups[k])%total),rank(k)))
        for k in remainder[:count-sum(quotas.values())]:quotas[k]+=1
        return quotas
    scopes=defaultdict(list)
    for r in eligible:scopes[(r['subject'],r['question']['id'],r['rubric']['id'])].append(r)
    selected=[]
    for scope,quota in allocate(scopes,50).items():
        bins=defaultdict(list)
        for r in scopes[scope]:
            score=Decimal(str(r['ta_output']['total_score']))/Decimal(str(r['rubric']['total_score']))
            bins[min(4,max(0,int(score*5)))].append(r)
        for band,n in allocate(bins,quota).items():
            selected.extend(sorted(bins[band],key=lambda r:rank(r['id']))[:n])
    return sorted(selected,key=lambda r:rank(r['id']))


def make_ta50_selection(rows,parent_sha256):
    from krugradeai.training_data import canonical,digest
    from krugradeai.training import seal
    selected=select_ta50(rows)
    return seal(dict(schema='krugradeai-original-ta-50-v1',parent_manifest_sha256=parent_sha256,
        prompt_sha256=FROZEN_V3,selection_seed=42,
        algorithm='hierarchical-hamilton-scope-score-quintile-sha256-v1',
        parent_records_sha256=digest(canonical(sorted(rows,key=lambda r:r['id']))),
        selected_records=[dict(record_id=r['id'],record_sha256=digest(canonical(r))) for r in selected]))


def verify_ta50_selection(selection,rows,parent_sha256):
    if selection!=make_ta50_selection(rows,parent_sha256):raise ValueError('benchmark_subset_mismatch')


def make_manifest(rows,source_hash,prompt_hash,seed=42):
    from krugradeai.training_data import digest,canonical
    from krugradeai.training import seal
    from krugradeai.codex_provider import generate_output_schema
    from krugradeai.grader import CLIGraderResponse
    if len(rows)!=100 or len({r['id'] for r in rows})!=100:raise ValueError('manifest_requires_100_unique_records')
    result=dict(schema='krugradeai-benchmark-100-v1',source_sha256=source_hash,selection_seed=seed,
        selection_criteria='Original student/original TA; authorized Development; complete evidence; whole attempt groups; stratified group ordering',
        prompt_sha256=prompt_hash,grading_schema_sha256=digest(canonical(generate_output_schema(CLIGraderResponse))),
        selected_records=[dict(record_id=r['id'],attempt_group=r['provenance']['split_group'],
            rubric_id=r['rubric']['id'],question_id=r['question']['id'],subject=r['subject'],
            record_sha256=digest(canonical(r)),reference_label_provenance=r['provenance']) for r in rows],
        distribution=dict(subject=dict(Counter(r['subject'] for r in rows)),
            rubric=dict(Counter(r['rubric']['id'] for r in rows)),
            question=dict(Counter(r['question']['id'] for r in rows)),
            score=dict(Counter(str(r['ta_output']['total_score']) for r in rows)),
            attempt_group=dict(Counter(r['provenance']['split_group'] for r in rows))))
    decisions=[r.get('source_metadata',{}).get('benchmark_eligibility') for r in rows]
    if any(decisions):
        from krugradeai.benchmark_eligibility import POLICY,OWNER_POLICY_SHA256
        if not all(d and d['eligible'] and d['policy']==POLICY for d in decisions):raise ValueError('mixed_manifest_ineligible_record')
        result.update(schema='krugradeai-benchmark-100-v2',eligibility_policy=POLICY,
            owner_policy_sha256=OWNER_POLICY_SHA256,
            selection_criteria='Prioritize all eligible owner-attested TA records; supplementary group cap 2; balance group/subject/question/rubric/score/provenance; seed 42')
        for entry,decision in zip(result['selected_records'],decisions):
            entry.update(eligibility_decision=decision,cohorts=decision['cohorts'],frozen_v3_prompt_sha256=prompt_hash)
        result['cohorts']={name:[r['id'] for r,d in zip(rows,decisions) if name in d['cohorts']] for name in ('A','B')}
        result['distribution']['reference_status']=dict(Counter(d['reference_status'] for d in decisions))
    return seal(result)


def verify_manifest(manifest,rows,source_hash,prompt_hash):
    if manifest!=make_manifest(rows,source_hash,prompt_hash,42):raise ValueError('benchmark_manifest_mismatch')


def load_benchmark_records(config):
    from krugradeai.training_data import canonical,digest
    if not config.benchmark_manifest or not config.benchmark_manifest_sha256:
        raise ValueError('benchmark_manifest_not_frozen')
    raw=Path(config.benchmark_manifest).read_bytes()
    if digest(raw)!=config.benchmark_manifest_sha256:raise ValueError('benchmark_manifest_file_hash_mismatch')
    manifest=json.loads(raw)
    eligible,report=audit_dataset(config)
    index={r['id']:r for r in eligible}
    try:rows=[index[r['record_id']] for r in manifest['selected_records']]
    except (KeyError,TypeError):raise ValueError('benchmark_selection_not_eligible') from None
    verify_manifest(manifest,rows,report['dataset_source_sha256'],FROZEN_V3)
    if config.benchmark_eligibility_policy=='authorized-development-text-screening-v1':
        from krugradeai.benchmark_eligibility import select_mixed
        if rows!=select_mixed(eligible,42):raise ValueError('benchmark_deterministic_selection_mismatch')
    else:
        selected_groups={r['provenance']['split_group'] for r in rows}
        if {r['id'] for r in eligible if r['provenance']['split_group'] in selected_groups}!={r['id'] for r in rows}:
            raise ValueError('benchmark_attempt_group_split')
    subset_metadata={}
    if config.benchmark_profile=='four_model_50':
        raw_selection=Path(config.benchmark_selection).read_bytes()
        if digest(raw_selection)!=config.benchmark_selection_sha256:raise ValueError('benchmark_subset_file_hash_mismatch')
        selection=json.loads(raw_selection)
        verify_ta50_selection(selection,rows,config.benchmark_manifest_sha256)
        rows=select_ta50(rows)
        subset_metadata['benchmark_selection_sha256']=config.benchmark_selection_sha256
    return rows,dict(source_hashes={Path(config.dataset).name:report['dataset_source_sha256']},
        dataset_sha256=report['dataset_source_sha256'],split='development',split_sha256=digest(canonical(rows)),
        record_count=len(rows),benchmark_manifest_sha256=config.benchmark_manifest_sha256,**subset_metadata)


def select_records(rows, seed=42):
    """Whole-group selection, deterministic under source reorder; no partial attempts.

    Round-robin group strata cover subject/question/rubric/score bins where feasible.
    Subset-sum then obtains exactly 100 without splitting a group; fail if impossible.
    """
    if len(rows)<100:raise ValueError('fewer_than_100_eligible_development_records')
    groups=defaultdict(list)
    for row in sorted(rows,key=lambda r:r['id']):groups[row['provenance']['split_group']].append(row)
    strata=defaultdict(list)
    for group,items in sorted(groups.items()):
        signature=tuple(sorted({(r['subject'],r['question']['id'],r['rubric']['id'],
            min(4,int(Decimal(str(r['ta_output']['total_score']))/Decimal(str(r['rubric']['total_score']))*5))) for r in items}))
        strata[signature].append(group)
    rng=random.Random(seed)
    for values in strata.values():rng.shuffle(values)
    ordered=[]
    while any(strata.values()):
        for key in sorted(strata):
            if strata[key]:ordered.append(strata[key].pop())
    possible={0:[]}
    for group in ordered:
        size=len(groups[group])
        for count,chosen in sorted(list(possible.items()),reverse=True):
            if count+size<=100 and count+size not in possible:possible[count+size]=chosen+[group]
    if 100 not in possible:raise ValueError('cannot_select_100_without_splitting_attempt_groups')
    selected=[r for group in possible[100] for r in groups[group]]
    return selected


def audit_dataset(config):
    """Read one explicit Development JSONL, never discover sibling partitions."""
    if config.benchmark_eligibility_policy=='authorized-development-text-screening-v1':
        from krugradeai.benchmark_eligibility import audit_mixed
        return audit_mixed(config)
    from krugradeai.training_data import normalize, canonical, digest
    from krugradeai.evaluation_adapters import build_request
    path=Path(config.dataset)
    if path.suffix.lower()!='.jsonl' or any(x in path.name.lower() for x in ('test','held','validation')):
        raise ValueError('explicit_development_jsonl_required')
    content=path.read_bytes()
    rows=[json.loads(line) for line in content.decode('utf-8-sig').splitlines() if line.strip()]
    if any(r.get('split')!='development' for r in rows):raise ValueError('non_development_record')
    ids=Counter(r.get('id') for r in rows)
    duplicate_content=Counter(digest(canonical([r.get('question'),r.get('response',{}).get('text')])) for r in rows)
    eligible=[];reasons=Counter();candidates=[]
    for original in rows:
        p=original.get('provenance',{});why=[]
        original_ta=(p.get('answer_origin')=='original_student' and p.get('score_origin')=='original_ta')
        if original_ta and p.get('benchmark_eligible') is True:candidates.append(original)
        if not original_ta:why.append('not_original_student_and_ta')
        if p.get('benchmark_eligible') is not True:why.append('not_benchmark_eligible')
        if p.get('label_origin')!='human_derived':why.append('not_human_label')
        if p.get('ocr_review_origin')!='human' or p.get('missing_evidence'):why.append('missing_or_conflicting_ocr_evidence')
        if not p.get('provenance_evidence') or not p.get('benchmark_evidence') or not p.get('score_evidence'):
            why.append('missing_authorization_or_label_evidence')
        if not p.get('split_group'):why.append('missing_attempt_group')
        if ids[original.get('id')]!=1:why.append('duplicate_record_id')
        if duplicate_content[digest(canonical([original.get('question'),original.get('response',{}).get('text')]))]>1:
            why.append('duplicate_question_answer')
        try:
            row=normalize(dict(original,subject=config.dataset_subject))
            if not row['response']['text'].strip() or Decimal(row['rubric']['total_score'])<=0:raise ValueError()
            build_request('canonical_v1','fixture',row)
        except Exception:why.append('incomplete_grading_inputs')
        if why:reasons.update(set(why))
        else:eligible.append(row)
    report=dict(total_development_records=len(rows),eligible_records=len(eligible),
        original_student_records=sum(r.get('provenance',{}).get('answer_origin')=='original_student' for r in rows),
        original_ta_records=sum(r.get('provenance',{}).get('score_origin')=='original_ta' for r in rows),
        benchmark_flagged_original_ta_candidates=len(candidates),
        candidate_attempt_groups=len({r['provenance']['split_group'] for r in candidates}),
        exclusion_counts=dict(reasons),dataset_source_sha256=hashlib.sha256(content).hexdigest(),
        subject=config.dataset_subject,subject_basis='existing_authorized_config_declaration',
        selection_seed=42,selected_count=0,manifest_created=False,
        provenance_note='Owner attestation is not independent re-adjudication; unresolved missing-evidence flags fail closed.')
    return eligible,report


def prepare(config, phase='full'):
    from krugradeai.evaluation_runner import resolve_prompts
    rows,report=audit_dataset(config)
    variants=resolve_prompts(config)
    models=FOUR_MODELS if config.benchmark_profile=='four_model_50' else MODELS
    count=50 if config.benchmark_profile=='four_model_50' else 100
    total=count*len(models)
    blockers=list(config.openrouter.readiness_errors(list(models)))
    if [v['requested_model'] for v in variants]!=list(models):blockers.append('benchmark_model_order_mismatch')
    if any(v['prompt_sha256']!=FROZEN_V3 or v['adapter']!='canonical_v1' for v in variants):blockers.append('frozen_v3_mismatch')
    if len(rows)<count:blockers.append('insufficient_eligible_development_records')
    # No selection/manifest until evidence is sufficient. No inferred external authorization.
    blockers.append('external_route_approval_must_be_verified_at_execution')
    if config.preparation_only:blockers.append('preparation_only')
    if config.benchmark_manifest:
        selected,_=load_benchmark_records(config)
        report.update(selected_count=len(selected),manifest_created=True,
            manifest_path=config.benchmark_manifest,manifest_sha256=config.benchmark_manifest_sha256,
            cohort_counts={name:sum(name in r.get('source_metadata',{}).get('benchmark_eligibility',{}).get('cohorts',[]) for r in selected) for name in ('A','B')})
    else:blockers.append('benchmark_manifest_not_frozen')
    return dict(status='BLOCKED',live_ready=False,phase=phase,planned_primary_attempts=total,
        execution_order=config.execution_order,
        phase_attempts=(5 if config.execution_order=='model_major' else 5*len(models)) if phase=='smoke' else total,
        additional_after_smoke=total-(5 if config.execution_order=='model_major' else 5*len(models)),
        dataset=report,models=list(models),prompt_hashes={v['name']:v['prompt_sha256'] for v in variants},
        schema='canonical_v1_strict_json',reasoning_effort='high',proposed_output_tokens=config.openrouter.max_tokens,
        blockers=sorted(set(blockers)),credentials_accessed=False,inference_calls=0,
        ledger_initialized=False,budget_approved=config.openrouter.budget_approved)


def paired_bootstrap(rows,a,b,seed=42,replicates=2000):
    """Cluster bootstrap of paired absolute-error differences, conditional on common coverage."""
    ia={o['record_id']:o for o in a if o['status']=='direct' and o.get('score') is not None}
    ib={o['record_id']:o for o in b if o['status']=='direct' and o.get('score') is not None}
    groups=defaultdict(list)
    for r in rows:
        if r['id'] in ia and r['id'] in ib:
            reference=Decimal(str(r['ta_output']['total_score']))
            groups[r['provenance']['split_group']].append(float(abs(Decimal(str(ib[r['id']]['score']))-reference)-abs(Decimal(str(ia[r['id']]['score']))-reference)))
    result=dict(common_valid_count=sum(map(len,groups.values())),attempt_group_count=len(groups),
        ci95_b_minus_a=None,seed=seed,replicates=replicates,exploratory=len(groups)<30,
        interpretation='Paired MAE difference conditional on common valid predictions; resampling whole attempt groups')
    if not groups:return result
    values=[groups[k] for k in sorted(groups)];rng=random.Random(seed);samples=[]
    for _ in range(replicates):
        sample=[x for group in rng.choices(values,k=len(values)) for x in group]
        samples.append(sum(sample)/len(sample))
    samples.sort();result['ci95_b_minus_a']=[samples[int(.025*replicates)],samples[min(replicates-1,int(.975*replicates))]]
    return result


def benchmark_statistics(rows, outcomes, entries, models=None):
    """Supplement existing metrics, without replacing abstentions by zero grades."""
    from itertools import combinations
    models=models or list(dict.fromkeys(o['variant'] for o in outcomes))
    by_model={m:[o for o in outcomes if o['variant']==m] for m in models}
    reference={r['id']:Decimal(str(r['ta_output']['total_score'])) for r in rows}
    result={'by_model':{},'paired_cluster_bootstrap':{}}
    populations=[]
    for m,items in by_model.items():
        valid=[o for o in items if o['status']=='direct' and o.get('score') is not None]
        populations.append({o['record_id'] for o in valid})
        errors=[Decimal(str(o['score']))-reference[o['record_id']] for o in valid]
        calls=[e for e in entries if e['variant']==m]
        costs=[Decimal(str(e['cost_usd'])) for e in calls if e.get('cost_usd') is not None]
        latencies=[e['latency_seconds'] for e in calls if e.get('latency_seconds') is not None]
        result['by_model'][m]=dict(valid_predictions=len(valid),
            signed_error_distribution=dict(Counter(str(e) for e in errors)),
            absolute_error_distribution=dict(Counter(str(abs(e)) for e in errors)),
            known_cost_count=len(costs),average_known_cost_usd=str(sum(costs)/len(costs)) if costs else None,
            total_cost_usd=str(sum(costs)) if calls and len(costs)==len(calls) else None,
            latency_observation_count=len(latencies),average_latency_seconds=sum(latencies)/len(latencies) if latencies else None)
    result['common_valid_count_all_models']=len(set.intersection(*populations)) if populations else 0
    for a,b in combinations(models,2):result['paired_cluster_bootstrap'][a+' vs '+b]=paired_bootstrap(rows,by_model[a],by_model[b])
    if any(r.get('source_metadata',{}).get('benchmark_eligibility') for r in rows):
        result['cohorts']=cohort_reports(rows,outcomes,entries,models)
    return result


def cohort_reports(rows,outcomes,entries,models):
    from krugradeai.evaluation_metrics import report_metrics
    from krugradeai.evaluation_runner import usage_summary
    result={}
    for name,interpretation in [('A','Human-grader alignment using owner-attested original TA scores; not independently re-adjudicated'),
                                ('B','Mixed-provenance screening; AI scores are proxy references, not human ground truth')]:
        subset=[r for r in rows if name in r.get('source_metadata',{}).get('benchmark_eligibility',{}).get('cohorts',[])]
        ids={r['id'] for r in subset}
        result[name]=dict(record_count=len(subset),interpretation=interpretation,
            reference_provenance=dict(Counter(r['provenance']['score_origin'] for r in subset)),
            models={model:dict(metrics=report_metrics(subset,[o for o in outcomes if o['variant']==model and o['record_id'] in ids]),
                operations=usage_summary([e for e in entries if e['variant']==model and e['record_id'] in ids])) for model in models},
            additional_inference_calls=0)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--phase',choices=('smoke','full','report'),default='full')
    parser.add_argument('--output',help='New aggregate report only; existing files are never overwritten')
    args=parser.parse_args()
    from krugradeai.evaluation_config import load_config
    result=prepare(load_config(args.config,env={}),args.phase)
    text=json.dumps(result,indent=2)
    if args.output:
        with Path(args.output).open('x',encoding='utf-8') as stream:stream.write(text+'\n')
    print(text)


if __name__=='__main__':main()
