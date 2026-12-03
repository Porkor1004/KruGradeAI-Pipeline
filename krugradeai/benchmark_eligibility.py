"""Hash-bound, text-only mixed screening policy; source records are never rewritten."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

POLICY='authorized-development-text-screening-v1'
SOURCE_SHA256='e79f6bfe95a1e01a6975d6660b9fb24d4f88334048d6c3909c2f89a621340749'
OWNER_POLICY_SHA256='48bef0bbc6fdd99d1c16cb5d76ab26947e45066a19f9cc46ea8760edd6c1f005'
TEXT_CRITERIA={*(f'P2-{i}' for i in range(1,5)),*(f'P3-{i}' for i in range(1,6)),
    *(f'P4-{i}' for i in range(1,5)),*(f'P5.1-{i}' for i in range(1,4)),
    *(f'P5.2-{i}' for i in range(1,5)),*(f'P6.1-{i}' for i in range(1,5)),
    'P6.2-1',*(f'P7.1-{i}' for i in range(1,4)),*(f'P7.3-{i}' for i in range(1,4)),
    'P8.1-1','P8.2-1'}


def evidence_decision(p,criteria):
    reasons=[];cohorts=[];ocr='unverified';reference='unverified'
    if not criteria or not set(criteria)<=TEXT_CRITERIA:reasons.append('visual_or_unreviewed_rubric_scope')
    owner=(p.get('source_dataset')=='untitled' and p.get('worksheet')=='usable-319'
        and p.get('provenance_evidence')=='source_owner_attestation'
        and 'authorized-usable-319-v3' in p.get('benchmark_evidence',[])
        and p.get('answer_origin')=='original_student' and p.get('score_origin')=='original_ta'
        and p.get('label_origin')=='human_derived' and p.get('ocr_review_origin')=='human'
        and p.get('benchmark_eligible') is True)
    proxy=(p.get('source_dataset')=='zip' and p.get('score_origin')=='ai_generated'
        and p.get('label_origin')=='ai_derived' and
        (p.get('answer_origin'),p.get('generation_kind')) in
            (('ai_augmented','inferred_spans'),('fully_synthetic','synthetic_full_response')))
    if owner:
        cohorts=['A','B'];ocr='owner_attested_human_review_reviewer_name_unrecorded';reference='owner_attested_original_ta'
        if set(p.get('missing_evidence',[]))-{'row-level OCR reviewer'}:reasons.append('unresolved_required_evidence')
    elif proxy:
        cohorts=['B'];ocr='authored_proxy_text_not_verified_original_transcription';reference='ai_proxy'
        if p.get('missing_evidence'):reasons.append('unresolved_required_evidence')
    else:reasons.append('unverified_original_transcription_or_unsupported_provenance')
    if not p.get('score_evidence') or p.get('rubric_origin')!='teacher_supplied':reasons.append('missing_label_or_teacher_rubric_evidence')
    return dict(policy=POLICY,eligible=not reasons,cohorts=cohorts if not reasons else [],
        reference_status=reference,ocr_evidence_status=ocr,decision_reasons=reasons,
        original_missing_evidence=list(p.get('missing_evidence',[])),independent_source_reinspection=False)


def audit_mixed(config):
    from krugradeai.training_data import normalize,canonical,digest
    from krugradeai.evaluation_adapters import build_request
    path=Path(config.dataset)
    if path.suffix!='.jsonl' or any(x in path.name.lower() for x in ('test','held','validation')):
        raise ValueError('explicit_development_jsonl_required')
    content=path.read_bytes()
    if digest(content)!=SOURCE_SHA256:raise ValueError('mixed_policy_requires_authorized_source_hash')
    policy_path=Path(__file__).resolve().parents[1]/'artifacts/authorized-usable-319-v3/owner-provenance-policy.json'
    if digest(policy_path.read_bytes())!=OWNER_POLICY_SHA256:raise ValueError('owner_attestation_hash_mismatch')
    originals=[json.loads(line) for line in content.decode('utf-8-sig').splitlines() if line.strip()]
    if any(r.get('split')!='development' for r in originals):raise ValueError('non_development_record')
    ids=Counter(r['id'] for r in originals)
    def content_key(r):return digest(canonical([r['question']['id'],' '.join(r['response']['text'].split())]))
    texts=Counter(content_key(r) for r in originals)
    def lineage_key(r):return canonical([r['question']['id'],sorted(c['id'] for c in r['rubric']['criteria']),r['provenance'].get('source_response_id')])
    lineages=Counter(lineage_key(r) for r in originals)
    eligible=[];decisions=[];rejections=Counter();categories=Counter({k:0 for k in
        ('original_student_original_ta','original_student_ai_label','ai_augmented','fully_synthetic','other_unresolved')});missing_inputs=0
    for original in originals:
        p=original['provenance']
        category=('original_student_original_ta' if p['answer_origin']=='original_student' and p['score_origin']=='original_ta'
            else 'original_student_ai_label' if p['answer_origin']=='original_student' and p['score_origin']=='ai_generated'
            else p['answer_origin'] if p['answer_origin'] in ('ai_augmented','fully_synthetic') else 'other_unresolved')
        categories[category]+=1
        decision=evidence_decision(p,[c['id'] for c in original['rubric']['criteria']])
        extra=[]
        if ids[original['id']]>1:extra.append('duplicate_record_id')
        if lineages[lineage_key(original)]>1:extra.append('duplicate_source_and_rubric_scope')
        if len(' '.join(original['response']['text'].split()))>=80 and texts[content_key(original)]>1:
            extra.append('substantive_duplicate_answer')
        text=original['response']['text']
        if re.search(r'unclear|illegible|อ่านไม่ชัด|ไม่พบคำตอบ|\[(?:missing|unreadable)|see (?:attached|image|figure)',text,re.I):
            extra.append('unresolved_answer_evidence_marker')
        try:
            row=normalize(dict(original,subject=config.dataset_subject))
            if not text.strip() or Decimal(row['rubric']['total_score'])<=0:raise ValueError()
            score=Decimal(row['ta_output']['total_score'])
            if not score.is_finite() or not 0<=score<=Decimal(row['rubric']['total_score']):raise ValueError()
            build_request('canonical_v1','',row)
        except Exception:extra.append('incomplete_grading_inputs');missing_inputs+=1
        decision['decision_reasons']+=extra
        decision['eligible']=not decision['decision_reasons']
        if not decision['eligible']:decision['cohorts']=[]
        decisions.append(dict(record_id=original['id'],**decision))
        if decision['eligible']:
            row['source_metadata']=dict(row.get('source_metadata',{}),benchmark_eligibility=decision)
            eligible.append(row)
        else:rejections.update(set(decision['decision_reasons']))
    ta=sum('A' in r['source_metadata']['benchmark_eligibility']['cohorts'] for r in eligible)
    report=dict(policy=POLICY,total_development_records=len(originals),provenance_distribution=dict(categories),
        eligible_records=len(eligible),eligible_original_ta=ta,eligible_supplementary=len(eligible)-ta,
        eligible_supplementary_by_answer_origin=dict(Counter(r['provenance']['answer_origin'] for r in eligible if 'A' not in r['source_metadata']['benchmark_eligibility']['cohorts'])),
        ocr_metadata_distribution=dict(Counter(r['provenance']['ocr_review_origin'] for r in originals)),
        question_count=len({r['question']['id'] for r in originals}),rubric_count=len({r['rubric']['id'] for r in originals}),
        attempt_groups=len({r['provenance']['split_group'] for r in originals}),
        attempt_group_sizes=sorted(Counter(r['provenance']['split_group'] for r in originals).values()),
        duplicate_record_ids=sum(n>1 for n in ids.values()),duplicate_lineage_scope_sets=sum(n>1 for n in lineages.values()),
        equal_question_answer_sets=sum(n>1 for n in texts.values()),equal_question_answer_rows=sum(n for n in texts.values() if n>1),
        missing_grading_inputs=missing_inputs,exclusion_counts=dict(rejections),dataset_source_sha256=SOURCE_SHA256,
        owner_policy_sha256=OWNER_POLICY_SHA256,subject=config.dataset_subject,selection_seed=42,selected_count=0,manifest_created=False)
    return eligible,report


def select_mixed(rows,seed=42):
    if len(rows)<100:raise ValueError('fewer_than_100_eligible_development_records')
    def rank(r):return hashlib.sha256((str(seed)+'\0'+r['id']).encode()).hexdigest()
    ta=sorted([r for r in rows if 'A' in r['source_metadata']['benchmark_eligibility']['cohorts']],key=rank)
    if len(ta)>100:raise ValueError('original_ta_pool_requires_new_selection_policy')
    selected=list(ta);remaining=[r for r in rows if r not in ta]
    counts=Counter(r['provenance']['split_group'] for r in selected)
    def strata(r):
        return (r['subject'],r['question']['id'],r['rubric']['id'],
            min(4,int(Decimal(r['ta_output']['total_score'])/Decimal(r['rubric']['total_score'])*5)),r['provenance']['answer_origin'])
    strata_counts=Counter(strata(r) for r in selected)
    while len(selected)<100:
        choices=[r for r in remaining if counts[r['provenance']['split_group']]<2]
        if not choices:raise ValueError('cannot_reach_100_without_relaxing_supplementary_group_cap')
        choice=min(choices,key=lambda r:(counts[r['provenance']['split_group']],strata_counts[strata(r)],rank(r)))
        selected.append(choice);remaining.remove(choice);counts[choice['provenance']['split_group']]+=1;strata_counts[strata(choice)]+=1
    # Shuffle the shared order reproducibly; source IDs and raw answers never leave the private manifest.
    return sorted(selected,key=rank)
