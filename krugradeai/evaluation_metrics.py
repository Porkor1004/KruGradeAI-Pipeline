"""Outcome denominators and paired populations around the shared Decimal metric engine."""
from collections import Counter
from decimal import Decimal, localcontext
from krugradeai.metrics import ScorePair, calculate_metrics

STATUSES=('direct','human_review','invalid','unsupported','provider_failure','pending')


def provenance_group(row):
    p=row['provenance']
    if p['label_origin']=='human_derived':
        return 'ta_instructor_derived' if p.get('score_origin')=='original_ta' else 'other_human_derived'
    return p['label_origin']


def groups(rows):
    return dict(by_subject=lambda r:r['subject'],
                by_rubric=lambda r:r['subject']+'::'+r['rubric']['id'],
                by_provenance=provenance_group)


def summarize(rows,outcomes):
    index={o['record_id']:o for o in outcomes}
    if len(index)!=len(outcomes) or not index.keys()<={r['id'] for r in rows}:
        raise ValueError('Duplicate or unexpected outcome identity')
    counts=Counter();pairs=[]
    for r in rows:
        o=index.get(r['id'],dict(status='pending',score=None))
        if o['status'] not in STATUSES:raise ValueError('Unknown outcome')
        counts[o['status']]+=1
        if o['status']=='direct':
            if r.get('ta_output') is not None:
                pairs.append(ScorePair(predicted=o['score'],reference=r['ta_output']['total_score'],maximum=r['rubric']['total_score']))
        elif o.get('score') is not None:raise ValueError('Abstention must not contain a score')
    metrics=calculate_metrics(pairs,expected_count=len(rows)).model_dump(mode='json')
    with localcontext() as ctx:
        ctx.prec=50
        rates={s:dict(numerator=counts[s],denominator=len(rows),
                    value=str(Decimal(counts[s])/len(rows)) if rows else None) for s in STATUSES}
    return dict(mae=metrics['mae'],normalized_mae=metrics['normalized_mae'],exact_match=metrics['exact_match'],
                accuracy_denominator=len(pairs),total_eligible_count=len(rows),direct_scored_count=counts['direct'],
                rates=rates,exploratory=len(pairs)<30,
                accuracy_interpretation='Agreement with supplied labels; AI-derived labels are not verified instructor accuracy')


def report_metrics(rows,outcomes):
    report={'overall':summarize(rows,outcomes)}
    for name,key in groups(rows).items():
        report[name]={}
        for value in sorted({key(r) for r in rows}):
            subset=[r for r in rows if key(r)==value];ids={r['id'] for r in subset}
            report[name][value]=summarize(subset,[o for o in outcomes if o['record_id'] in ids])
    return report


def compare(rows,a,b,hash_a,hash_b):
    left=summarize(rows,a);right=summarize(rows,b)
    ia={o['record_id']:o for o in a if o['status']=='direct'}
    ib={o['record_id']:o for o in b if o['status']=='direct'}
    common=sorted(ia.keys()&ib.keys());subset=[r for r in rows if r['id'] in common]
    pa=summarize(subset,[ia[key] for key in common]);pb=summarize(subset,[ib[key] for key in common])
    with localcontext() as ctx:
        ctx.prec=50
        delta=Decimal(pb['mae'])-Decimal(pa['mae']) if common else None
        relative=delta/Decimal(pa['mae']) if common and Decimal(pa['mae']) else None
        differences={s:str(Decimal(right['rates'][s]['value'])-Decimal(left['rates'][s]['value'])) if rows else None
                     for s in ('direct','human_review','invalid','unsupported','provider_failure')}
    return dict(shared_eligible_count=len(rows),shared_eligible_ids=[r['id'] for r in rows],
                common_direct_count=len(common),common_direct_ids=common,paired_a=pa,paired_b=pb,
                mae_difference_b_minus_a=str(delta) if delta is not None else None,
                absolute_mae_difference=str(abs(delta)) if delta is not None else None,
                relative_mae_difference=str(relative) if relative is not None else None,
                rate_differences_b_minus_a=differences,newly_direct_ids=sorted(ib.keys()-ia.keys()),
                lost_direct_ids=sorted(ia.keys()-ib.keys()),identical_prompt_hashes=hash_a==hash_b,
                interpretation='Identical prompt content; no prompt superiority claim' if hash_a==hash_b else 'Exploratory engineering comparison; no superiority inference',
                exploratory=len(common)<30)


def paired_report(rows,a,b,hash_a,hash_b):
    result={'overall':compare(rows,a,b,hash_a,hash_b)}
    for name,key in groups(rows).items():
        result[name]={}
        for value in sorted({key(r) for r in rows}):
            subset=[r for r in rows if key(r)==value];ids={r['id'] for r in subset}
            result[name][value]=compare(subset,[o for o in a if o['record_id'] in ids],
                                       [o for o in b if o['record_id'] in ids],hash_a,hash_b)
    return result
