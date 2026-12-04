"""Opt-in contract for the five-record human-reference model pilot."""
FROZEN_V3='449769f78905c5f93f7b50a7339ea75e93a36e103f257294cc86f177b90722a4'
MODELS=('google/gemini-3.8-flash','z-ai/glm-5.3-flash')


def validate_pilot(config,rows,variants):
    if (config.provider!='openrouter' or config.split!='development' or config.max_calls!=10
        or config.timeout_seconds!=120 or config.experiment_type!='model_comparison' or config.auto_retry):
        raise ValueError('Pilot requires Development, two models, ten calls, 120 seconds and no retries')
    if len(rows)!=5 or len({r['id'] for r in rows})!=5:
        raise ValueError('Pilot requires five distinct eligible Development records')
    if [v['requested_model'] for v in variants]!=list(MODELS):raise ValueError('Pilot model identities changed')
    if any(v['prompt_sha256']!=FROZEN_V3 or v['adapter']!='canonical_v1' for v in variants):
        raise ValueError('Pilot requires the exact Frozen v3 prompt and canonical adapter')
    if len({v['source'] for v in variants})!=1:raise ValueError('Both models must use the same Frozen v3 file')
    for settings in config.role_settings.values():
        if settings.timeout_seconds not in (None,120):raise ValueError('Pilot timeout override differs')
    for r in rows:
        p=r['provenance']
        if r['split']!='development' or any(p.get(k)!=value for k,value in {
            'label_origin':'human_derived','score_origin':'original_ta','answer_origin':'original_student',
            'ocr_review_origin':'human','benchmark_eligible':True}.items()):
            raise ValueError('Pilot requires original student work, authoritative TA score and human OCR evidence')
