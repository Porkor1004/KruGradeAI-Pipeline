"""Versioned invocation adapters. Company prompt text is never rewritten."""
import json
from decimal import Decimal
from uuid import UUID, uuid5, NAMESPACE_URL
from typing import Annotated
from pydantic import Field, WithJsonSchema
from krugradeai.models import Contract, GraderInput, GradingRecord, GraderOutput, Text
from krugradeai.grader import _ScoredResponse, _ReviewRequest, _unique_object, _reject_constant
from krugradeai.system_prompt_export import runtime_input
from krugradeai.training_data import canonical

ADAPTER_VERSION='1.0.1'


class UnsupportedInput(ValueError):
    pass


class CompanyCriterion(Contract):
    rubric_criterion_id: UUID
    # Pydantic's precision-constrained Decimal emits lookaround unsupported by
    # Codex's schema compiler. Only the wire schema is simplified; all original
    # precision and finite/bounds checks still run in the local validator.
    score: Annotated[Decimal, Field(ge=0,max_digits=8,decimal_places=2,allow_inf_nan=False),
        WithJsonSchema({'anyOf':[{'type':'number','minimum':0},
                                {'type':'string','pattern':r'^[+-]?(\d+(\.\d*)?|\.\d+)$'}]})]
    rationale: Text


class CompanyOutput(Contract):
    # Names/types from legacy QuestionGradeAgentOutput; stricter empty rationale
    # check matches its agent validator. No retries are reproduced.
    extracted_answer: str | None = None
    ai_feedback: str | None = None
    needs_human_review: bool = False
    criterion_scores: list[CompanyCriterion] = Field(min_length=1)


def criterion_uuid(row, criterion_id):
    return str(uuid5(NAMESPACE_URL,canonical([row['question']['id'],row['rubric']['id'],criterion_id])))


def grader_input(row):
    return GraderInput.model_validate({key:row[key] for key in ('question','rubric','response')})


def build_request(adapter,prompt,row):
    request=grader_input(row)
    if adapter=='canonical_v1':
        payload=runtime_input(request.question,request.rubric,request.response)
        return prompt+'\n\nRUNTIME_INPUT_JSON\n'+canonical(payload)
    if adapter!='company_question_v1':raise UnsupportedInput('Unknown adapter')
    metadata=row.get('source_metadata',{})
    language=metadata.get('rubric_language') or ('thai' if any('\u0e00'<=c<='\u0e7f' for c in request.question.text) else 'english')
    if language not in ('thai','english'):raise UnsupportedInput('Company rubric language unsupported')
    payload=dict(id=str(uuid5(NAMESPACE_URL,request.question.id)),question_number=request.question.id,
        question_type=metadata.get('question_type','written'),question_text=request.question.text,
        question_intent=request.question.reference_solution,max_score=str(request.rubric.total_score),
        rubric_language=language,criteria=[dict(id=criterion_uuid(row,c.id),label=c.id,
        description=c.description,max_points=str(c.max_score)) for c in request.rubric.criteria])
    return (prompt+'\n\nTEXT-MODE ADAPTED: The student page is supplied as extracted text below; '
            'no image is available. Grade exactly one question using this evidence. '
            'Return the original company structured grading result.\nRUNTIME_INPUT_JSON\n'+
            canonical(dict(rubric_question=payload,student_page_extracted_text=request.response.text)))


def normalize_output(adapter,raw,row):
    data=json.loads(raw,parse_float=Decimal,parse_constant=_reject_constant,object_pairs_hook=_unique_object)
    request=grader_input(row)
    if adapter=='canonical_v1':
        if isinstance(data,dict) and 'human_review_required' in data:
            review=_ReviewRequest.model_validate(data)
            return dict(status='human_review',score=None,reason=review.review_reason)
        grade=_ScoredResponse.model_validate(data)
    elif adapter=='company_question_v1':
        output=CompanyOutput.model_validate(data)
        mapping={criterion_uuid(row,c.id):c.id for c in request.rubric.criteria}
        ids=[str(c.rubric_criterion_id) for c in output.criterion_scores]
        if len(set(ids))!=len(ids) or set(ids)!=set(mapping):
            raise ValueError('Company criteria must match the immutable teacher rubric exactly')
        grade=GraderOutput(criterion_scores=[dict(criterion_id=mapping[str(c.rubric_criterion_id)],
            score=c.score,rationale=c.rationale) for c in output.criterion_scores],
            total_score=sum((c.score for c in output.criterion_scores),Decimal(0)),overall_feedback=output.ai_feedback)
        GradingRecord(grader_input=request,grader_output=grade)
        if output.needs_human_review:
            return dict(status='human_review',score=None,reason=output.ai_feedback or 'Company requested review')
    else:raise UnsupportedInput('Unknown adapter')
    grade=GradingRecord(grader_input=request,grader_output=grade).grader_output
    return dict(status='direct',score=str(grade.total_score),grading=grade.model_dump(mode='json'))
