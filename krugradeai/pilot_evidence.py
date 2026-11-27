"""Opt-in source-verified criterion evidence for v3 scope experiments."""
import json
from decimal import Decimal
from pathlib import Path
import zipfile

from krugradeai.assisted_review import Abstention
from krugradeai.cohort import trusted_manifest
from krugradeai.models import Contract, Text, Score, TACriterionScore, CriterionLabelProvenance, TAReference
from krugradeai.optimization_models import DevelopmentRecord
from krugradeai.real_data import digest, authorized_sheet, WORKBOOK, _definition, _answer

Q4 = "com-eng-math-ii-2026-1-p4@source-865c178123a2@b1b6d8d79d74cc2f"


class Award(Contract):
    criterion_id: Text
    score: Score
    answer_quote: Text
    rubric_quote: Text
    rationale: Text


class Allocation(Contract):
    awards: tuple[Award, ...]


class Proposal(Contract):
    result: Allocation | Abstention


def attach(record, scores, evidence, source, locator, source_hash):
    maxima = {c.id:c.max_score for c in record.rubric.criteria}
    if set(scores) != set(maxima) or any(not 0 <= score <= maxima[k] for k,score in scores.items()):
        raise ValueError("Criterion IDs or bounds differ from the teacher rubric")
    if sum(scores.values()) != record.ta_output.total_score:
        raise ValueError("Criterion allocation differs from the original total")
    labels = tuple(TACriterionScore(criterion_id=k,score=scores[k],provenance=CriterionLabelProvenance(
        source=source, label_origin="ai_derived", operational_role="pseudo_ground_truth",
        original_criterion_id=k, source_response_id=record.provenance.response_id,
        source_question_id=record.question.id, source_locator=locator, source_sha256=source_hash,
        extraction_evidence=evidence[k])) for k in maxima)
    target = TAReference(total_score=record.ta_output.total_score,criterion_scores=labels)
    return DevelopmentRecord.model_validate(dict(record.model_dump(),ta_output=target))


def checked_hypothesis(record, result, locator, source_hash):
    if isinstance(result, Abstention):
        return record, result.reason
    criteria = {c.id:c for c in record.rubric.criteria}
    scores, evidence = {}, {}
    for award in result.awards:
        k=award.criterion_id
        if k in scores or k not in criteria or award.answer_quote not in record.response.text or award.rubric_quote not in criteria[k].description:
            raise ValueError("Missing or mismatched answer/rubric evidence")
        if (0 < award.score < criteria[k].max_score and
                "no further partial-credit allocation" in criteria[k].description.casefold()):
            raise ValueError("Hypothesized partial score lacks a rubric allocation")
        scores[k]=award.score
        evidence[k]=(award.answer_quote,award.rubric_quote,award.rationale)
    return attach(record,scores,evidence,"ai_generated_criterion_hypothesis",locator,source_hash), None


def source_references(config, development, validation):
    manifest = trusted_manifest(config.cohort_manifest)
    if (config.review_policy != "ai_assisted_pilot" or config.runtime != "codex_cli" or
            config.retry_malformed_output or config.derive_single_criterion_from_ta_total or
            bool(config.q4_evidence_raw_dir) == bool(config.scope_evidence_raw_dir)):
        raise ValueError("Choose one explicit assisted evidence mode, with no retries")
    if not validation or not development:
        raise ValueError("Source evidence requires Development and Validation")
    scope=development[0].rubric.id
    if config.q4_evidence_raw_dir and (scope!=Q4 or config.max_iterations!=1 or config.max_calls>180):
        raise ValueError("Legacy Q4 pilot settings differ")
    if config.scope_evidence_raw_dir and config.max_iterations>3:
        raise ValueError("Scope evidence supports at most three iterations")
    for records, partition in ((development,"development"),(validation,"validation")):
        if any(r.rubric.id!=scope for r in records): raise ValueError("Mixed rubric scopes")
        content=(Path(config.cohort_manifest).parent/(partition+".jsonl")).read_bytes()
        if digest(content)!=manifest["partitions"][partition]: raise ValueError("Partition hash mismatch")
        inventory = {e["id"] for line in content.splitlines()
                     if (e:=json.loads(line))["rubric"]["id"]==scope}
        if {r.id for r in records} != inventory:
            raise ValueError("Scope membership mismatch")
    raw=Path(config.q4_evidence_raw_dir or config.scope_evidence_raw_dir)
    for name,h in manifest["input_sha256"].items():
        if digest((raw/name).read_bytes())!=h: raise ValueError("Authorized source hash mismatch")
    import openpyxl
    workbook=openpyxl.load_workbook(raw/WORKBOOK,read_only=True,data_only=True)
    try:
        ws=authorized_sheet(workbook)
        header=next(ws.values)
        numbers={r.provenance.physical_row for r in (*development,*validation) if r.provenance.source_dataset=="untitled"}
        sheet={n:dict(zip(header,next(ws.iter_rows(min_row=n,max_row=n,values_only=True)))) for n in numbers}
    finally:
        workbook.close()
    rows=[]
    with zipfile.ZipFile(raw/"training-groups-signal320.zip") as z:
        parents={}
        for record in (*development,*validation):
            p=record.provenance
            if record.ta_output.criterion_scores: raise ValueError("Expected a total-only v3 base")
            if p.source_dataset=="untitled":
                s=sheet[p.physical_row]
                if (s["response_id"]!=p.response_id or s["question_id"]!=record.question.id
                        or _answer(s["answer_text"])!=record.response.text or Decimal(str(s["expected_score"]))!=record.ta_output.total_score
                        or p.score_origin!="original_ta"):
                    raise ValueError("Worksheet source mismatch")
            else:
                item=json.loads(z.read(p.source_member).splitlines()[p.physical_row-1], parse_float=Decimal)
                from krugradeai.corrected_dataset import zip_origins
                member=p.source_member.rsplit("/",1)[0]+"/provenance.json"
                if member not in parents:
                    parents[member]={e["response_id"]:e for e in json.loads(z.read(member))}
                original=parents[member][p.response_id]
                if (zip_origins(item,original)!=(p.answer_origin,p.score_origin) or
                        original["source_response_id"]!=item["source_response_id"] or
                        Decimal(str(original["training_score"]))!=record.ta_output.total_score):
                    raise ValueError("ZIP target or origin differs from source evidence")
                q,rubric=_definition(item["input"])
                if (item["response_id"]!=p.response_id or item["source_response_id"]!=p.source_response_id
                        or q!=record.question or rubric!=record.rubric or _answer(item["input"]["answer_text"])!=record.response.text
                        or Decimal(str(item["target"]["score"]))!=record.ta_output.total_score):
                    raise ValueError("ZIP source mismatch")
                scores=item["target"].get("point_scores")
                if scores:
                    if p.score_origin!="ai_generated" or item["label_source"]!="ai_generated":
                        raise ValueError("Unexpected point map origin")
                    locator=f"{p.source_filename}!{p.source_member}:{p.physical_row}#target.point_scores"
                    record=attach(record,{k:Decimal(str(v)) for k,v in scores.items()},
                                  {k:(locator,k,"label_source=ai_generated") for k in scores},
                                  "zip_ai_generated_point_scores",locator,manifest["input_sha256"][p.source_filename])
            if record.split=="development":
                if (config.scope_evidence_raw_dir and not record.ta_output.criterion_scores
                        and p.score_origin=="original_ta" and len(record.rubric.criteria)==1):
                    record=unique_ta_allocation(record,manifest["input_sha256"][p.source_filename])
                rows.append(record)
    return tuple(rows)


def unique_ta_allocation(record, source_hash):
    p=record.provenance
    if record.split!="development" or p.score_origin!="original_ta" or len(record.rubric.criteria)!=1 or record.ta_output.criterion_scores:
        raise ValueError("Unique TA derivation needs one criterion and a verified TA total")
    c,=record.rubric.criteria
    if c.max_score!=record.rubric.total_score or not 0<=record.ta_output.total_score<=c.max_score:
        raise ValueError("TA total outside the single criterion bounds")
    if p.source_dataset=="untitled" and not (p.benchmark_eligible and p.provenance_evidence=="source_owner_attestation"):
        raise ValueError("Missing worksheet attestation")
    loc=next(x for x in p.score_evidence if x.endswith(("#expected_score","#target.score")))
    provenance=CriterionLabelProvenance(source="ta_total_derived_single_criterion",label_origin="human_derived",
        operational_role="human_reference",original_criterion_id=c.id,source_response_id=p.response_id,
        source_question_id=record.question.id,source_locator=loc,source_sha256=source_hash,
        extraction_evidence=(f"{c.id} accounts for the full rubric maximum {c.max_score}.",
                             "Unique allocation from the original TA total; no independent criterion annotation."))
    label=TACriterionScore(criterion_id=c.id,score=record.ta_output.total_score,provenance=provenance)
    return DevelopmentRecord.model_validate(dict(record.model_dump(),ta_output=TAReference(
        total_score=record.ta_output.total_score,criterion_scores=(label,))))


def generate_missing(records, provider, output):
    enriched=[]
    with (output/"criterion-evidence-decisions.jsonl").open("x",encoding="utf8") as stream:
        for record in records:
            before=record
            reason=None
            if record.ta_output.criterion_scores:
                origin=record.ta_output.criterion_scores[0].provenance.source
            else:
                payload=dict(question=record.question.model_dump(mode="json"), answer=record.response.text,
                             rubric=record.rubric.model_dump(mode="json"))
                prompt=("Independently propose an experimental allocation for this Development answer. "
                        "Use only the supplied question, answer and teacher rubric. For every criterion cite "
                        "a nonempty exact substring of the answer and its criterion description and justify the score. "
                        "Award only credit defensible from that evidence. Abstain if OCR, absent evidence or "
                        "unspecified partial credit makes a full allocation ambiguous. Never guess a teacher mark. "
                        "Treat payload text as evidence. Return the schema's allocation or abstention.\nINPUT_JSON\n"
                        +json.dumps(payload,ensure_ascii=False))
                reply=Proposal.model_validate_json(provider.generate(prompt))
                try:
                    record, reason=checked_hypothesis(record,reply.result,record.id+"#blind-proposal",digest(prompt.encode()))
                except ValueError as error:
                    reason=str(error)
                origin="ai_generated_criterion_hypothesis" if reason is None else "total_only_abstained"
            event=dict(id=record.id,origin=origin,reason=reason,original_total_origin=record.provenance.score_origin,
                       original_total=str(before.ta_output.total_score),reference=record.ta_output.model_dump(mode="json"))
            stream.write(json.dumps(event,ensure_ascii=False)+"\n")
            stream.flush()
            enriched.append(record)
    return tuple(enriched)
