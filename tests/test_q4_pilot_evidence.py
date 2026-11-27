import unittest
from decimal import Decimal
from krugradeai.models import Question, Rubric, RubricCriterion, StudentResponse, TAReference
from krugradeai.optimization_models import DevelopmentRecord, RecordProvenance
from krugradeai.pilot_evidence import Allocation, Award, checked_hypothesis, Abstention

class Q4HypothesisTests(unittest.TestCase):
    def setUp(self):
        q=Question(id="q",text="Find both parts.")
        self.r=DevelopmentRecord(id="r",question=q,rubric=Rubric(id="rubric",total_score=2,criteria=(
            RubricCriterion(id="a",description="part A",max_score=1),
            RubricCriterion(id="b",description="part B",max_score=1))),
            response=StudentResponse(id="r",question_id="q",text="A only"),
            ta_output=TAReference(total_score=1),provenance=RecordProvenance(
                source="fixture",item_id="r",response_id="r",score_origin="original_ta"))
        self.awards=[Award(criterion_id=k,score=v,answer_quote="A only",rubric_quote=desc,rationale="synthetic evidence")
                     for k,v,desc in [("a",1,"part A"),("b",0,"part B")]]

    def check(self,awards):
        return checked_hypothesis(self.r,Allocation(awards=awards),"synthetic","a"*64)[0]

    def test_provenance_keeps_separate_ai_criteria_and_ta_total(self):
        result=self.check(self.awards)
        self.assertEqual(self.r.ta_output.criterion_scores,())
        self.assertEqual(result.rubric,self.r.rubric)
        self.assertEqual(result.provenance.score_origin,"original_ta")
        self.assertTrue(all(c.provenance.label_origin=="ai_derived" for c in result.ta_output.criterion_scores))
        self.assertTrue(all(c.provenance.source=="ai_generated_criterion_hypothesis" for c in result.ta_output.criterion_scores))

    def test_invalid_or_unsupported_allocations_rejected(self):
        for change in (dict(score=Decimal(0)),dict(score=Decimal(2)),dict(answer_quote="absent"),
                       dict(rubric_quote="absent"),dict(criterion_id="b")):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.check([self.awards[0].model_copy(update=change),self.awards[1]])
        with self.assertRaises(ValueError): self.check(self.awards[:1])

    def test_abstention_keeps_total_only_record(self):
        result,reason=checked_hypothesis(self.r,Abstention(abstain=True,reason="ambiguous"),"x","a"*64)
        self.assertEqual(result,self.r)
        self.assertEqual(reason,"ambiguous")

    def test_unique_zip_ta_allocation_requires_single_criterion(self):
        from krugradeai.pilot_evidence import unique_ta_allocation
        from krugradeai.models import Rubric
        with self.assertRaises(ValueError):
            unique_ta_allocation(self.r,"a"*64)
        p=self.r.provenance.model_copy(update={"source_dataset":"zip","score_evidence":("member:1#target.score",)})
        r=self.r.model_copy(update={"rubric":Rubric(id="one",criteria=(self.r.rubric.criteria[0],),total_score=1),"provenance":p})
        label,=unique_ta_allocation(r,"a"*64).ta_output.criterion_scores
        self.assertEqual(label.score,r.ta_output.total_score)
        self.assertEqual(label.provenance.source,"ta_total_derived_single_criterion")
        with self.assertRaises(ValueError):
            unique_ta_allocation(r.model_copy(update={"provenance":p.model_copy(update={"score_origin":"ai_generated"})}),"a"*64)

    def test_new_review_policy_keeps_original_single_iteration_guard(self):
        from krugradeai.optimization import OptimizationLoop
        args=dict(grader=None,reflector=None,refiner=None,max_iterations=3)
        self.assertEqual(OptimizationLoop(**args,review_policy="supported_evidence_only").max_iterations,3)
        with self.assertRaises(ValueError):
            OptimizationLoop(**args,review_policy="exclude_reviewed_records")
