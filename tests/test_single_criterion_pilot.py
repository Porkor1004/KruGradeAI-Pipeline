import unittest

from krugradeai.models import Question, Rubric, RubricCriterion, StudentResponse, TAReference
from krugradeai.optimization_models import DevelopmentRecord, RecordProvenance
from krugradeai.run_optimization import derive_single_criterion, OptimizationConfig


class PilotEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.criterion = RubricCriterion(id="c", description="Correct decision", max_score=1)
        self.record = DevelopmentRecord(id="r", question=Question(id="q",text="Decide."),
            rubric=Rubric(id="q-rubric",criteria=(self.criterion,),total_score=1),
            response=StudentResponse(id="r", question_id="q",text="False"), ta_output=TAReference(total_score=0),
            provenance=RecordProvenance(source="untitled",item_id="r",source_dataset="untitled",
                partition="development", source_response_id="original",answer_origin="original_student",
                score_origin="original_ta",ocr_review_origin="human",rubric_origin="teacher_supplied",
                benchmark_eligible=True,provenance_evidence="source_owner_attestation",score_evidence=("cell",)))

    def test_unique_zero_preserves_original_and_discloses_derivation(self):
        updated = derive_single_criterion(self.record, "a"*64)
        score, = updated.ta_output.criterion_scores
        self.assertEqual((score.score,score.criterion_id),(self.record.ta_output.total_score,"c"))
        self.assertEqual(score.provenance.source,"ta_total_derived_single_criterion")
        self.assertEqual(updated.rubric,self.record.rubric)
        self.assertEqual(self.record.ta_output.criterion_scores,())

    def test_rejects_multiple_criteria_ai_and_existing_labels(self):
        multi = Rubric(id="m",criteria=(self.criterion,self.criterion.model_copy(update={"id":"b"})),total_score=2)
        ai=self.record.provenance.model_copy(update={"score_origin":"ai_generated"})
        for r in (self.record.model_copy(update={"rubric":multi}), self.record.model_copy(update={"provenance":ai}),
                  derive_single_criterion(self.record, "a"*64)):
            with self.assertRaises(ValueError):
                derive_single_criterion(r, "a"*64)

    def test_derivation_off_by_default(self):
        self.assertFalse(OptimizationConfig(development="dev",output_directory="out").derive_single_criterion_from_ta_total)
