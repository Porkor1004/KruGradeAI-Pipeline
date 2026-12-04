"""Metadata policy tests; no new student answers or labels are generated."""
import unittest


class EligibilityPolicyTests(unittest.TestCase):
    def owner(self):
        return dict(source_dataset='untitled',worksheet='usable-319',answer_origin='original_student',
            score_origin='original_ta',label_origin='human_derived',ocr_review_origin='human',
            provenance_evidence='source_owner_attestation',benchmark_eligible=True,
            benchmark_evidence=['authorized-usable-319-v3'],missing_evidence=['row-level OCR reviewer'],
            score_evidence=['source#expected_score'],rubric_origin='teacher_supplied')

    def test_named_reviewer_gap_is_not_missing_review(self):
        from krugradeai.benchmark_eligibility import evidence_decision
        p=self.owner();before=dict(p)
        decision=evidence_decision(p,['P3-1'])
        self.assertTrue(decision['eligible']);self.assertIn('A',decision['cohorts'])
        self.assertEqual(p,before)

    def test_visual_scope_stays_blocked_even_with_attestation(self):
        from krugradeai.benchmark_eligibility import evidence_decision
        for criteria in (['P1-representations'],['P7.2-1'],['unknown']):
            self.assertFalse(evidence_decision(self.owner(),criteria)['eligible'])

    def test_other_missing_evidence_cannot_be_overridden(self):
        from krugradeai.benchmark_eligibility import evidence_decision
        p=self.owner();p['missing_evidence'].append('missing image')
        self.assertFalse(evidence_decision(p,['P3-1'])['eligible'])

    def test_ai_reference_is_proxy_and_never_ta_cohort(self):
        from krugradeai.benchmark_eligibility import evidence_decision
        p=dict(source_dataset='zip',answer_origin='ai_augmented',score_origin='ai_generated',
            label_origin='ai_derived',generation_kind='inferred_spans',ocr_review_origin='ai',
            missing_evidence=[],score_evidence=['source#target.score'],rubric_origin='teacher_supplied')
        decision=evidence_decision(p,['P4-1'])
        self.assertTrue(decision['eligible']);self.assertEqual(decision['cohorts'],['B'])
        self.assertEqual(decision['reference_status'],'ai_proxy')
        p['generation_kind']='assumed_transcription'
        self.assertFalse(evidence_decision(p,['P4-1'])['eligible'])

    def test_original_ta_with_only_ai_ocr_remains_unverified(self):
        from krugradeai.benchmark_eligibility import evidence_decision
        p=self.owner();p.update(source_dataset='zip',ocr_review_origin='ai',benchmark_eligible=False)
        self.assertFalse(evidence_decision(p,['P3-1'])['eligible'])

    def test_cohort_report_reuses_outputs_and_separates_proxy_reference(self):
        from krugradeai.benchmark_preparation import cohort_reports
        rows=[dict(id='a',subject='fixture',rubric={'id':'r','total_score':'2'},
            ta_output={'total_score':'1'},provenance={'score_origin':'original_ta','label_origin':'human_derived'},
            source_metadata={'benchmark_eligibility':{'cohorts':['A','B']}}),
            dict(id='b',subject='fixture',rubric={'id':'r','total_score':'2'},
            ta_output={'total_score':'1'},provenance={'score_origin':'ai_generated','label_origin':'ai_derived'},
            source_metadata={'benchmark_eligibility':{'cohorts':['B']}})]
        outcomes=[dict(record_id='a',variant='m',status='direct',score='1'),
                  dict(record_id='b',variant='m',status='invalid',score=None)]
        result=cohort_reports(rows,outcomes,[],['m'])
        self.assertEqual(result['A']['record_count'],1);self.assertEqual(result['B']['record_count'],2)
        self.assertEqual(result['B']['models']['m']['metrics']['overall']['accuracy_denominator'],1)
        self.assertEqual(result['B']['models']['m']['metrics']['overall']['mae'],'0')
        self.assertEqual(result['B']['additional_inference_calls'],0)


if __name__=='__main__':unittest.main()
