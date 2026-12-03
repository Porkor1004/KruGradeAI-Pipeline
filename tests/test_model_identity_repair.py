import json
import unittest
from unittest.mock import patch


class IdentityRepairTests(unittest.TestCase):
    def fixture(self):
        from test_controlled_smoke import ControlledSmokeTests
        f=ControlledSmokeTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        return f

    def test_only_authorized_canonical_identity_is_accepted(self):
        from krugradeai import openrouter_evaluation as m
        self.assertTrue(hasattr(m,'verify_model_identity'))
        for reported in ['google/gemini-4-argon','google/gemini-4-argon-20261013']:
            self.assertEqual(m.verify_model_identity('google/gemini-4-argon',reported),'google/gemini-4-argon-20261013')
        for reported in [None,'google/gemini-4-argon-20261014','google/gemini-4-argon-20261013-extra']:
            with self.assertRaises(Exception):m.verify_model_identity('google/gemini-4-argon',reported)

    def test_canonical_generation_metadata_accepts_same_model(self):
        f=self.fixture();p=f.provider();f.snapshots[1]['model']='google/gemini-4-argon-20261013'
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=f.snapshots):
            self.assertTrue(json.loads(p.generate('input 0'))['human_review_required'])
        self.assertEqual(p.effective_model,'google/gemini-4-argon-20261013')

    def test_invalid_json_remains_root_cause_when_metadata_also_fails(self):
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        f=self.fixture();p=f.provider();f.response['choices'][0]['message']['content']='not json'
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=[f.snapshots[0]]+[OpenRouterEvaluationError('metadata_http_404')]*5),patch('krugradeai.openrouter_evaluation.time.sleep'):
            with self.assertRaises(Exception) as caught:p.generate('input 0')
        self.assertEqual(caught.exception.stage,'invalid_grading_json')
        self.assertIn('metadata_http_404',p.last_failures)
        self.assertTrue(list(f.root.glob('response-*.json')))  # Inspected malformed output is now retained for recovery.

    def test_escaped_secret_in_output_is_never_retained(self):
        f=self.fixture();p=f.provider()
        escaped=''.join('\\u%04x'%ord(c) for c in 'fixture-secret')
        f.response['choices'][0]['message']['content']='{"result":{"human_review_required":true,"review_reason":"'+escaped+'"}}'
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=f.snapshots):
            with self.assertRaises(Exception):p.generate('input 0')
        self.assertFalse(list(f.root.glob('response-*.json')))

    def test_incomplete_and_schema_invalid_have_specific_categories(self):
        for change,expected in [('length','incomplete_output'),('schema','grading_schema_invalid')]:
            f=self.fixture();p=f.provider()
            if change=='length':f.response['choices'][0]['finish_reason']='length'
            else:f.response['choices'][0]['message']['content']='{"result":{"total_score":-1}}'
            with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=f.snapshots):
                with self.assertRaises(Exception) as caught:p.generate('input 0')
            self.assertEqual(caught.exception.stage,expected)

    def test_generation_cost_mismatch_has_specific_category(self):
        f=self.fixture();p=f.provider();f.snapshots[1]['total_cost']=.5
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=f.snapshots):
            with self.assertRaises(Exception) as caught:p.generate('input 0')
        self.assertEqual(caught.exception.stage,'generation_cost_mismatch')

    def test_response_evidence_survives_long_windows_run_directory(self):
        f=self.fixture();f.root=f.root/('x'*(165-len(str(f.root))-1));f.root.mkdir()
        p=f.provider()
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=f.snapshots):
            p.generate('input 0')
        self.assertTrue(list(f.root.glob('response-*.json')))
