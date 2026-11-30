"""All keys and HTTP responses here are artificial test fixtures."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class EvaluationTransportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def response(self,**changes):
        data=dict(id='fixture-request',model='test/model',provider='FixtureProvider',
            choices=[dict(finish_reason='stop',message={'content':json.dumps({'result':{'human_review_required':True,'review_reason':'Missing visual evidence'}})})],
            usage=dict(prompt_tokens=11,completion_tokens=7,total_tokens=18,cost=.0002))
        data.update(changes);return data

    def provider(self,transport=None,**kwargs):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        return EvaluationOpenRouterProvider(model='test/model',settings={'mode':'evaluation'},
            transport=transport or (lambda *a:self.response()),credential_loader=lambda:'fixture-secret',
            invocation_log=self.root/'calls.jsonl',**kwargs)

    def test_structured_payload_preserves_prompt_and_disables_fallback(self):
        p=self.provider();p.system_prompt='EXACT\n';body=p.payload('EXACT\n\nRUNTIME_INPUT_JSON\n{}')
        self.assertEqual(body['messages'][0],{'role':'system','content':'EXACT\n'})
        self.assertEqual(body['model'],'test/model');self.assertFalse(body['provider']['allow_fallbacks'])
        self.assertTrue(body['provider']['require_parameters']);self.assertNotIn('models',body)
        self.assertEqual(body['response_format']['type'],'json_schema')

    def test_metadata_and_review_output(self):
        p=self.provider();result=json.loads(p.generate('input'))
        self.assertTrue(result['human_review_required']);self.assertEqual(p.effective_model,'test/model')
        self.assertEqual(p.last_provider,'FixtureProvider');self.assertEqual(p.last_request_id,'fixture-request')
        self.assertEqual(p.last_usage['total_tokens'],18);self.assertEqual(p.last_cost_usd,'0.0002')
        self.assertGreaterEqual(p.last_latency_seconds,0)

    def test_usage_and_cost_are_optional_not_zero(self):
        p=self.provider(lambda *a:self.response(usage=None));p.generate('input')
        self.assertIsNone(p.last_usage);self.assertIsNone(p.last_cost_usd)

    def test_mismatched_and_missing_model_fail_without_retry(self):
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        for model in ['different/model',None]:
            calls=[];p=self.provider(lambda *a:(calls.append(a) or self.response(model=model)))
            with self.assertRaises(OpenRouterEvaluationError):p.generate('input')
            self.assertEqual(len(calls),1);self.assertIsNone(p.effective_model)

    def test_invalid_duplicate_and_incomplete_json(self):
        from krugradeai.openrouter_evaluation import OpenRouterResponseError
        for text in ['not json','{"result":1,"result":2}','{"result":{"total_score":NaN}}']:
            r=self.response();r['choices'][0]['message']['content']=text
            p=self.provider(lambda *a:r)
            with self.assertRaises(OpenRouterResponseError):p.generate('input')
            self.assertEqual(p.last_cost_usd,'0.0002')

    def test_secret_echo_never_reaches_logs_or_return_value(self):
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        r=self.response(provider='fixture-secret');r['choices'][0]['message']['content']='fixture-secret'
        p=self.provider(lambda *a:r)
        with self.assertRaises(OpenRouterEvaluationError) as caught:p.generate('input')
        self.assertNotIn('fixture-secret',str(caught.exception))
        self.assertNotIn('fixture-secret',(self.root/'calls.jsonl').read_text())

    def test_credentials_lazy_environment_precedence(self):
        from krugradeai.openrouter_evaluation import evaluation_key
        p=self.root/'.env';p.write_text('OPENROUTER_API_KEY=fixture-file\n')
        self.assertEqual(evaluation_key(p,env={'OPENROUTER_API_KEY':'fixture-env'}),'fixture-env')
        self.assertEqual(evaluation_key(p,env={}),'fixture-file')
        with patch('krugradeai.openrouter_evaluation.evaluation_key',side_effect=AssertionError('no credential read')):
            from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
            p=EvaluationOpenRouterProvider(model='test/model',settings={'mode':'evaluation'})
            p.payload('input')

    def test_http_auth_rate_limit_no_retry_and_no_error_body_leak(self):
        from urllib.error import HTTPError
        from krugradeai.openrouter_evaluation import chat_request,OpenRouterEvaluationError
        for code,category in [(401,'authentication'),(403,'authentication'),(429,'rate_limit'),(404,'unavailable_route')]:
            with patch('krugradeai.openrouter_evaluation.build_opener') as opener:
                opener.return_value.open.side_effect=HTTPError('https://example.invalid',code,'fixture-secret',{},None)
                with self.assertRaises(OpenRouterEvaluationError) as caught:chat_request({},'fixture-secret',120)
                self.assertEqual(caught.exception.stage,category);self.assertNotIn('fixture-secret',str(caught.exception))
                self.assertEqual(opener.return_value.open.call_count,1)

    def test_evaluation_config_does_not_read_private_dotenv(self):
        from krugradeai.evaluation_config import load_config
        p=self.root/'pilot.json';p.write_text(json.dumps(dict(dataset='data.jsonl',split='development',provider='openrouter',openrouter={'mode':'evaluation','key_file':'.env'},prompts=[{'name':'a','file':'prompt.txt'}])))
        with patch('krugradeai.evaluation_config.environment',side_effect=AssertionError('dotenv must not be loaded')):
            c=load_config(p,env={})
        self.assertEqual(c.provider,'openrouter')

    def test_mocked_two_model_comparison_identical_inputs(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        data=self.root/'data.jsonl';data.write_text(json.dumps(row(1,'development'))+'\n')
        prompt=self.root/'prompt.txt';prompt.write_text('EXACT FROZEN')
        config=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',openrouter={'mode':'evaluation'},experiment_type='model_comparison',model='test/a',max_calls=2,output_directory=str(self.root/'runs'),prompts=[{'name':'a','file':str(prompt),'model':'test/a'},{'name':'b','file':str(prompt),'model':'test/b'}])
        bodies=[]
        def transport(body,key,timeout):
            bodies.append(body);r=self.response(model=body['model']);r['choices'][0]['message']['content']=json.dumps({'result':{'criterion_scores':[{'criterion_id':'c','score':'1','rationale':'Evidence'}],'total_score':'1','overall_feedback':'Correct'}});return r
        with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch('krugradeai.openrouter_evaluation.chat_request',side_effect=transport):
            result=run(config,live=True,authorize_external_data=True)
        self.assertEqual(len(bodies),2);self.assertEqual(bodies[0]['messages'],bodies[1]['messages'])
        self.assertEqual(result['metrics']['a']['overall']['mae'],'0')
        self.assertEqual(result['usage_by_variant']['a']['actual_cost_usd'],'0.0002')
        self.assertNotIn('fixture-secret',''.join(p.read_text() for p in (self.root/'runs').rglob('*.json')))

    def test_human_pilot_rejects_ai_scores_and_wrong_count(self):
        from krugradeai.openrouter_benchmark import validate_pilot
        from types import SimpleNamespace
        c=SimpleNamespace(provider='openrouter',split='development',max_calls=10,timeout_seconds=120,
            experiment_type='model_comparison',auto_retry=False,role_settings={})
        variants=[{'requested_model':m,'prompt_sha256':'449769f78905c5f93f7b50a7339ea75e93a36e103f257294cc86f177b90722a4','adapter':'canonical_v1','source':'same-file'} for m in ['google/gemini-3.8-flash','z-ai/glm-5.3-flash']]
        provenance=dict(answer_origin='original_student',score_origin='original_ta',ocr_review_origin='human',benchmark_eligible=True,label_origin='human_derived')
        rows=[dict(id=str(i),split='development',provenance=dict(provenance)) for i in range(5)]
        validate_pilot(c,rows,variants)
        with self.assertRaises(ValueError):validate_pilot(c,rows[:4],variants)
        rows[0]['provenance']['score_origin']='ai_generated'
        with self.assertRaises(ValueError):validate_pilot(c,rows,variants)

    def test_missing_cost_not_complete_accounting(self):
        from krugradeai.evaluation_runner import usage_summary
        s=usage_summary([dict(usage={'prompt_tokens':1,'completion_tokens':1,'total_tokens':2},cost_usd=None)])
        self.assertFalse(s['complete_accounting']);self.assertIsNone(s['actual_cost_usd'])

    def test_partial_token_metadata_is_preserved_without_imputing_zero(self):
        from krugradeai.evaluation_runner import usage_summary
        p=self.provider(lambda *a:self.response(usage={'prompt_tokens':11,'cost':.0002}))
        p.generate('input')
        self.assertEqual(p.last_usage['prompt_tokens'],11)
        self.assertIsNone(p.last_usage['completion_tokens'])
        summary=usage_summary([dict(usage=p.last_usage,cost_usd=p.last_cost_usd)])
        self.assertFalse(summary['complete_accounting'])
        self.assertEqual(summary['prompt_tokens'],11)
        self.assertIsNone(summary['completion_tokens'])

    def test_explicit_legacy_subject_keeps_dataset_bytes_unchanged(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig,load_records
        original=row(1,'development');original.pop('subject',None)
        source=self.root/'legacy.jsonl';source.write_text(json.dumps(original)+'\n')
        before=source.read_bytes()
        c=EvaluationConfig(dataset=str(source),dataset_subject='Signals and Systems',split='development',
            provider='mock',prompts=[{'name':'a','file':'unused.txt'}])
        rows,_=load_records(c)
        self.assertEqual(rows[0]['subject'],'Signals and Systems')
        self.assertEqual(source.read_bytes(),before)

if __name__=='__main__':unittest.main()
