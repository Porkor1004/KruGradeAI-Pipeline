import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class OpenRouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.env=self.root/'.env'
        self.env.write_text('OPENROUTER_API_KEY=secret-test-key\n')

    def settings(self,**kw):
        from krugradeai.openrouter_provider import OpenRouterSettings
        data=dict(key_file=str(self.env),budget_directory=str(self.root/'budget'),max_calls=20,
                  max_cost_usd='0.20',max_tokens=64,prompt_price_per_million='0.1',completion_price_per_million='1')
        data.update(kw);return OpenRouterSettings(**data)

    def provider(self,transport,**kw):
        from krugradeai.openrouter_provider import OpenRouterProvider
        return OpenRouterProvider(model='test/model',settings=self.settings(**kw),transport=transport,
            timeout_seconds=20,reasoning_effort='low',invocation_log=self.root/'calls.jsonl')

    def response(self,**kw):
        data=dict(id='generation-id',model='test/model',provider='TestProvider',
            choices=[dict(finish_reason='stop',message={'content':'{"ok":true}'})],
            usage=dict(prompt_tokens=10,completion_tokens=5,total_tokens=15,cost=0.00001,is_byok=False))
        data.update(kw);return data

    def transport(self,response=None,remaining=.2):
        def call(method,path,body,key,timeout):
            self.assertEqual(key,'secret-test-key')
            if path=='/key':return {'data':{'limit':.2,'limit_remaining':remaining,'limit_reset':None}}
            self.calls.append(body)
            if isinstance(response,Exception):raise response
            return response or self.response()
        self.calls=[];return call

    def test_transport_payload_and_usage(self):
        p=self.provider(self.transport());raw=p.generate('input')
        self.assertEqual(raw,'{"ok":true}');self.assertEqual(len(self.calls),1)
        body=self.calls[0];self.assertEqual(body['model'],'test/model')
        self.assertFalse(body['provider']['allow_fallbacks']);self.assertTrue(body['provider']['require_parameters'])
        self.assertEqual(body['provider']['max_price']['request'],0)
        self.assertEqual(p.last_usage['cost_usd'],'0.00001')
        self.assertNotIn('secret-test-key',(self.root/'calls.jsonl').read_text())

    def test_uncapped_key_blocks_before_inference(self):
        from krugradeai.openrouter_provider import BudgetError
        p=self.provider(self.transport(remaining=None))
        with self.assertRaises(BudgetError):p.generate('input')
        self.assertEqual(self.calls,[])

    def test_missing_cost_halts_next_request(self):
        from krugradeai.openrouter_provider import BudgetError,OpenRouterError
        response=self.response();response['usage'].pop('cost')
        p=self.provider(self.transport(response))
        with self.assertRaises(OpenRouterError):p.generate('input')
        with self.assertRaises(BudgetError):p.generate('input')
        self.assertEqual(len(self.calls),1)

    def test_no_retry_and_unknown_cost_latches(self):
        from krugradeai.openrouter_provider import BudgetError,OpenRouterError
        p=self.provider(self.transport(RuntimeError('secret-test-key')))
        with self.assertRaises(OpenRouterError) as caught:p.generate('input')
        self.assertNotIn('secret-test-key',str(caught.exception))
        with self.assertRaises(BudgetError):p.generate('input')
        self.assertEqual(len(self.calls),1)

    def test_call_budget_shared_across_instances(self):
        from krugradeai.openrouter_provider import BudgetError
        transport=self.transport();p=self.provider(transport,max_calls=1);p.generate('input')
        q=self.provider(transport,max_calls=1)
        with self.assertRaises(BudgetError):q.generate('input')
        self.assertEqual(len(self.calls),1)

    def test_model_mismatch_never_substituted(self):
        from krugradeai.openrouter_provider import OpenRouterError
        p=self.provider(self.transport(self.response(model='different')))
        with self.assertRaises(OpenRouterError):p.generate('input')
        self.assertIsNone(p.effective_model)

    def test_exact_system_prompt_preserved(self):
        p=self.provider(self.transport());p.system_prompt='\nEXACT ORIGINAL\n'
        p.generate('\nEXACT ORIGINAL\n\nRUNTIME_INPUT_JSON\n{}')
        self.assertEqual(self.calls[0]['messages'][0]['content'],'\nEXACT ORIGINAL\n')

    def test_synthetic_context_bound(self):
        p=self.provider(self.transport(remaining=None),synthetic_only=True,context_length=10000,max_calls=1)
        p.generate('Reply with JSON {"ok":true}.')
        self.assertEqual(len(self.calls),1)

    def test_spend_reservation_rejected(self):
        from krugradeai.openrouter_provider import BudgetError
        p=self.provider(self.transport(),max_cost_usd='.000001')
        with self.assertRaises(BudgetError):p.generate('large input')
        self.assertEqual(self.calls,[])

    def test_actual_cost_exceeding_reservation_halts(self):
        from krugradeai.openrouter_provider import OpenRouterError,BudgetError
        response=self.response();response['usage']['cost']=.1
        p=self.provider(self.transport(response))
        with self.assertRaises(OpenRouterError):p.generate('input')
        with self.assertRaises(BudgetError):p.generate('input')

    def test_nonfinite_cost_rejected(self):
        from krugradeai.openrouter_provider import OpenRouterError
        response=self.response();response['usage']['cost']='NaN'
        with self.assertRaises(OpenRouterError):self.provider(self.transport(response)).generate('input')

    def test_private_key_not_config_value(self):
        s=self.settings();self.assertNotIn('secret-test-key',s.model_dump_json())

    def test_pilot_requires_authorization_without_network(self):
        from krugradeai.openrouter_pilot import execute
        with self.assertRaises(ValueError):execute(self.root/'missing.json',authorized=False)

    def test_real_evaluation_authorization_and_usage(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        data=self.root/'data.jsonl';data.write_text(json.dumps(row(1,'development'))+'\n')
        prompt=self.root/'prompt.txt';prompt.write_text('EXACT PROMPT')
        config=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',model='test/model',
            prompts=[dict(name='ours',file=str(prompt))],output_directory=str(self.root/'runs'),openrouter=self.settings())
        with patch('krugradeai.openrouter_provider.request_json') as mocked:
            with self.assertRaises(ValueError):run(config,live=True)
            mocked.assert_not_called()
        response=self.response();response['choices'][0]['message']['content']=json.dumps({'result':{'criterion_scores':[{'criterion_id':'c','score':'1','rationale':'Evidence'}],'total_score':'1','overall_feedback':'Feedback'}})
        with patch('krugradeai.openrouter_provider.request_json',side_effect=self.transport(response)):
            result=run(config,live=True,authorize_external_data=True)
        self.assertEqual(result['metrics']['ours']['overall']['mae'],'0')
        self.assertEqual(result['usage_by_variant']['ours']['actual_cost_usd'],'0.00001')
        self.assertEqual(self.calls[0]['messages'][0]['content'],'EXACT PROMPT')
        self.assertNotIn('ta_output',json.dumps(self.calls[0]))

    def test_synthetic_escape_rejected(self):
        from krugradeai.openrouter_provider import BudgetError
        p=self.provider(self.transport(),synthetic_only=True,context_length=10000,max_calls=1)
        with self.assertRaises(BudgetError):p.generate('Real student answer')
        self.assertEqual(self.calls,[])

    def test_budget_configuration_cannot_be_reset(self):
        from krugradeai.openrouter_provider import BudgetError
        p=self.provider(self.transport());p.generate('input')
        q=self.provider(self.transport(),max_cost_usd='.1')
        with self.assertRaises(BudgetError):q.generate('input')

    def test_missing_reset_field_blocks(self):
        from krugradeai.openrouter_provider import BudgetError
        calls=[]
        def transport(method,*args):
            calls.append(method);return {'data':{'limit':.2,'limit_remaining':.2}}
        with self.assertRaises(BudgetError):self.provider(transport).generate('input')
        self.assertEqual(calls,['GET'])

    def test_known_cost_preserved_when_tokens_invalid(self):
        from krugradeai.openrouter_provider import OpenRouterError
        from krugradeai.evaluation_runner import usage_summary
        response=self.response();response['usage']['prompt_tokens']='bad'
        p=self.provider(self.transport(response))
        with self.assertRaises(OpenRouterError):p.generate('input')
        summary=usage_summary([dict(cost_usd=p.last_cost_usd,usage=p.last_usage,latency_seconds=p.last_latency_seconds)])
        self.assertEqual(summary['actual_cost_usd'],'0.00001')
        self.assertFalse(summary['complete_accounting'])

    def test_duplicate_json_not_silently_repaired(self):
        from krugradeai.openrouter_provider import OpenRouterError
        response=self.response();response['choices'][0]['message']['content']='{"result":{"total_score":1,"total_score":2}}'
        p=self.provider(self.transport(response));p.unwrap=True
        with self.assertRaises(OpenRouterError):p.generate('input')
        self.assertEqual(p.last_cost_usd,'0.00001')
