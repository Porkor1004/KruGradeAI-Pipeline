import json
import unittest
from unittest.mock import patch

class MetadataRecoveryTests(unittest.TestCase):
    def test_key_reconciliation_waits_only_for_exact_expected_usage(self):
        from decimal import Decimal
        from krugradeai import openrouter_evaluation as m
        from krugradeai.openrouter_budget import BudgetError
        with patch.object(m,'authenticated_metadata',side_effect=[{'usage':1},{'usage':2}]) as get,patch.object(m,'smoke_key_usage',side_effect=[Decimal(1),Decimal(2)]),patch.object(m.time,'sleep') as sleep:
            self.assertEqual(m.reconcile_key_usage('fixture',lambda x:None,Decimal(1),Decimal(1))[1],Decimal(2))
            self.assertEqual(get.call_count,2);sleep.assert_called_once_with(2)
        for observed,calls in [(Decimal(1),5),(Decimal(3),1),(Decimal('0.5'),1)]:
            with patch.object(m,'authenticated_metadata',return_value={}) as get,patch.object(m,'smoke_key_usage',return_value=observed),patch.object(m.time,'sleep'):
                with self.assertRaises(BudgetError):m.reconcile_key_usage('fixture',lambda x:None,Decimal(1),Decimal(1))
                self.assertEqual(get.call_count,calls)

    def test_delayed_generation_retries_reads_only_and_bounds_backoff(self):
        from krugradeai import openrouter_evaluation as m
        self.assertTrue(hasattr(m,'generation_metadata'))
        error=m.OpenRouterEvaluationError('metadata_http_404')
        with patch.object(m,'authenticated_metadata',side_effect=[error,error,{'id':'gen/a'}]) as get,patch.object(m.time,'sleep') as sleep:
            self.assertEqual(m.generation_metadata('gen/a','fixture-secret',lambda x:None),{'id':'gen/a'})
        self.assertEqual(get.call_count,3);self.assertEqual(get.call_args.args[0],'generation?id=gen%2Fa')
        self.assertEqual([c.args[0] for c in sleep.call_args_list],[2,4])
        with patch.object(m,'authenticated_metadata',side_effect=error) as get,patch.object(m.time,'sleep') as sleep:
            with self.assertRaises(m.OpenRouterEvaluationError):m.generation_metadata('gen/a','fixture-secret',lambda x:None)
        self.assertEqual(get.call_count,5);self.assertEqual(sum(c.args[0] for c in sleep.call_args_list),30)
        with patch.object(m,'authenticated_metadata',side_effect=m.OpenRouterEvaluationError('metadata_http_401')) as get:
            with self.assertRaises(m.OpenRouterEvaluationError):m.generation_metadata('gen/a','fixture-secret',lambda x:None)
        self.assertEqual(get.call_count,1)

    def test_malformed_grading_is_retained_but_escaped_secret_is_not(self):
        from test_controlled_smoke import ControlledSmokeTests
        for secret in [False,True]:
            f=ControlledSmokeTests();f.setUp();self.addCleanup(f.tmp.cleanup);p=f.provider()
            f.response['choices'][0]['message']['content']='not grading json'
            if secret:f.response['choices'][0]['message']['content']='malformed '+''.join('\\u%04x'%ord(c) for c in 'fixture-secret')
            with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=f.snapshots):
                with self.assertRaises(Exception):p.generate('input 0')
            self.assertEqual(bool(list(f.root.glob('response-*.json'))),not secret)
            self.assertEqual(len(f.calls),1)

    def test_chat_opt_in_metadata_does_not_retry_post(self):
        from krugradeai import openrouter_evaluation as m
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return b'{}'
        with patch.object(m,'build_opener') as build:
            build.return_value.open.return_value=Response()
            m.chat_request({'model':'fixture'},'fixture-secret',10)
            request=build.return_value.open.call_args.args[0]
            self.assertEqual(dict((k.lower(),v) for k,v in request.header_items()).get('x-openrouter-metadata'),'enabled')
            self.assertEqual(build.return_value.open.call_count,1)

    def test_model_only_scope_never_dispatches_other_models(self):
        from test_reusable_evaluation import EvaluationTests
        from krugradeai.evaluation_runner import run
        from krugradeai.providers import LLMProvider
        f=EvaluationTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        config=f.config(execution_order='model_major',failure_policy='stop')
        config=config.model_copy(update={'experiment_type':'model_comparison','prompts':[config.prompts[0].model_copy(update={'name':v.name,'model':'fixture/'+str(i)}) for i,v in enumerate([config.prompts[0].model_copy(update={'name':'a'}),config.prompts[0].model_copy(update={'name':'b'})])]})
        seen=[]
        class Fake(LLMProvider):
            def generate(self,request):return f.score()
        def factory(v,*args):seen.append(v['requested_model']);return Fake()
        result=run(config,provider_factory=factory,only_model='fixture/0')
        self.assertTrue(seen);self.assertEqual(set(seen),{'fixture/0'})

    def test_saved_response_recovers_charge_without_inference_and_survives_interruption(self):
        from test_full_benchmark_policy import FullPolicyTests,MODELS
        from test_reusable_evaluation import EvaluationTests
        from krugradeai import openrouter_evaluation as oe,evaluation_activation as activation,evaluation_response_recovery as recovery
        from krugradeai.evaluation_migration import migrate_run
        from krugradeai.evaluation_runner import _verify,_inputs,run
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        from krugradeai.training import checked
        f=FullPolicyTests();self.addCleanup(f.doCleanups)
        directory,_,approval,calls,_,_=f.runner_fixture();migrate_run(directory,approval,operator_confirmed=True)
        config,*_=_inputs(directory);policy=config.openrouter.controlled_benchmark
        evidence=dict(operator_approved=True,independently_verified=False,credential_sha256=config.openrouter.provider_spending_protection.credential_sha256,selection_sha256=policy.selection_sha256,expires_at=policy.expires_at.isoformat(),maximum_primary_attempts=200,provider_limit_usd='15',cumulative_key_usage_stop_usd='12',retention_accepted=policy.retention_accepted,provider_routes={m:p.endpoint for m,p in config.openrouter.model_policies.items()},byok_excluded_by_operator={m:True for m in MODELS})
        with patch.object(activation,'authenticated_metadata',oe.authenticated_metadata):activation.activate_run(directory,evidence,operator_confirmed=True)
        response=dict(id='gen-second',model=MODELS[0],provider='Google AI Studio',service_tier='default',choices=[dict(finish_reason='stop',message={'content':json.dumps({'result':json.loads(EvaluationTests().score())})})],usage=dict(prompt_tokens=3563,completion_tokens=2842,total_tokens=6405,cost=.071092,is_byok=False))
        def transport(*args):calls.append(MODELS[0]);return response
        def delayed(path,*args):
            if path=='key':return dict(limit=15,limit_reset=None,usage='.12546',limit_remaining='14.87454',byok_usage=0)
            raise oe.OpenRouterEvaluationError('metadata_http_404')
        with patch.object(oe,'chat_request',side_effect=transport),patch.object(oe,'authenticated_metadata',side_effect=delayed),patch.object(oe.time,'sleep'):
            run(resume=directory,live=True,authorize_external_data=True,only_model=MODELS[0],stop_after_records=2)
        config,*_=_inputs(directory)
        with self.assertRaises(BudgetError):BudgetLedger(config.openrouter).verify()
        metadata=dict(id='gen-second',model='google/gemini-4-argon-20261013',provider_name='Google AI Studio',service_tier='default',is_byok=False,total_cost=.071092,native_tokens_prompt=3563,native_tokens_completion=2842,native_tokens_reasoning=2369,finish_reason='stop')
        snapshot=dict(limit=15,limit_reset=None,usage='.196552',limit_remaining='14.803448',byok_usage=0)
        original_recovery=(directory/'recovery.json').read_bytes();original_activation=(directory/'activation.json').read_bytes()
        native=recovery.durable_write
        def crash(path,data,guard):
            if path==directory/'manifest.json':raise OSError('fixture interruption')
            return native(path,data,guard)
        with patch.object(recovery,'generation_metadata',return_value=metadata),patch.object(recovery,'authenticated_metadata',return_value=snapshot):
            with patch.object(recovery,'durable_write',side_effect=crash):
                with self.assertRaises(BudgetError):recovery.recover_saved(directory,operator_confirmed=True)
            with self.assertRaises(BudgetError):BudgetLedger(config.openrouter).verify()
            result=recovery.recover_saved(directory,operator_confirmed=True)
            self.assertTrue(result['prediction_accepted']);self.assertEqual(result['score'],'1')
        self.assertEqual((directory/'recovery.json').read_bytes(),original_recovery)
        self.assertEqual((directory/'activation.json').read_bytes(),original_activation)
        BudgetLedger(config.openrouter).verify();_verify(directory)
        run(resume=directory,live=True,authorize_external_data=True,only_model=MODELS[0],stop_after_records=2)
        self.assertEqual(len(calls),2)
        state=checked(directory/'checkpoint.json');self.assertEqual(state['entries'][0]['status'],'failed');self.assertEqual(state['entries'][1]['status'],'completed')

    def test_complete_authoritative_inline_evidence_avoids_delayed_get(self):
        from test_controlled_smoke import ControlledSmokeTests
        from krugradeai import openrouter_evaluation as m
        f=ControlledSmokeTests();f.setUp();self.addCleanup(f.tmp.cleanup);provider=f.provider()
        f.response['service_tier']='default'
        f.response['openrouter_metadata']=dict(attempt=1,requested='google/gemini-4-argon',strategy='direct',is_byok=False,endpoints={'available':[dict(selected=True,provider='Google AI Studio',model='google/gemini-4-argon-20261013')]})
        f.response['usage']['completion_tokens_details']={'reasoning_tokens':3}
        f.response['usage']['cost_details']=dict(upstream_inference_cost=.000184,upstream_inference_prompt_cost=.000044,upstream_inference_completions_cost=.00014)
        with patch.object(m,'generation_metadata',side_effect=AssertionError('No delayed GET needed')),patch.object(m,'authenticated_metadata',side_effect=[f.snapshots[0],f.snapshots[2]]) as get:
            provider.generate('input 0')
        self.assertEqual([c.args[0] for c in get.call_args_list],['key','key'])
        self.assertEqual(len(f.calls),1);self.assertEqual(provider.last_cost_usd,'0.000184')
        self.assertIn('inline',provider.last_usage['provider_attribution_basis'])

    def test_inline_contradictions_are_not_ignored(self):
        from krugradeai import openrouter_evaluation as m
        self.assertTrue(hasattr(m,'inline_generation_metadata'))
        response=dict(id='gen',model='google/gemini-4-argon',provider='Google AI Studio',service_tier='default',choices=[{'finish_reason':'stop'}],usage=dict(prompt_tokens=11,completion_tokens=7,total_tokens=18,cost=.000184,is_byok=False,completion_tokens_details={'reasoning_tokens':3},cost_details=dict(upstream_inference_cost=.000184,upstream_inference_prompt_cost=.000044,upstream_inference_completions_cost=.00014)),openrouter_metadata=dict(attempt=1,requested='google/gemini-4-argon',strategy='direct',is_byok=False,endpoints={'available':[dict(selected=True,provider='Google AI Studio',model='google/gemini-4-argon-20261013')]}))
        for key,value in [('is_byok',True),('attempt',2),('requested','other/model')]:
            changed=json.loads(json.dumps(response));changed['openrouter_metadata'][key]=value
            with self.assertRaises(m.OpenRouterEvaluationError):m.inline_generation_metadata('google/gemini-4-argon',changed)
        changed=json.loads(json.dumps(response));changed['usage']['cost_details']['upstream_inference_cost']=.1
        with self.assertRaises(m.OpenRouterEvaluationError):m.inline_generation_metadata('google/gemini-4-argon',changed)

    def test_multiple_recovery_receipts_preserve_original_anchor(self):
        import tempfile
        from pathlib import Path
        from krugradeai.training import seal,write_json
        from krugradeai.training_data import digest
        from krugradeai.evaluation_runner import recovered_failure_keys
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);entries=[dict(key=str(i),status='failed' if i==1 else 'completed',accounting_reconciled=True,request_id='gen-'+str(i),cost_usd=str(i)) for i in (1,2,3)]
            state={'experiment_id':'fixture','entries':entries}
            original=dict(operator_confirmed=True,disposition='charged_failed_response_unavailable',experiment_id='fixture',entry_key='1',generation_id='gen-1',actual_cost_usd='1',inputs_sha256='inputs',new_code_hashes={'version':'original'})
            write_json(p/'recovery.json',seal(original));sha=digest((p/'recovery.json').read_bytes())
            manifest={'experiment_id':'fixture','files':{'inputs.json':'inputs','recovery.json':sha},'code_hashes':{'version':'third'}}
            for position,old,new in [(2,'original','second'),(3,'second','third')]:
                name='response-recovery.json' if position==2 else 'response-recovery-3.json'
                r=dict(operator_confirmed=True,experiment_id='fixture',disposition='accepted_prediction',entry_key=str(position),generation_id='gen-'+str(position),actual_cost_usd=str(position),old_inputs_sha256='inputs',new_inputs_sha256='inputs',old_code_hashes={'version':old},new_code_hashes={'version':new},activation_sha256=None)
                write_json(p/name,seal(r));manifest['files'][name]=digest((p/name).read_bytes())
            self.assertEqual(recovered_failure_keys(p,manifest,state),{'1'})
            # A renewal between recovered positions must remain in the exact receipt chain.
            renewal=dict(operator_confirmed=True,experiment_id='fixture',model='google/gemini-4-argon',maximum_record_position=50,after_attempts=2,
                old_inputs_sha256='inputs',new_inputs_sha256='renewed-inputs',old_code_hashes={'version':'second'},new_code_hashes={'version':'renewed'})
            write_json(p/'authorization-renewal.json',seal(renewal));manifest['files']['authorization-renewal.json']=digest((p/'authorization-renewal.json').read_bytes())
            r.update(old_inputs_sha256='renewed-inputs',new_inputs_sha256='renewed-inputs',old_code_hashes={'version':'renewed'})
            write_json(p/'response-recovery-3.json',seal(r));manifest['files']['response-recovery-3.json']=digest((p/'response-recovery-3.json').read_bytes());manifest['files']['inputs.json']='renewed-inputs'
            self.assertEqual(recovered_failure_keys(p,manifest,state),{'1'})
