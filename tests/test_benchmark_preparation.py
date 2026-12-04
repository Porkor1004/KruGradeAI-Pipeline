"""Synthetic benchmark preparation and routing fixtures; no credentials or network."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock


class BenchmarkPreparationTests(unittest.TestCase):
    def test_exact_model_order_and_no_aliases(self):
        from krugradeai.benchmark_preparation import MODELS
        self.assertEqual(len(MODELS), 10)
        self.assertEqual(MODELS[0], 'google/gemini-4-argon')
        self.assertEqual(MODELS[-1], 'z-ai/glm-5.3-flash')
        self.assertEqual(len(set(MODELS)), 10)

    def test_shortfall_does_not_select_or_create_manifest(self):
        from krugradeai.benchmark_preparation import select_records
        with self.assertRaisesRegex(ValueError, 'fewer_than_100'):
            select_records([], seed=42)

    def test_group_selection_is_deterministic_and_complete(self):
        from krugradeai.benchmark_preparation import select_records
        rows=[dict(id=str(i), subject='fixture', question={'id':'q'}, rubric={'id':'r','total_score':'10'},
                   ta_output={'total_score':str(i%10)}, provenance={'split_group':str(i//2)}) for i in range(120)]
        a=select_records(rows, seed=42)
        b=select_records(list(reversed(rows)), seed=42)
        self.assertEqual(a,b)
        self.assertEqual(len(a),100)
        groups={r['provenance']['split_group'] for r in a}
        self.assertEqual(len(groups),50)

    def test_model_specific_payloads_and_unverified_dispatch_blocked(self):
        from krugradeai.benchmark_preparation import MODELS
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        policies={m:dict(endpoint='fixture/'+str(i), provider_names=['Fixture '+str(i)],
                        temperature_supported=i%2==0, high_reasoning_supported=True,
                        structured_outputs_supported=True) for i,m in enumerate(MODELS)}
        settings=dict(model_policies=policies)
        for i,m in enumerate(MODELS):
            transport=Mock();credential=Mock()
            p=EvaluationOpenRouterProvider(model=m,settings=settings,reasoning_effort='high',
                transport=transport,credential_loader=credential)
            body=p.payload('fixture')
            self.assertEqual(body['provider']['only'],['fixture/'+str(i)])
            self.assertFalse(body['provider']['allow_fallbacks'])
            self.assertEqual(body['reasoning']['effort'],'high')
            self.assertEqual('temperature' in body,i%2==0)
            self.assertEqual(body['service_tier'],'default')
            with self.assertRaises(Exception):p.generate('fixture')
            transport.assert_not_called();credential.assert_not_called()

    def test_high_reasoning_cannot_silently_downgrade(self):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        p=EvaluationOpenRouterProvider(model='fixture/model',settings={'model_policies':{
            'fixture/model':{'endpoint':'fixture/standard','provider_names':['Fixture']}}},reasoning_effort='high')
        with self.assertRaisesRegex(Exception,'unsupported_high_reasoning'):p.payload('fixture')

    def test_provider_metadata_is_mandatory_and_exact(self):
        from krugradeai.openrouter_evaluation import ModelProviderPolicy
        policy=ModelProviderPolicy(endpoint='fixture/standard',provider_names=['Fixture'])
        for value in (None,'Other','Fixture/other'):
            with self.assertRaises(Exception):policy.verify_response({'provider':value})
        policy.verify_response({'provider':'Fixture','service_tier':'default'})
        with self.assertRaises(Exception):policy.verify_response({'provider':'Fixture'})

    def test_group_bootstrap_uses_common_valid_records(self):
        from krugradeai.benchmark_preparation import paired_bootstrap
        rows=[dict(id=str(i),provenance={'split_group':str(i//2)},ta_output={'total_score':'2'}) for i in range(4)]
        a=[dict(record_id=str(i),status='direct',score='2') for i in range(4)]
        b=[dict(record_id=str(i),status='direct',score='3') for i in range(3)]
        report=paired_bootstrap(rows,a,b)
        self.assertEqual(report['common_valid_count'],3)
        self.assertEqual(report['attempt_group_count'],2)
        self.assertEqual(report['ci95_b_minus_a'],[1.0,1.0])

    def test_preparation_only_blocks_runner_before_inputs_or_credentials(self):
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        config=EvaluationConfig(dataset='does-not-exist.jsonl',split='development',provider='openrouter',
            openrouter={'mode':'evaluation'},preparation_only=True,prompts=[{'name':'fixture','file':'does-not-exist.txt'}])
        with self.assertRaisesRegex(ValueError,'preparation_only'):run(config,live=True)

    def test_smoke_resume_does_not_repeat_pairs(self):
        from test_reusable_evaluation import EvaluationTests
        from krugradeai.evaluation_runner import run
        from krugradeai.providers import LLMProvider
        fixture=EvaluationTests();fixture.setUp();self.addCleanup(fixture.tmp.cleanup)
        calls=[]
        class Fake(LLMProvider):
            def generate(self,request):calls.append(request);return fixture.score()
        config=fixture.config()
        first=run(config,provider_factory=lambda *a:Fake(),stop_after_records=1)
        self.assertEqual(first['attempts'],1)
        second=run(resume=first['run_directory'],provider_factory=lambda *a:Fake())
        self.assertEqual(second['attempts'],3);self.assertEqual(len(calls),3)

    def settings(self,root,models):
        from test_openrouter_evaluation import SafetyTests
        from krugradeai.openrouter_evaluation import ModelProviderPolicy
        fixture=SafetyTests();fixture.root=root
        settings=fixture.settings(max_cost_usd='1',max_tokens=16384)
        template=copy.deepcopy(settings['model_pricing']['test/model'])
        settings['model_pricing']={};settings['model_policies']={}
        for i,m in enumerate(models):
            endpoint='fixture/route-'+str(i)
            price=copy.deepcopy(template)
            for evidence in price['evidence'].values():evidence.update(model_id=m,provider_scope=endpoint)
            settings['model_pricing'][m]=price
            policy=ModelProviderPolicy(endpoint=endpoint,provider_names=['Fixture '+str(i)],
                temperature_supported=True,high_reasoning_supported=True,structured_outputs_supported=True,
                endpoint_pin_verified=True,response_attribution_verified=True,max_cost_usd='0.1')
            evidence=copy.deepcopy(price['evidence']['tokenizer']);evidence['claims']=policy.claims()
            settings['model_policies'][m]=dict(policy.model_dump(),evidence=evidence)
        return settings

    def test_mocked_ten_model_transport_pricing_and_duplicate_prevention(self):
        from test_openrouter_evaluation import fixture_ledger,SafetyTests
        from krugradeai.benchmark_preparation import MODELS
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        with tempfile.TemporaryDirectory() as tmp:
            settings=fixture_ledger(self.settings(Path(tmp),MODELS));calls=[]
            for i,m in enumerate(MODELS):
                response=SafetyTests.response(self,model=m,provider='Fixture '+str(i),service_tier='default')
                def transport(body,*args):
                    calls.append(body)
                    self.assertEqual(body['provider']['only'],['fixture/route-'+str(i)])
                    self.assertEqual(body['provider']['max_price'],{'prompt':1.,'completion':1.,'request':0})
                    self.assertFalse(body['provider']['allow_fallbacks'])
                    return response
                p=EvaluationOpenRouterProvider(model=m,settings=settings,reasoning_effort='high',
                    transport=transport,credential_loader=lambda:'fixture-secret')
                p.generate('synthetic input')
                with self.assertRaises(Exception):p.generate('synthetic input')
            self.assertEqual(len(calls),10)

    def test_wrong_or_missing_provider_retains_unresolved_reservation(self):
        from test_openrouter_evaluation import fixture_ledger,SafetyTests
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        from krugradeai.openrouter_budget import BudgetLedger
        for actual in (None,'Unexpected'):
            with self.subTest(provider=actual),tempfile.TemporaryDirectory() as tmp:
                settings=fixture_ledger(self.settings(Path(tmp),['fixture/model']))
                transport=Mock(return_value=SafetyTests.response(self,model='fixture/model',provider=actual,service_tier='default'))
                p=EvaluationOpenRouterProvider(model='fixture/model',settings=settings,reasoning_effort='high',
                    transport=transport,credential_loader=lambda:'fixture-secret')
                with self.assertRaisesRegex(Exception,'provider_identity_unverified'):p.generate('synthetic')
                with self.assertRaises(Exception):BudgetLedger(settings).verify()
                with self.assertRaises(Exception):p.generate('second synthetic')
                self.assertEqual(transport.call_count,1)

    def test_model_budget_cannot_borrow_other_model_balance(self):
        import hashlib
        from test_openrouter_evaluation import fixture_ledger
        from krugradeai.openrouter_budget import BudgetLedger
        with tempfile.TemporaryDirectory() as tmp:
            settings=fixture_ledger(self.settings(Path(tmp),['a','b']))
            ledger=BudgetLedger(settings);prefix=hashlib.sha256(b'a').hexdigest()+':'
            ledger.reserve(prefix+'1','0.09',model='a');ledger.settle(prefix+'1','0.09')
            with self.assertRaises(Exception):ledger.reserve(prefix+'2','0.02',model='a')
            ledger.reserve(hashlib.sha256(b'b').hexdigest()+':1','0.09',model='b')

    def test_manifest_binds_records_labels_prompt_and_schema(self):
        from krugradeai.benchmark_preparation import make_manifest,verify_manifest,FROZEN_V3
        from krugradeai.training import seal
        rows=[dict(id=str(i),subject='fixture',question={'id':'q'},rubric={'id':'r','total_score':'10'},
            ta_output={'total_score':'2'},provenance={'split_group':str(i//2),'score_origin':'original_ta'}) for i in range(100)]
        manifest=make_manifest(rows,'a'*64,FROZEN_V3)
        verify_manifest(manifest,rows,'a'*64,FROZEN_V3)
        changed=copy.deepcopy(rows);changed[0]['ta_output']['total_score']='3'
        with self.assertRaises(ValueError):verify_manifest(manifest,changed,'a'*64,FROZEN_V3)
        with self.assertRaises(ValueError):verify_manifest(manifest,rows,'b'*64,FROZEN_V3)

    def test_statistics_do_not_drop_unattempted_models_from_common_population(self):
        from krugradeai.benchmark_preparation import benchmark_statistics
        rows=[dict(id='1',provenance={'split_group':'g'},ta_output={'total_score':'2'})]
        result=benchmark_statistics(rows,[dict(variant='a',record_id='1',status='direct',score='2')],[],['a','b'])
        self.assertEqual(result['common_valid_count_all_models'],0)
        self.assertIsNone(result['by_model']['b']['average_known_cost_usd'])


if __name__=='__main__':unittest.main()
