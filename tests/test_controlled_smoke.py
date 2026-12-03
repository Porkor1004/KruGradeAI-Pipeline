"""Artificial credentials and mocked metadata only."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime,timezone,timedelta
from unittest.mock import patch

MODEL='google/gemini-4-argon'


class ControlledSmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def settings(self):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        self.assertIn('controlled_smoke',EvaluationOpenRouterSettings.model_fields,
                      'Isolated controlled spending policy is missing')
        return EvaluationOpenRouterSettings.model_validate(dict(mode='evaluation',budget_approved=True,
            max_cost_usd='95',max_tokens=16384,ledger_path=str(self.root/'budget.sqlite3'),
            provider_spending_protection=dict(cap_usd='15',non_resetting=True,
                credential_sha256=hashlib.sha256(b'fixture-secret').hexdigest()),
            model_policies={MODEL:dict(endpoint='google-ai-studio',provider_names=['Google AI Studio'],
                high_reasoning_supported=True,temperature_supported=True,structured_outputs_supported=True,max_cost_usd='95')},
            model_pricing={MODEL:dict(input_usd_per_million='4',output_usd_per_million='20',
                pricing_verified_at=datetime.now(timezone.utc),pricing_source='https://openrouter.ai/api/v1/models/'+MODEL+'/endpoints')},
            controlled_smoke=dict(operator_approved=True,byok_excluded_by_operator=True,retention_accepted=True,
                no_hard_ceiling_acknowledged=True,approval_sha256='a'*64,selection_sha256='b'*64,
                baseline_key_usage='0.1',expires_at=datetime.now(timezone.utc)+timedelta(hours=1),
                request_sha256=[hashlib.sha256(str(i).encode()).hexdigest() for i in range(5)])))

    def test_atomic_single_flight_order_limit_and_restart(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError,initialize_ledger
        s=self.settings();initialize_ledger(s,operator_confirmed=True)
        prefix=hashlib.sha256(MODEL.encode()).hexdigest()+':'
        ids=[prefix+h for h in s.controlled_smoke.request_sha256]
        ledger=BudgetLedger(s)
        self.assertEqual(str(ledger.reserve_smoke(ids[0],'0.1',model=MODEL)),'11.9')
        with self.assertRaises(BudgetError):BudgetLedger(s).reserve_smoke(ids[1],'0.1',model=MODEL)
        with self.assertRaises(BudgetError):BudgetLedger(s).verify()
        ledger.settle(ids[0],'0.2')
        with self.assertRaises(BudgetError):ledger.reserve_smoke(ids[0],'0.3',model=MODEL)
        with self.assertRaises(BudgetError):ledger.reserve_smoke(ids[1],'0.1',model=MODEL)
        for i in range(1,5):
            ledger.reserve_smoke(ids[i],str(0.1+0.2*i),model=MODEL);ledger.settle(ids[i],'0.2')
        with self.assertRaises(BudgetError):ledger.reserve_smoke(prefix+'f'*64,'1.1',model=MODEL)
        ledger.verify()

    def test_key_cap_threshold_and_metadata_fail_closed(self):
        from krugradeai.openrouter_evaluation import smoke_key_usage
        s=self.settings();good=dict(limit=15,limit_reset=None,usage=.1,limit_remaining=14.9,byok_usage=0)
        self.assertEqual(str(smoke_key_usage(good)),'0.1')
        for change in [dict(limit=16),dict(limit_reset='monthly'),dict(usage=12),dict(byok_usage=.1),dict(limit_remaining=None)]:
            with self.assertRaises(Exception):smoke_key_usage(dict(good,**change))

    def test_strict_policy_and_other_models_do_not_inherit_approval(self):
        s=self.settings()
        self.assertEqual(s.readiness_errors([MODEL]),[])
        self.assertTrue(s.readiness_errors(['another/model']))
        self.assertTrue(s.model_copy(update={'controlled_smoke':None}).readiness_errors([MODEL]))

    def test_missing_ledger_and_uncertain_cost_never_release_reservation(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError,initialize_ledger
        s=self.settings();ledger=BudgetLedger(s)
        rid=hashlib.sha256(MODEL.encode()).hexdigest()+':'+s.controlled_smoke.request_sha256[0]
        with self.assertRaises(BudgetError):ledger.reserve_smoke(rid,'.1',model=MODEL)
        self.assertFalse(ledger.path.exists())
        initialize_ledger(s,operator_confirmed=True);ledger.reserve_smoke(rid,'.1',model=MODEL)
        ledger.halt(rid,None)
        with self.assertRaises(BudgetError):BudgetLedger(s).verify()

    def provider(self):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        from krugradeai.openrouter_budget import initialize_ledger
        s=self.settings();p=EvaluationOpenRouterProvider(model=MODEL,settings=s,reasoning_effort='high')
        hashes=[]
        for i in range(5):
            body=p.payload('input '+str(i));body['provider']['max_price']={'prompt':4.0,'completion':20.0,'request':0}
            hashes.append(hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
        s=s.model_copy(update={'controlled_smoke':s.controlled_smoke.model_copy(update={'request_sha256':hashes})})
        initialize_ledger(s,operator_confirmed=True)
        self.calls=[]
        self.response=dict(id='gen-fixture',model=MODEL,provider='Google AI Studio',
            choices=[dict(finish_reason='stop',message={'content':json.dumps({'result':{'human_review_required':True,'review_reason':'fixture'}})})],
            usage=dict(prompt_tokens=11,completion_tokens=7,total_tokens=18,cost=.000184,is_byok=False))
        def transport(*args):self.calls.append(1);return self.response
        p=EvaluationOpenRouterProvider(model=MODEL,settings=s,reasoning_effort='high',transport=transport,
            credential_loader=lambda:'fixture-secret',invocation_log=self.root/'invocations.jsonl')
        self.snapshots=[dict(limit=15,limit_reset=None,usage=.1,limit_remaining=14.9,byok_usage=0),
            dict(id='gen-fixture',model=MODEL,provider_name='Google AI Studio',service_tier='default',
                is_byok=False,total_cost=.000184,native_tokens_prompt=11,native_tokens_completion=7,native_tokens_reasoning=3),
            dict(limit=15,limit_reset=None,usage=.100184,limit_remaining=14.899816,byok_usage=0)]
        return p

    def test_response_reconciliation_and_deferred_settlement(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        p=self.provider();p.defer_completion=True
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=self.snapshots):
            result=p.generate('input 0')
        self.assertTrue(json.loads(result)['human_review_required']);self.assertEqual(self.calls,[1])
        with self.assertRaises(BudgetError):BudgetLedger(p.settings).verify()
        self.assertEqual(p.last_usage['key_usage_after'],'0.100184')
        p.complete_request();BudgetLedger(p.settings).verify()

    def test_uncertain_reconciliation_halts_and_cannot_retry(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        p=self.provider();self.snapshots[-1]['usage']=.1;self.snapshots[-1]['limit_remaining']=14.9
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=self.snapshots):
            with self.assertRaises(Exception):p.generate('input 0')
        self.assertEqual(self.calls,[1])
        with self.assertRaises(BudgetError):BudgetLedger(p.settings).verify()

    def test_unapproved_request_or_secret_never_dispatches(self):
        p=self.provider()
        with patch('krugradeai.openrouter_evaluation.authenticated_metadata',return_value=self.snapshots[0]):
            for request in ['input 5','fixture-secret']:
                with self.assertRaises(Exception):p.generate(request)
        self.assertEqual(self.calls,[])

    def test_concurrent_connections_cannot_reserve_same_balance(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError,initialize_ledger
        s=self.settings();initialize_ledger(s,operator_confirmed=True);barrier=Barrier(2)
        rid=hashlib.sha256(MODEL.encode()).hexdigest()+':'+s.controlled_smoke.request_sha256[0]
        def reserve():
            barrier.wait()
            try:BudgetLedger(s).reserve_smoke(rid,'.1',model=MODEL);return True
            except BudgetError:return False
        with ThreadPoolExecutor(2) as pool:results=list(pool.map(lambda _:reserve(),range(2)))
        self.assertEqual(sorted(results),[False,True])

    def test_wrong_provider_tier_or_cost_halts_after_one_call(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        for field,value in [('provider_name','Other'),('service_tier','priority'),('total_cost',None)]:
            with self.subTest(field=field):
                # A new synthetic ledger per independent failure scenario.
                self.root=Path(self.tmp.name)/field;self.root.mkdir()
                p=self.provider();self.snapshots[1][field]=value
                with patch('krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=self.snapshots):
                    with self.assertRaises(Exception):p.generate('input 0')
                self.assertEqual(self.calls,[1])
                with self.assertRaises(BudgetError):BudgetLedger(p.settings).verify()

    def test_runner_stops_at_five_without_cli_limit_and_resume_does_not_replay(self):
        from decimal import Decimal
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        from krugradeai.evaluation_adapters import build_request
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        from krugradeai.openrouter_budget import initialize_ledger
        from krugradeai.training_data import normalize,digest
        from test_training_data import row
        models=[MODEL,'anthropic/claude-fable-5.1','google/gemini-3.8-flash','z-ai/glm-5.3-flash']
        prompt=self.root/'prompt.txt';prompt.write_text('Synthetic fixture prompt')
        rows=[normalize(row(i,'development','Math')) for i in range(50)]
        settings=self.settings();provider=EvaluationOpenRouterProvider(model=MODEL,settings=settings,reasoning_effort='high')
        provider.system_prompt=prompt.read_text();hashes=[]
        for r in rows[:5]:
            body=provider.payload(build_request('canonical_v1',prompt.read_text(),r))
            body['provider']['max_price']={'prompt':4.0,'completion':20.0,'request':0}
            hashes.append(hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
        settings=settings.model_copy(update={'controlled_smoke':settings.controlled_smoke.model_copy(update={'request_sha256':hashes})})
        initialize_ledger(settings,operator_confirmed=True)
        config=EvaluationConfig(dataset='fixture',split='development',provider='openrouter',openrouter=settings,
            experiment_type='model_comparison',benchmark_profile='four_model_50',execution_order='model_major',
            benchmark_selection='fixture',benchmark_selection_sha256='b'*64,reasoning_effort='high',max_calls=200,
            failure_policy='stop',output_directory=str(self.root/'runs'),
            prompts=[dict(name=str(i),model=m,file=str(prompt)) for i,m in enumerate(models)])
        calls=[];cost=Decimal('.000184')
        def transport(body,*args):
            calls.append(body['model'])
            return dict(id='gen-'+str(len(calls)),model=MODEL,provider='Google AI Studio',
                choices=[dict(finish_reason='stop',message={'content':json.dumps({'result':{'human_review_required':True,'review_reason':'fixture'}})})],
                usage=dict(prompt_tokens=11,completion_tokens=7,total_tokens=18,cost=str(cost),is_byok=False))
        def metadata(path,*args):
            if path=='key':
                usage=Decimal('.1')+len(calls)*cost
                return dict(limit=15,limit_reset=None,byok_usage=0,usage=str(usage),limit_remaining=str(15-usage))
            return dict(id='gen-'+str(len(calls)),model=MODEL,provider_name='Google AI Studio',service_tier='default',
                is_byok=False,total_cost=str(cost),native_tokens_prompt=11,native_tokens_completion=7)
        with patch('krugradeai.benchmark_preparation.load_benchmark_records',return_value=(rows,{'record_count':50})),patch(
            'krugradeai.benchmark_preparation.FROZEN_V3',digest(prompt.read_bytes())),patch(
            'krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch(
            'krugradeai.openrouter_evaluation.chat_request',side_effect=transport),patch(
            'krugradeai.openrouter_evaluation.authenticated_metadata',side_effect=metadata):
            result=run(config,live=True,authorize_external_data=True)
            self.assertEqual(result['attempts'],5);self.assertEqual(calls,[MODEL]*5)
            self.assertEqual(result['stop_reason'],'authorized_smoke_complete')
            run(resume=result['run_directory'],live=True,authorize_external_data=True)
            self.assertEqual(calls,[MODEL]*5)
