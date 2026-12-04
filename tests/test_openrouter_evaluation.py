"""All keys and HTTP responses here are artificial test fixtures."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def fixture_ledger(settings):
    """Build synthetic DB fixtures directly; never execute the operator initializer."""
    import sqlite3
    from contextlib import closing
    from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
    from krugradeai.openrouter_budget import BudgetLedger,SCHEMA,SCHEMA_VERSION
    settings=EvaluationOpenRouterSettings.model_validate(settings)
    ledger=BudgetLedger(settings)
    if ledger.path.exists():return settings
    with closing(sqlite3.connect(ledger.path)) as db:
        for statement in SCHEMA:db.execute(statement)
        db.execute('PRAGMA user_version='+str(SCHEMA_VERSION))
        db.execute('INSERT INTO policy VALUES (1,?,0)',(ledger.policy,))
        db.commit()
    return settings


class EvaluationTransportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def response(self,**changes):
        data=dict(id='fixture-request',model='test/model',provider='FixtureProvider',
            choices=[dict(finish_reason='stop',message={'content':json.dumps({'result':{'human_review_required':True,'review_reason':'Missing visual evidence'}})})],
            usage=dict(prompt_tokens=11,completion_tokens=7,total_tokens=18,cost=.0002,is_byok=False))
        data.update(changes);return data

    def provider(self,transport=None,**kwargs):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        return EvaluationOpenRouterProvider(model='test/model',settings=fixture_ledger(SafetyTests.settings(self,max_tokens=2048,max_cost_usd='1',ledger_path=str(self.root/(__import__('uuid').uuid4().hex+'.sqlite3')))),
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
        p=self.provider(lambda *a:self.response(usage=None))
        with self.assertRaises(Exception):p.generate('input')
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
        config=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',openrouter=SafetyTests.settings(self,model_pricing={m:SafetyTests.settings(self)['model_pricing']['test/model'] for m in ('test/a','test/b')}),experiment_type='model_comparison',model='test/a',max_calls=2,output_directory=str(self.root/'runs'),prompts=[{'name':'a','file':str(prompt),'model':'test/a'},{'name':'b','file':str(prompt),'model':'test/b'}])
        fixture_ledger(config.openrouter)
        bodies=[]
        def transport(body,key,timeout):
            bodies.append(body);r=self.response(model=body['model']);r['choices'][0]['message']['content']=json.dumps({'result':{'criterion_scores':[{'criterion_id':'c','score':'1','rationale':'Evidence'}],'total_score':'1','overall_feedback':'Correct'}});return r
        with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch('krugradeai.openrouter_evaluation.chat_request',side_effect=transport):
            result=run(config,live=True,authorize_external_data=True)
            resumed=run(resume=result['run_directory'],live=True,authorize_external_data=True)
            self.assertEqual(resumed['attempts'],2)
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
        with self.assertRaises(Exception):p.generate('input')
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

class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def settings(self,**updates):
        data=dict(mode='evaluation',budget_approved=True,max_cost_usd='0.02',
            ledger_path=str(self.root/'budget.sqlite3'),max_input_tokens=10000,max_tokens=100,
            model_pricing={m:dict(input_usd_per_million='1',output_usd_per_million='1',
                pricing_source='artificial test fixture',pricing_verified_at='2026-01-01T00:00:00Z',
                input_bound_source='artificial byte-token bound',input_overhead_tokens=100,
                utf8_bound_verified=True) for m in ('test/model','test/other')})
        data.update(updates)
        from datetime import datetime,timezone,timedelta
        stamp=datetime.now(timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0)
        def evidence(model,claims):
            return dict(source='https://fixture.invalid/evidence',model_id=model,provider_scope='all_eligible_routes',claims=claims,
                verified_at=stamp.isoformat(),valid_until=(stamp+timedelta(days=2)).isoformat(),
                operator_approved=True,reviewed_by='synthetic-test-operator',reviewed_at=stamp.isoformat())
        for model,price in data['model_pricing'].items():
            price['evidence']={
                'input_pricing':evidence(model,{'usd_per_million':str(price['input_usd_per_million'])}),
                'output_pricing':evidence(model,{'usd_per_million':str(price['output_usd_per_million'])}),
                'tokenizer':evidence(model,{'utf8_bytes_upper_bound':True,'max_input_tokens':data['max_input_tokens']}),
                'framing':evidence(model,{'input_overhead_tokens':price['input_overhead_tokens'],'includes_system_schema_roles_metadata':True}),
                'additional_billables':evidence(model,{'covered_by_input_output_ceilings':True,'completion_includes_reasoning':True,'no_other_charges':True,'max_output_tokens':data['max_tokens']})}
        data['provider_spending_protection']=dict(cap_usd=data['max_cost_usd'],scope_label='synthetic-key-label',credential_sha256=__import__('hashlib').sha256(b'fixture-secret').hexdigest(),non_resetting=True,covers_all_billable_usage=True,
            evidence=evidence('openrouter-account',dict(cap_usd=data['max_cost_usd'],scope_label='synthetic-key-label',credential_sha256=__import__('hashlib').sha256(b'fixture-secret').hexdigest(),non_resetting=True,covers_all_billable_usage=True)))
        return data

    def response(self,**updates):
        data=dict(model='test/model',usage=dict(prompt_tokens=10,completion_tokens=10,total_tokens=20,cost='0.00002',is_byok=False),
            choices=[dict(finish_reason='stop',message={'content':json.dumps({'result':{'human_review_required':True,'review_reason':'fixture'}})})])
        data.update(updates);return data

    def provider(self,response=None,settings=None,model='test/model',prepare=True):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        self.calls=[]
        settings=settings or self.settings()
        if prepare:fixture_ledger(settings)
        def transport(*args):
            self.calls.append(1)
            if isinstance(response,Exception):raise response
            return response if response is not None else self.response(model=model)
        return EvaluationOpenRouterProvider(model=model,settings=settings or self.settings(),
            credential_loader=lambda:'fixture-secret',transport=transport,invocation_log=self.root/'calls.jsonl')

    def test_escaped_nested_and_metadata_secret_rejected(self):
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        for kind in ('escaped','nested','metadata'):
            with self.subTest(kind=kind):
                r=self.response()
                if kind=='escaped':r['choices'][0]['message']['content']='{"result":{"human_review_required":true,"review_reason":"fixture\\u002dsecret"}}'
                elif kind=='nested':r['choices'][0]['message']['content']=json.dumps({'result':{'extra':{'nested':['fixture-secret']}}})
                else:r['metadata']={'nested':['fixture-secret']}
                p=self.provider(r,settings=self.settings(ledger_path=str(self.root/(kind+'.sqlite3'))))
                with self.assertRaises(OpenRouterEvaluationError) as caught:p.generate('input')
                self.assertNotIn('fixture-secret',str(caught.exception))
                self.assertNotIn('fixture-secret',(self.root/'calls.jsonl').read_text())

    def test_missing_budget_blocks_before_credentials_or_transport(self):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        from unittest.mock import Mock
        credential=Mock();transport=Mock()
        p=EvaluationOpenRouterProvider(model='test/model',settings={'mode':'evaluation'},credential_loader=credential,transport=transport)
        with self.assertRaises(Exception) as caught:p.generate('input')
        self.assertEqual(caught.exception.stage,'monetary_configuration_incomplete')
        credential.assert_not_called();transport.assert_not_called()

    def test_reservation_insufficient_and_input_limit_zero_calls(self):
        for changes in ({'max_cost_usd':'0.000001'},{'max_input_tokens':1}):
            p=self.provider(settings=self.settings(**changes))
            with self.assertRaises(Exception):p.generate('input')
            self.assertEqual(self.calls,[])

    def test_missing_uncertain_and_excess_cost_halt_after_restart(self):
        for index,cost in enumerate((None,'NaN','-1','0.5')):
            settings=self.settings(ledger_path=str(self.root/(str(index)+'.sqlite3')))
            r=self.response();r['usage']['cost']=cost
            p=self.provider(r,settings=settings)
            with self.assertRaises(Exception):p.generate('first')
            self.assertEqual(len(self.calls),1)
            p=self.provider(settings=settings)
            with self.assertRaises(Exception):p.generate('second')
            self.assertEqual(self.calls,[])

    def test_transport_exception_retains_reservation_and_sanitizes(self):
        p=self.provider(RuntimeError('fixture-secret'))
        with self.assertRaises(Exception) as caught:p.generate('first')
        self.assertNotIn('fixture-secret',str(caught.exception))
        p=self.provider()
        with self.assertRaises(Exception):p.generate('second')
        self.assertEqual(self.calls,[])

    def test_persistence_duplicate_and_shared_models(self):
        settings=self.settings(max_cost_usd='0.01011')
        self.provider(settings=settings).generate('first')
        p=self.provider(settings=settings)
        with self.assertRaises(Exception):p.generate('first')
        self.assertEqual(self.calls,[])
        p=self.provider(settings=settings,model='test/other')
        with self.assertRaises(Exception):p.generate('different')
        self.assertEqual(self.calls,[])

    def test_concurrent_reservations_are_atomic(self):
        from concurrent.futures import ThreadPoolExecutor
        from krugradeai.openrouter_budget import BudgetLedger
        settings=self.settings()
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        settings=fixture_ledger(EvaluationOpenRouterSettings(**settings))
        def reserve(i):
            try:BudgetLedger(settings).reserve(str(i),'0.0101');return True
            except Exception:return False
        with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(reserve,range(4)))
        self.assertEqual(sum(results),1)

    def test_final_serialized_output_and_exception_traceback_are_safe(self):
        import traceback
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        p=self.provider()
        native=json.dumps
        def serial(value,*a,**kw):
            if isinstance(value,dict) and value.get('review_reason')=='fixture':
                return '{"review_reason":"fixture-secret"}'
            return native(value,*a,**kw)
        with patch('krugradeai.openrouter_evaluation.json.dumps',side_effect=serial):
            with self.assertRaises(OpenRouterEvaluationError) as caught:p.generate('input')
        self.assertNotIn('fixture-secret',''.join(traceback.format_exception(caught.exception)))
        self.assertNotIn('fixture-secret',(self.root/'calls.jsonl').read_text())

    def test_no_replay_in_new_process(self):
        import subprocess,sys
        settings=self.settings()
        self.provider(settings=settings).generate('first')
        script="""import json,sys
from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
calls=[]
p=EvaluationOpenRouterProvider(model='test/model',settings=json.loads(sys.argv[1]),credential_loader=lambda:'fixture-secret',transport=lambda *a:calls.append(1))
try:p.generate('first')
except Exception:pass
assert not calls
"""
        result=subprocess.run([sys.executable,'-c',script,json.dumps(settings)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_two_models_settle_in_same_ledger(self):
        import sqlite3
        self.provider().generate('one')
        self.provider(model='test/other').generate('two')
        from contextlib import closing
        with closing(sqlite3.connect(self.root/'budget.sqlite3')) as db:
            rows=db.execute('SELECT status, actual FROM charges').fetchall()
        self.assertEqual(rows,[('settled','0.00002'),('settled','0.00002')])

    def test_missing_cost_keeps_reserved_charge(self):
        import sqlite3
        r=self.response();r['usage'].pop('cost')
        with self.assertRaises(Exception):self.provider(r).generate('first')
        from contextlib import closing
        with closing(sqlite3.connect(self.root/'budget.sqlite3')) as db:
            row=db.execute('SELECT reserved, actual, status FROM charges').fetchone()
        self.assertGreater(float(row[0]),0);self.assertIsNone(row[1]);self.assertEqual(row[2],'reserved')

    def test_changed_budget_cannot_reset_ledger(self):
        self.provider().generate('one')
        p=self.provider(settings=self.settings(max_cost_usd='1'))
        with self.assertRaises(Exception):p.generate('two')
        self.assertEqual(self.calls,[])

    def test_byok_and_inconsistent_usage_block_further_calls(self):
        for index,change in enumerate(({'is_byok':True},{'total_tokens':100},{'completion_tokens':101})):
            settings=self.settings(ledger_path=str(self.root/(str(index)+'.sqlite3')))
            r=self.response();r['usage'].update(change)
            with self.assertRaises(Exception):self.provider(r,settings=settings).generate('one')
            p=self.provider(settings=settings)
            with self.assertRaises(Exception):p.generate('two')
            self.assertEqual(self.calls,[])

    def test_unverified_token_bound_blocks_transport(self):
        settings=self.settings();settings['model_pricing']['test/model']['utf8_bound_verified']=False
        p=self.provider(settings=settings)
        with self.assertRaises(Exception):p.generate('input')
        self.assertEqual(self.calls,[])

    def test_concurrent_providers_dispatch_only_one_pending_request(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event,Lock
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
        fixture_ledger(self.settings())
        started=Event();release=Event();lock=Lock();calls=[]
        def transport(*a):
            with lock:calls.append(1)
            started.set()
            if not release.wait(5):raise RuntimeError('fixture timeout')
            return self.response()
        def first():
            p=EvaluationOpenRouterProvider(model='test/model',settings=self.settings(),
                credential_loader=lambda:'fixture-secret',transport=transport)
            return p.generate('first')
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(first)
            try:
                self.assertTrue(started.wait(5))
                p=EvaluationOpenRouterProvider(model='test/model',settings=self.settings(),
                    credential_loader=lambda:'fixture-secret',transport=transport)
                with self.assertRaises(Exception):p.generate('second')
                self.assertEqual(len(calls),1)
            finally:release.set()
            future.result()

class RemediationV2Tests(unittest.TestCase):
    setUp=SafetyTests.setUp
    settings=SafetyTests.settings
    response=SafetyTests.response
    provider=SafetyTests.provider
    def test_missing_ledger_never_created(self):
        from krugradeai.openrouter_budget import BudgetError
        p=self.provider(prepare=False)
        with self.assertRaises(BudgetError):p.generate('input')
        self.assertEqual(self.calls,[])
        self.assertFalse((self.root/'budget.sqlite3').exists())

    def test_partial_usage_restored(self):
        r=self.response();r['usage']={'prompt_tokens':11,'is_byok':False,'cost':'0.0002'}
        p=self.provider(r)
        with self.assertRaises(Exception):p.generate('input')
        self.assertEqual(p.last_usage['prompt_tokens'],11)
        self.assertIsNone(p.last_usage['completion_tokens'])
        self.assertEqual(p.last_cost_usd,'0.0002')

    def test_snapshot_secret_rejected_before_any_artifact(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        data=self.root/'data.jsonl';data.write_text(json.dumps(row(1,'development'))+'\n')
        prompt=self.root/'prompt.txt';prompt.write_text('fixture-secret')
        config=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',model='test/model',
            openrouter=self.settings(),max_calls=1,output_directory=str(self.root/'runs'),prompts=[{'name':'a','file':str(prompt)}])
        with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch('krugradeai.openrouter_evaluation.chat_request') as transport:
            with self.assertRaises(OpenRouterEvaluationError):run(config,live=True,authorize_external_data=True)
        transport.assert_not_called()
        self.assertFalse((self.root/'runs').exists())

    def test_old_attestation_is_not_readiness(self):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        values=self.settings()
        for price in values['model_pricing'].values():price.pop('evidence')
        values.pop('provider_spending_protection')
        c=EvaluationOpenRouterSettings(**values)
        self.assertTrue(c.readiness_errors(['test/model']))

    def test_damaged_ledger_never_rebuilt_or_changed(self):
        import sqlite3,hashlib
        from contextlib import closing
        from krugradeai.openrouter_budget import BudgetError
        for case in ('missing','empty','charges','metadata','truncated','invalid','version'):
            with self.subTest(case=case):
                settings=self.settings(ledger_path=str(self.root/(case+'.sqlite3')))
                path=Path(settings['ledger_path'])
                if case!='missing':fixture_ledger(settings)
                if case=='empty':path.write_bytes(b'')
                if case=='invalid':path.write_bytes(b'not sqlite')
                if case=='truncated':path.write_bytes(path.read_bytes()[:100])
                if case in ('charges','metadata','version'):
                    with closing(sqlite3.connect(path)) as db:
                        db.execute({'charges':'DROP TABLE charges','metadata':'DELETE FROM policy','version':'PRAGMA user_version=999'}[case]);db.commit()
                before=path.read_bytes() if path.exists() else None
                p=self.provider(settings=settings,prepare=False)
                with self.assertRaises(BudgetError):p.generate('input')
                self.assertEqual(self.calls,[])
                self.assertEqual(path.read_bytes() if path.exists() else None,before)

    def test_nested_input_and_metadata_secrets_never_persist(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        for field in ('response','metadata'):
            original=row(1,'development')
            if field=='response':original['response']['text']='fixture-secret'
            else:original['source_metadata']={'nested':{'items':['fixture-secret']}}
            data=self.root/(field+'.jsonl');data.write_text(json.dumps(original)+'\n')
            prompt=self.root/'prompt.txt';prompt.write_text('synthetic prompt')
            output=self.root/(field+'-runs')
            config=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',model='test/model',openrouter=self.settings(),max_calls=1,output_directory=str(output),prompts=[{'name':'a','file':str(prompt)}])
            with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch('krugradeai.openrouter_evaluation.chat_request') as transport:
                with self.assertRaises(OpenRouterEvaluationError):run(config,live=True,authorize_external_data=True)
            transport.assert_not_called();self.assertFalse(output.exists())

    def test_resume_without_provider_still_initializes_guard(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        data=self.root/'data.jsonl';data.write_text(json.dumps(row(1,'development'))+'\n')
        prompt=self.root/'prompt.txt';prompt.write_text('synthetic prompt')
        settings=self.settings();fixture_ledger(settings)
        config=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',model='test/model',openrouter=settings,max_calls=1,output_directory=str(self.root/'runs'),prompts=[{'name':'a','file':str(prompt)}])
        with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch('krugradeai.openrouter_evaluation.chat_request',return_value=self.response()):
            result=run(config,live=True,authorize_external_data=True)
        before={p.name:p.read_bytes() for p in Path(result['run_directory']).glob('*.json')}
        with patch('krugradeai.openrouter_evaluation.evaluation_key',side_effect=RuntimeError('fixture-secret')),patch('krugradeai.openrouter_evaluation.chat_request') as transport:
            with self.assertRaises(OpenRouterEvaluationError) as caught:run(resume=result['run_directory'],live=True,authorize_external_data=True)
        transport.assert_not_called();self.assertNotIn('fixture-secret',str(caught.exception))
        self.assertEqual(before,{p.name:p.read_bytes() for p in Path(result['run_directory']).glob('*.json')})
        with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret') as key,patch('krugradeai.openrouter_evaluation.chat_request') as transport:
            resumed=run(resume=result['run_directory'],live=True,authorize_external_data=True)
        key.assert_called_once();transport.assert_not_called();self.assertEqual(resumed['attempts'],1)

    def test_partial_input_output_and_cost_are_retained(self):
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        for index,usage in enumerate(({'prompt_tokens':11},{'completion_tokens':7},{'cost':'0.0003'})):
            p=self.provider(self.response(usage=usage),settings=self.settings(ledger_path=str(self.root/(str(index)+'.sqlite3'))))
            with self.assertRaises(OpenRouterEvaluationError):p.generate('input')
            for field in ('prompt_tokens','completion_tokens','total_tokens'):
                self.assertEqual(p.last_usage[field],usage.get(field))
            self.assertEqual(p.last_cost_usd,usage.get('cost'))
            self.assertEqual(p.last_usage['provider_usage'],usage)

    def test_each_evidence_requires_approval_and_validity(self):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        for category in ('input_pricing','output_pricing','tokenizer','framing','additional_billables'):
            values=self.settings();record=values['model_pricing']['test/model']['evidence'][category]
            record['operator_approved']=False
            c=EvaluationOpenRouterSettings(**values)
            self.assertIn('evidence_not_operator_approved',c.readiness_errors(['test/model']))
            self.assertTrue(c.evidence_status(['test/model'])['test/model'][category]['structurally_valid'])
            record['operator_approved']=True;record['verified_at']='2000-01-01T00:00:00Z';record['valid_until']='2000-01-02T00:00:00Z'
            self.assertIn('invalid_or_expired_evidence',EvaluationOpenRouterSettings(**values).readiness_errors(['test/model']))
        values=self.settings();values['provider_spending_protection']['evidence']['operator_approved']=False
        self.assertIn('evidence_not_operator_approved',EvaluationOpenRouterSettings(**values).readiness_errors(['test/model']))

    def test_invalid_output_blocks_second_model_across_processes(self):
        import subprocess,sys,time,sqlite3
        from contextlib import closing
        settings=self.settings();fixture_ledger(settings)
        entered=self.root/'entered';release=self.root/'release'
        first="""import sys,json,time
from pathlib import Path
from unittest.mock import patch
from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
from krugradeai.grader import CLIGraderResponse
settings=json.loads(sys.argv[1]);entered=Path(sys.argv[2]);release=Path(sys.argv[3])
def validate(*args,**kwargs):
    entered.touch()
    deadline=time.monotonic()+15
    while not release.exists():
        if time.monotonic()>deadline:raise RuntimeError('fixture timeout')
        time.sleep(.01)
    raise ValueError('invalid fixture output')
response={'model':'test/model','usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20,'cost':'0.00002','is_byok':False},'choices':[{'finish_reason':'stop','message':{'content':'{"result":{"human_review_required":true,"review_reason":"fixture"}}'}}]}
p=EvaluationOpenRouterProvider(model='test/model',settings=settings,credential_loader=lambda:'fixture-secret',transport=lambda *a:response)
with patch.object(CLIGraderResponse,'model_validate',side_effect=validate):
    try:p.generate('first')
    except Exception:print('rejected')
"""
        second="""import sys,json
from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
from krugradeai.openrouter_budget import BudgetError
calls=[]
p=EvaluationOpenRouterProvider(model='test/other',settings=json.loads(sys.argv[1]),credential_loader=lambda:'fixture-secret',transport=lambda *a:calls.append(1))
try:p.generate('second');raise AssertionError('should block')
except BudgetError:pass
assert not calls
print('blocked')
"""
        child=subprocess.Popen([sys.executable,'-B','-c',first,json.dumps(settings),str(entered),str(release)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            deadline=time.monotonic()+10
            while not entered.exists() and time.monotonic()<deadline:time.sleep(.01)
            self.assertTrue(entered.exists())
            while_pending=subprocess.run([sys.executable,'-B','-c',second,json.dumps(settings)],capture_output=True,text=True,timeout=10)
            self.assertEqual(while_pending.returncode,0,while_pending.stderr)
        finally:release.touch();out,err=child.communicate(timeout=10)
        self.assertEqual(child.returncode,0,err);self.assertIn('rejected',out)
        after_halt=subprocess.run([sys.executable,'-B','-c',second,json.dumps(settings)],capture_output=True,text=True,timeout=10)
        self.assertEqual(after_halt.returncode,0,after_halt.stderr)
        with closing(sqlite3.connect(settings['ledger_path'])) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM charges').fetchone()[0],1)
            self.assertEqual(db.execute('SELECT halted FROM policy').fetchone()[0],1)

    def test_cap_fingerprint_mismatch_blocks_before_dispatch(self):
        from krugradeai.openrouter_evaluation import OpenRouterEvaluationError
        settings=self.settings()
        settings['provider_spending_protection']['credential_sha256']='a'*64
        settings['provider_spending_protection']['evidence']['claims']['credential_sha256']='a'*64
        p=self.provider(settings=settings)
        with self.assertRaises(OpenRouterEvaluationError) as caught:p.generate('input')
        self.assertEqual(caught.exception.stage,'credential_guard_unavailable');self.assertEqual(self.calls,[])

    def test_old_verification_with_future_expiry_is_invalid(self):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        values=self.settings()
        values['model_pricing']['test/model']['evidence']['tokenizer']['verified_at']='2000-01-01T00:00:00Z'
        self.assertIn('invalid_or_expired_evidence',EvaluationOpenRouterSettings(**values).readiness_errors(['test/model']))

    def test_rubric_failure_halts_before_next_variant(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        import sqlite3
        from contextlib import closing
        data=self.root/'data.jsonl';data.write_text(json.dumps(row(1,'development'))+'\n')
        prompt=self.root/'prompt.txt';prompt.write_text('synthetic prompt')
        settings=self.settings();fixture_ledger(settings)
        c=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',model='test/model',openrouter=settings,
            experiment_type='model_comparison',max_calls=2,output_directory=str(self.root/'runs'),
            prompts=[{'name':'a','file':str(prompt),'model':'test/model'},{'name':'b','file':str(prompt),'model':'test/other'}])
        r=self.response();r['choices'][0]['message']['content']=json.dumps({'result':{'criterion_scores':[{'criterion_id':'c','score':'999','rationale':'fixture'}],'total_score':'999','overall_feedback':'fixture'}})
        with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch('krugradeai.openrouter_evaluation.chat_request',return_value=r) as transport:
            result=run(c,live=True,authorize_external_data=True)
        self.assertEqual(transport.call_count,1)
        self.assertEqual(result['metrics']['a']['overall']['rates']['invalid']['numerator'],1)
        with closing(sqlite3.connect(settings['ledger_path'])) as db:
            self.assertEqual(db.execute('SELECT halted FROM policy').fetchone()[0],1)
            self.assertEqual(db.execute('SELECT status FROM charges').fetchone()[0],'reserved')

    def test_checkpoint_failure_cannot_release_reservation(self):
        from test_training_data import row
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_runner import run
        from krugradeai.openrouter_budget import BudgetError,BudgetLedger
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        data=self.root/'data.jsonl';data.write_text(json.dumps(row(1,'development'))+'\n')
        prompt=self.root/'prompt.txt';prompt.write_text('synthetic prompt')
        settings=self.settings();fixture_ledger(settings)
        c=EvaluationConfig(dataset=str(data),split='development',provider='openrouter',model='test/model',openrouter=settings,max_calls=1,output_directory=str(self.root/'runs'),prompts=[{'name':'a','file':str(prompt)}])
        original=Path.replace
        def replace(path,target):
            if path.name=='checkpoint.json.tmp' and any(e['status']=='completed' for e in json.loads(path.read_text()).get('entries',[])):
                raise OSError('artificial checkpoint failure')
            return original(path,target)
        with patch('krugradeai.openrouter_evaluation.evaluation_key',return_value='fixture-secret'),patch('krugradeai.openrouter_evaluation.chat_request',return_value=self.response()) as transport,patch.object(Path,'replace',replace):
            with self.assertRaises(OSError):run(c,live=True,authorize_external_data=True)
        self.assertEqual(transport.call_count,1)
        with self.assertRaises(BudgetError):BudgetLedger(EvaluationOpenRouterSettings(**settings)).reserve('next','0.01')
        for path in (self.root/'runs').rglob('*'):
            if path.is_file():self.assertNotIn(b'fixture-secret',path.read_bytes())

    def test_process_crash_keeps_unresolved_charge(self):
        import subprocess,sys,sqlite3
        from contextlib import closing
        from krugradeai.openrouter_budget import BudgetError
        settings=self.settings();fixture_ledger(settings)
        script="""import os,sys,json
from krugradeai.openrouter_evaluation import EvaluationOpenRouterProvider
p=EvaluationOpenRouterProvider(model='test/model',settings=json.loads(sys.argv[1]),credential_loader=lambda:'fixture-secret',transport=lambda *a:os._exit(17))
p.generate('crashed fixture request')
"""
        result=subprocess.run([sys.executable,'-B','-c',script,json.dumps(settings)],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,17)
        path=Path(settings['ledger_path']);before=path.read_bytes()
        p=self.provider(settings=settings,prepare=False)
        with self.assertRaises(BudgetError):p.generate('next request')
        self.assertEqual(self.calls,[]);self.assertEqual(path.read_bytes(),before)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute('SELECT status,actual FROM charges').fetchone(),('reserved',None))

    def test_v2_pilot_cannot_bypass_safeguards_via_legacy_transport(self):
        from krugradeai.evaluation_config import EvaluationConfig
        with self.assertRaisesRegex(ValueError,'evaluation transport'):
            EvaluationConfig(dataset='unused.jsonl',split='development',provider='openrouter',pilot_profile='human_reference_five',
                prompts=[{'name':'a','file':'unused.txt'}],openrouter={'key_file':'unused.env','budget_directory':'unused-budget',
                    'prompt_price_per_million':'1','completion_price_per_million':'1'})

if __name__=='__main__':unittest.main()
