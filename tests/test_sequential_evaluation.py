"""Offline synthetic sequential execution and operational budget regressions."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

class SequentialTests(unittest.TestCase):
    def fixture(self):
        from test_reusable_evaluation import EvaluationTests
        f=EvaluationTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        return f

    def test_model_major_resume_without_replay(self):
        from krugradeai.evaluation_runner import run
        from krugradeai.providers import LLMProvider
        f=self.fixture();calls=[]
        c=f.config(execution_order='model_major',prompts=[dict(name=n,file=str(f.prompt)) for n in ('first','second')])
        class Fake(LLMProvider):
            def __init__(self,name):self.name=name
            def generate(self,request):calls.append(self.name);return f.score()
        factory=lambda v,*a:Fake(v['name'])
        a=run(c,provider_factory=factory,stop_after_records=1)
        self.assertEqual(calls,['first'])
        b=run(resume=a['run_directory'],provider_factory=factory)
        self.assertEqual(calls,['first']*3+['second']*3)
        self.assertEqual(b['attempts'],6)
        run(resume=a['run_directory'],provider_factory=factory)
        self.assertEqual(len(calls),6)

    def test_budget_stop_is_not_dispatched_or_counted(self):
        from krugradeai.evaluation_runner import run
        from krugradeai.openrouter_budget import BudgetExhausted
        from krugradeai.providers import LLMProvider
        f=self.fixture();calls=[]
        c=f.config(execution_order='model_major',prompts=[dict(name=n,file=str(f.prompt)) for n in ('first','second')])
        class Fake(LLMProvider):
            def generate(self,request):
                if calls:raise BudgetExhausted()
                calls.append('dispatched');return f.score()
        a=run(c,provider_factory=lambda *a:Fake())
        self.assertEqual(a['status'],'budget_exhausted')
        self.assertEqual(a['attempts'],1)
        self.assertEqual(len(calls),1)
        state=json.loads((Path(a['run_directory'])/'checkpoint.json').read_text())
        self.assertEqual(len(state['entries']),1)
        self.assertEqual(len(state['outcomes']),1)

    def test_ledger_exhaustion_is_atomic_and_pending_still_fails_closed(self):
        from test_openrouter_evaluation import SafetyTests,fixture_ledger
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError,BudgetExhausted
        f=self.fixture();s=SafetyTests();s.root=f.root
        ledger=BudgetLedger(fixture_ledger(s.settings(max_cost_usd='1')))
        ledger.reserve('one','0.6');ledger.settle('one','0.6')
        with self.assertRaises(BudgetExhausted):ledger.reserve('two','0.5')
        ledger.verify();ledger.reserve('two','0.4')
        with self.assertRaises(BudgetError) as caught:ledger.reserve('three','0.1')
        self.assertNotIsInstance(caught.exception,BudgetExhausted)
        ledger.settle('two','0.3');ledger.verify()

    def test_explicit_initialization_is_idempotent_and_rejects_corruption(self):
        from test_openrouter_evaluation import SafetyTests
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        from krugradeai.openrouter_budget import ensure_initialized,BudgetLedger,BudgetError
        f=self.fixture();s=SafetyTests();s.root=f.root
        settings=EvaluationOpenRouterSettings.model_validate(s.settings(max_cost_usd="1"))
        with self.assertRaises(BudgetError):ensure_initialized(settings)
        with patch.object(EvaluationOpenRouterSettings,'readiness_errors',return_value=[]):
            ensure_initialized(settings,operator_confirmed=True)
            ledger=BudgetLedger(settings);ledger.reserve('one','0.1');ledger.settle('one','0.05')
            before=Path(settings.ledger_path).read_bytes()
            ensure_initialized(settings,operator_confirmed=True)
            self.assertEqual(before,Path(settings.ledger_path).read_bytes())
            Path(settings.ledger_path).write_bytes(b'corrupt')
            with self.assertRaises(BudgetError):ensure_initialized(settings,operator_confirmed=True)
            self.assertEqual(Path(settings.ledger_path).read_bytes(),b'corrupt')

    def test_full_model_and_smoke_failure_stop(self):
        from krugradeai.evaluation_runner import run
        from krugradeai.providers import LLMProvider
        from test_training_data import row
        f=self.fixture()
        f.dataset.write_text(''.join(json.dumps(row(i,'validation','Math'))+'\n' for i in range(100)))
        c=f.config(execution_order='model_major',max_calls=200,failure_policy='stop',prompts=[dict(name=n,file=str(f.prompt)) for n in ('first','second')])
        calls=[]
        class Fake(LLMProvider):
            def __init__(self,name):self.name=name
            def generate(self,request):calls.append(self.name);return f.score()
        a=run(c,provider_factory=lambda v,*a:Fake(v['name']))
        self.assertEqual(calls,['first']*100+['second']*100)
        self.assertEqual(a['attempts'],200)

    def test_uncertain_request_is_never_replayed_or_skipped_on_resume(self):
        from krugradeai.evaluation_runner import run
        from krugradeai.providers import LLMProvider
        f=self.fixture();calls=[]
        c=f.config(execution_order='model_major',failure_policy='stop',prompts=[dict(name=n,file=str(f.prompt)) for n in ('first','second')])
        class Crash(LLMProvider):
            def generate(self,request):calls.append('one');raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):run(c,provider_factory=lambda *a:Crash())
        directory=next((f.root/'runs').iterdir())
        run(resume=directory,provider_factory=lambda *a:Crash())
        run(resume=directory,provider_factory=lambda *a:Crash())
        self.assertEqual(calls,['one'])

    def test_provider_budget_exhaustion_never_calls_transport(self):
        from test_openrouter_evaluation import SafetyTests
        from krugradeai.openrouter_budget import BudgetExhausted,BudgetLedger
        f=self.fixture();s=SafetyTests();s.root=f.root
        provider=s.provider(settings=s.settings(max_cost_usd='0.001'))
        with self.assertRaises(BudgetExhausted):provider.generate('synthetic input')
        self.assertEqual(s.calls,[])
        BudgetLedger(provider.settings).verify()
