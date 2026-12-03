import hashlib
import unittest
import json
from pathlib import Path


class ChargedRecoveryTests(unittest.TestCase):
    def fixture(self):
        from test_controlled_smoke import ControlledSmokeTests,MODEL
        from krugradeai.openrouter_budget import BudgetLedger,initialize_ledger
        f=ControlledSmokeTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        settings=f.settings();initialize_ledger(settings,operator_confirmed=True)
        ledger=BudgetLedger(settings);prefix=hashlib.sha256(MODEL.encode()).hexdigest()+':'
        rid=prefix+settings.controlled_smoke.request_sha256[0]
        ledger.reserve_smoke(rid,'.1',model=MODEL);ledger.halt(rid,'.02546')
        return ledger,rid,settings,prefix

    def test_accounting_recovery_requires_confirmation_and_preserves_charge(self):
        from krugradeai.openrouter_budget import BudgetError
        ledger,rid,settings,prefix=self.fixture()
        self.assertTrue(hasattr(ledger,'recover_charge'))
        with self.assertRaises(BudgetError):ledger.recover_charge(rid,'.02546','.12546',lambda:None)
        with self.assertRaises(BudgetError):ledger.recover_charge(rid,'.02','.12546',lambda:None,operator_confirmed=True)
        ledger.recover_charge(rid,'.02546','.12546',lambda:None,operator_confirmed=True)
        ledger.verify()
        with self.assertRaises(BudgetError):ledger.reserve_smoke(rid,'.12546',model=settings.controlled_smoke.model)
        maximum=ledger.reserve_smoke(prefix+settings.controlled_smoke.request_sha256[1],'.12546',model=settings.controlled_smoke.model)
        self.assertEqual(str(maximum),'11.87454')

    def test_resume_skips_only_explicitly_reconciled_failed_record(self):
        from krugradeai import evaluation_runner as runner
        self.assertTrue(hasattr(runner,'recovered_failure_keys'))
        from test_reusable_evaluation import EvaluationTests
        from krugradeai.providers import LLMProvider
        from krugradeai.training import checked,seal,write_json
        from krugradeai.training_data import digest
        f=EvaluationTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        config=f.config(execution_order='model_major',failure_policy='stop');calls=[]
        class Fake(LLMProvider):
            def generate(self,request):
                calls.append(request)
                if len(calls)==1:raise RuntimeError('fixture failure')
                return f.score()
        result=runner.run(config,provider_factory=lambda *a:Fake());directory=Path(result['run_directory'])
        runner.run(resume=directory,provider_factory=lambda *a:Fake());self.assertEqual(len(calls),1)
        state=checked(directory/'checkpoint.json');entry=state['entries'][0]
        entry.update(cost_usd='.02546',request_id='gen-fixture',accounting_reconciled=True)
        write_json(directory/'checkpoint.json',seal(state))
        manifest=checked(directory/'manifest.json')
        receipt=dict(operator_confirmed=True,disposition='charged_failed_response_unavailable',experiment_id=state['experiment_id'],
            entry_key=entry['key'],generation_id='gen-fixture',actual_cost_usd='.02546',inputs_sha256=manifest['files']['inputs.json'],new_code_hashes=runner.code_hashes())
        write_json(directory/'recovery.json',seal(receipt));manifest['files']['recovery.json']=digest((directory/'recovery.json').read_bytes())
        write_json(directory/'manifest.json',seal(manifest))
        result=runner.run(resume=directory,provider_factory=lambda *a:Fake())
        self.assertEqual(len(calls),3);self.assertEqual(result['attempts'],3)
        runner.run(resume=directory,provider_factory=lambda *a:Fake());self.assertEqual(len(calls),3)

    def test_checkpoint_write_failure_rolls_back_and_keeps_halt(self):
        from krugradeai.openrouter_budget import BudgetError
        ledger,rid,_,_=self.fixture()
        self.assertTrue(hasattr(ledger,'recover_charge'))
        def crash():raise OSError('fixture')
        with self.assertRaises(BudgetError):ledger.recover_charge(rid,'.02546','.12546',crash,operator_confirmed=True)
        with self.assertRaises(BudgetError):ledger.verify()
        ledger.recover_charge(rid,'.02546','.12546',lambda:None,operator_confirmed=True)
        ledger.verify()
