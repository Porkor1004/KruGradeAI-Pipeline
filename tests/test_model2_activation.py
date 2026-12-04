import unittest
from datetime import datetime,timezone,timedelta

class Model2ActivationTests(unittest.TestCase):
    def test_separate_activation_crash_resume_and_model2_only(self):
        from unittest.mock import patch
        from test_full_benchmark_policy import FullPolicyTests,MODELS
        from krugradeai import evaluation_activation as a,evaluation_model2 as target,openrouter_evaluation as oe
        from krugradeai.evaluation_migration import migrate_run
        from krugradeai.evaluation_runner import _inputs,_verify,run,recovered_failure_keys
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        from krugradeai.training_data import digest
        f=FullPolicyTests();self.addCleanup(f.doCleanups)
        parent,_,approval,calls,_,_=f.runner_fixture();migrate_run(parent,approval,operator_confirmed=True)
        c,*_=_inputs(parent);p=c.openrouter.controlled_benchmark
        evidence=dict(operator_approved=True,independently_verified=False,credential_sha256=c.openrouter.provider_spending_protection.credential_sha256,selection_sha256=p.selection_sha256,expires_at=p.expires_at.isoformat(),maximum_primary_attempts=200,provider_limit_usd='15',cumulative_key_usage_stop_usd='12',retention_accepted=p.retention_accepted,provider_routes={m:v.endpoint for m,v in c.openrouter.model_policies.items()},byok_excluded_by_operator={m:True for m in MODELS})
        with patch.object(a,'authenticated_metadata',oe.authenticated_metadata):a.activate_run(parent,evidence,operator_confirmed=True)
        run(resume=parent,live=True,authorize_external_data=True,only_model=MODELS[0])
        self.assertEqual(len(calls),50)
        # The OS coordination lock is touched; every result, receipt and checkpoint must stay byte-identical.
        files={str(p.relative_to(parent)):digest(p.read_bytes()) for p in parent.rglob('*') if p.is_file() and p.name!='writer.lock'}
        child=parent.parent/'model2';expiry=datetime.now(timezone.utc)+timedelta(hours=8)
        old,*_=_inputs(parent);native=target.durable_write
        def crash(path,data,guard):
            if path==child/'manifest.json' and (child/'model2-activation.json').exists():raise OSError('fixture interruption')
            return native(path,data,guard)
        with patch.object(target,'authenticated_metadata',oe.authenticated_metadata):
            with patch.object(target,'durable_write',side_effect=crash):
                with self.assertRaises(BudgetError):target.activate_model2(parent,child,expiry,operator_confirmed=True)
            BudgetLedger(old.openrouter).verify()
            target.activate_model2(parent,child,expiry,operator_confirmed=True)
        self.assertEqual(files,{str(p.relative_to(parent)):digest(p.read_bytes()) for p in parent.rglob('*') if p.is_file() and p.name!='writer.lock'})
        for model in (MODELS[0],MODELS[2],MODELS[3]):
            with self.assertRaises(ValueError):run(resume=child,live=True,authorize_external_data=True,only_model=model)
        # Simulate delayed post-response accounting, then recover the same paid Model 2 response.
        metadata=oe.authenticated_metadata
        def delayed(path,*args):
            result=metadata(path,*args)
            if path=='key' and len(calls)>50:
                result=dict(result,usage=str(__import__('decimal').Decimal('.1')+50*__import__('decimal').Decimal('.02546')),limit_remaining=str(15-(__import__('decimal').Decimal('.1')+50*__import__('decimal').Decimal('.02546'))))
            return result
        with patch.object(oe,'authenticated_metadata',side_effect=delayed),patch.object(oe.time,'sleep'):
            run(resume=child,live=True,authorize_external_data=True,only_model=MODELS[1],stop_after_records=1)
        self.assertEqual(len(calls),51);self.assertEqual(calls[-1],MODELS[1])
        from krugradeai import evaluation_response_recovery as recovery
        def complete_metadata(path,*args):
            result=metadata(path,*args)
            if path!='key':result=dict(result,finish_reason='stop')
            return result
        with patch.object(recovery,'authenticated_metadata',side_effect=complete_metadata),patch.object(oe,'authenticated_metadata',side_effect=complete_metadata):
            recovery.recover_saved(child,position=51,operator_confirmed=True)
        m,s=_verify(child);self.assertEqual(len(recovered_failure_keys(child,m,s)),1)
        run(resume=child,live=True,authorize_external_data=True,only_model=MODELS[1],stop_after_records=1)
        self.assertEqual(len(calls),51)
        self.assertEqual(files,{str(p.relative_to(parent)):digest(p.read_bytes()) for p in parent.rglob('*') if p.is_file() and p.name!='writer.lock'})

    def test_ledger_model2_renewal_preserves_history_and_budget(self):
        from test_benchmark_activation import ActivationTests
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        from krugradeai.openrouter_evaluation import BENCHMARK_MODELS
        f=ActivationTests();self.addCleanup(f.doCleanups)
        ledger,_,active,_=f.fixture();ledger.activate_policy(active,lambda:None,operator_confirmed=True);ledger=BudgetLedger(active)
        usage=active.controlled_benchmark.baseline_key_usage+__import__('decimal').Decimal('.02546')
        for rid in active.controlled_benchmark.ordered_requests()[1:50]:
            ledger.reserve_smoke(rid,usage,model=BENCHMARK_MODELS[0]);ledger.settle(rid,'.001');usage+=__import__('decimal').Decimal('.001')
        new=active.model_copy(update={'controlled_benchmark':active.controlled_benchmark.model_copy(update={'expires_at':datetime.now(timezone.utc)+timedelta(hours=8),'approval_sha256':'e'*64})})
        with ledger.transaction() as db:before=db.execute('select * from charges order by request_id').fetchall()
        ledger.renew_authorization(new,lambda:None,model=BENCHMARK_MODELS[1],operator_confirmed=True)
        target=BudgetLedger(new);target.verify()
        with target.transaction() as db:self.assertEqual(before,db.execute('select * from charges order by request_id').fetchall())
        with self.assertRaises(BudgetError):target.reserve_smoke(new.controlled_benchmark.ordered_requests()[100],usage,model=BENCHMARK_MODELS[2])
        target.reserve_smoke(new.controlled_benchmark.ordered_requests()[50],usage,model=BENCHMARK_MODELS[1])

    def test_expiry_above_24_hours_stays_blocked(self):
        from test_benchmark_activation import ActivationTests
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        f=ActivationTests();self.addCleanup(f.doCleanups)
        ledger,_,active,_=f.fixture();ledger.activate_policy(active,lambda:None,operator_confirmed=True)
        later=active.model_copy(update={'controlled_benchmark':active.controlled_benchmark.model_copy(update={'expires_at':datetime.now(timezone.utc)+timedelta(hours=28)})})
        with self.assertRaises(BudgetError):BudgetLedger(active).renew_authorization(later,lambda:None,model='anthropic/claude-fable-5.1',operator_confirmed=True)
