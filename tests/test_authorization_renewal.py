import unittest
from datetime import datetime,timezone,timedelta
from unittest.mock import patch


class RenewalTests(unittest.TestCase):
    def test_ledger_renewal_preserves_charges_and_rejects_other_changes(self):
        from test_benchmark_activation import ActivationTests
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        f=ActivationTests();self.addCleanup(f.doCleanups)
        ledger,_,active,rid=f.fixture();ledger.activate_policy(active,lambda:None,operator_confirmed=True)
        ledger=BudgetLedger(active)
        new=active.model_copy(update={'controlled_benchmark':active.controlled_benchmark.model_copy(update={'expires_at':datetime.now(timezone.utc)+timedelta(hours=5),'approval_sha256':'e'*64})})
        self.assertTrue(hasattr(ledger,'renew_authorization'))
        with self.assertRaises(BudgetError):ledger.renew_authorization(new,lambda:None)
        with self.assertRaises(BudgetError):ledger.renew_authorization(new.model_copy(update={'max_tokens':1}),lambda:None,operator_confirmed=True)
        with self.assertRaises(BudgetError):ledger.renew_authorization(new,lambda:(_ for _ in ()).throw(OSError()),operator_confirmed=True)
        ledger.verify()
        ledger.renew_authorization(new,lambda:None,operator_confirmed=True)
        target=BudgetLedger(new);target.verify()
        with target.transaction() as db:self.assertEqual(db.execute('select actual,status from charges where request_id=?',(rid,)).fetchone(),('0.02546','settled'))
        with self.assertRaises(BudgetError):target.reserve_smoke(rid,'.12546',model='google/gemini-4-argon')

    def test_explicit_renewal_crash_recovery_scope_and_no_replay(self):
        from test_full_benchmark_policy import FullPolicyTests,MODELS
        from krugradeai import evaluation_activation as a,evaluation_renewal as r,openrouter_evaluation as oe
        from krugradeai.evaluation_migration import migrate_run
        from krugradeai.evaluation_runner import _inputs,_verify,recovered_failure_keys,run
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        f=FullPolicyTests();self.addCleanup(f.doCleanups)
        d,_,approval,calls,_,_=f.runner_fixture();migrate_run(d,approval,operator_confirmed=True)
        c,*_=_inputs(d);p=c.openrouter.controlled_benchmark
        evidence=dict(operator_approved=True,independently_verified=False,credential_sha256=c.openrouter.provider_spending_protection.credential_sha256,selection_sha256=p.selection_sha256,expires_at=p.expires_at.isoformat(),maximum_primary_attempts=200,provider_limit_usd='15',cumulative_key_usage_stop_usd='12',retention_accepted=p.retention_accepted,provider_routes={m:v.endpoint for m,v in c.openrouter.model_policies.items()},byok_excluded_by_operator={m:True for m in MODELS})
        with patch.object(a,'authenticated_metadata',oe.authenticated_metadata):a.activate_run(d,evidence,operator_confirmed=True)
        old,*_=_inputs(d);originals={n:(d/n).read_bytes() for n in ('checkpoint.json','activation.json','migration.json','recovery.json')}
        expiry=datetime.now(timezone.utc)+timedelta(hours=5)
        snapshot=dict(limit=15,limit_reset=None,usage='.12546',limit_remaining='14.87454',byok_usage=0)
        native=r.durable_write
        def crash(path,data,guard):
            if path==d/'manifest.json':raise OSError('fixture')
            return native(path,data,guard)
        with patch.object(r,'authenticated_metadata',return_value=snapshot):
            with patch.object(r,'durable_write',side_effect=crash):
                with self.assertRaises(BudgetError):r.renew_run(d,expiry,operator_confirmed=True)
            BudgetLedger(old.openrouter).verify()
            result=r.renew_run(d,expiry,operator_confirmed=True)
            self.assertEqual(result['status'],'renewed')
        for n,b in originals.items():self.assertEqual((d/n).read_bytes(),b)
        c,*_=_inputs(d);self.assertEqual(c.openrouter.controlled_benchmark.expires_at,expiry)
        m,s=_verify(d);self.assertEqual(len(recovered_failure_keys(d,m,s)),1)
        BudgetLedger(c.openrouter).verify()
        with self.assertRaises(ValueError):run(resume=d,live=True,authorize_external_data=True,only_model=MODELS[1])
        run(resume=d,live=True,authorize_external_data=True,only_model=MODELS[0],stop_after_records=1)
        self.assertEqual(len(calls),1)
