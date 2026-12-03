import unittest
from decimal import Decimal
from datetime import datetime,timezone,timedelta

class ActivationTests(unittest.TestCase):
    def fixture(self):
        from test_full_benchmark_policy import FullPolicyTests,MODELS
        from krugradeai.openrouter_budget import BudgetLedger
        f=FullPolicyTests();self.addCleanup(f.doCleanups)
        old,ledger,rid=f.fixture();pending=f.expanded(old,False)
        ledger.migrate_policy(pending,lambda:None,operator_confirmed=True)
        active=pending.model_copy(update={'controlled_benchmark':pending.controlled_benchmark.model_copy(update={'byok_excluded_by_operator':{m:True for m in MODELS},'approval_sha256':'d'*64})})
        return BudgetLedger(pending),pending,active,rid

    def test_activation_keeps_charge_and_rejects_scope_or_expiry_changes(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        ledger,pending,active,rid=self.fixture()
        self.assertTrue(hasattr(ledger,'activate_policy'))
        with self.assertRaises(BudgetError):ledger.activate_policy(active,lambda:None)
        extended=active.model_copy(update={'controlled_benchmark':active.controlled_benchmark.model_copy(update={'expires_at':datetime.now(timezone.utc)+timedelta(hours=2)})})
        with self.assertRaises(BudgetError):ledger.activate_policy(extended,lambda:None,operator_confirmed=True)
        ledger.activate_policy(active,lambda:None,operator_confirmed=True)
        new=BudgetLedger(active);new.verify()
        with new.transaction() as db:self.assertEqual(db.execute('select actual,status from charges where request_id=?',(rid,)).fetchone(),('0.02546','settled'))
        with self.assertRaises(BudgetError):new.reserve_smoke(rid,'.12546',model='google/gemini-4-argon')

    def test_activation_write_failure_and_pending_charge_fail_closed(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        ledger,pending,active,_=self.fixture()
        self.assertTrue(hasattr(ledger,'activate_policy'))
        def crash():raise OSError('fixture')
        with self.assertRaises(BudgetError):ledger.activate_policy(active,crash,operator_confirmed=True)
        ledger.verify()
        with self.assertRaises(BudgetError):BudgetLedger(active).verify()
        with ledger.transaction() as db:db.execute("update charges set status='reserved'")
        with self.assertRaises(BudgetError):ledger.activate_policy(active,lambda:None,operator_confirmed=True)

    def test_authoritative_dated_identities_only(self):
        from krugradeai.openrouter_evaluation import verify_model_identity
        pairs=[('anthropic/claude-fable-5.1','anthropic/claude-fable-5.1-20260831'),('google/gemini-3.8-flash','google/gemini-3.8-flash-20260902'),('z-ai/glm-5.3-flash','z-ai/glm-5.3-flash-20260826')]
        for requested,canonical in pairs:
            self.assertEqual(verify_model_identity(requested,canonical),canonical)
            with self.assertRaises(Exception):verify_model_identity(requested,canonical+'-unexpected')

    def test_activation_receipt_chain_crash_resume_and_no_replay(self):
        from test_full_benchmark_policy import FullPolicyTests,MODELS
        from krugradeai import evaluation_activation as activation
        from krugradeai.evaluation_migration import migrate_run
        from krugradeai.evaluation_runner import _verify,_inputs,run,recovered_failure_keys
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        from unittest.mock import patch
        f=FullPolicyTests();self.addCleanup(f.doCleanups)
        directory,_,approval,calls,_,_=f.runner_fixture();migrate_run(directory,approval,operator_confirmed=True)
        from krugradeai import openrouter_evaluation
        metadata_patch=patch.object(activation,'authenticated_metadata',openrouter_evaluation.authenticated_metadata)
        metadata_patch.start();self.addCleanup(metadata_patch.stop)
        old,*_=_inputs(directory);policy=old.openrouter.controlled_benchmark
        evidence=dict(operator_approved=True,independently_verified=False,credential_sha256=old.openrouter.provider_spending_protection.credential_sha256,selection_sha256=policy.selection_sha256,expires_at=policy.expires_at.isoformat(),maximum_primary_attempts=200,provider_limit_usd='15',cumulative_key_usage_stop_usd='12',retention_accepted=policy.retention_accepted,provider_routes={m:p.endpoint for m,p in old.openrouter.model_policies.items()},byok_excluded_by_operator={m:True for m in MODELS})
        originals={n:(directory/n).read_bytes() for n in ('checkpoint.json','migration.json','recovery.json')}
        native=activation.durable_write
        def crash(path,data,guard):
            if path==directory/'manifest.json':raise OSError('simulated crash')
            return native(path,data,guard)
        with patch.object(activation,'durable_write',side_effect=crash):
            with self.assertRaises(BudgetError):activation.activate_run(directory,evidence,operator_confirmed=True)
        BudgetLedger(old.openrouter).verify()
        with self.assertRaises(ValueError):_verify(directory)
        activation.activate_run(directory,evidence,operator_confirmed=True)
        for n,b in originals.items():self.assertEqual((directory/n).read_bytes(),b)
        m,s=_verify(directory);self.assertEqual(len(recovered_failure_keys(directory,m,s)),1)
        new,*_=_inputs(directory);BudgetLedger(new.openrouter).verify();self.assertFalse(new.preparation_only)
        result=run(resume=directory,live=True,authorize_external_data=True,stop_after_records=2)
        self.assertEqual(result['attempts'],2);self.assertEqual(calls,[MODELS[0],MODELS[0]])

    def test_pricing_binding_requires_exact_official_route_and_unchanged_ceilings(self):
        from krugradeai import openrouter_evaluation as evaluation
        self.assertTrue(hasattr(evaluation,'bind_pricing_evidence'))
        _,pending,active,_=self.fixture();evidence=[]
        for m,p in active.model_pricing.items():
            evidence.append(dict(model=m,source=p.pricing_source,checked_at=datetime.now(timezone.utc).isoformat(),endpoints=[dict(tag=active.model_policies[m].endpoint,status=0,service_tier=None,pricing={'prompt':str(p.input_usd_per_million/1000000),'completion':str(p.output_usd_per_million/1000000)})]))
        # Fixtures use a shared source; correct each to its own official endpoint.
        prices={m:p.model_copy(update={'pricing_source':'https://openrouter.ai/api/v1/models/'+m+'/endpoints','pricing_verified_at':None}) for m,p in active.model_pricing.items()}
        active=active.model_copy(update={'model_pricing':prices})
        for e in evidence:e['source']=prices[e['model']].pricing_source
        verified=evaluation.bind_pricing_evidence(active,evidence)
        self.assertTrue(all(p.pricing_verified_at is not None for p in verified.model_pricing.values()))
        self.assertEqual(verified.max_cost_usd,active.max_cost_usd)
        evidence[0]['endpoints'][0]['pricing']['prompt']='99'
        with self.assertRaises(Exception):evaluation.bind_pricing_evidence(active,evidence)
