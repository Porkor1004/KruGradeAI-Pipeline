import hashlib
import json
import sqlite3
from contextlib import closing
import unittest
from decimal import Decimal
from datetime import datetime, timezone, timedelta
from pathlib import Path

MODELS=['google/gemini-4-argon','anthropic/claude-fable-5.1','google/gemini-3.8-flash','z-ai/glm-5.3-flash']

class FullPolicyTests(unittest.TestCase):
    def fixture(self):
        from test_controlled_smoke import ControlledSmokeTests
        from krugradeai.openrouter_budget import BudgetLedger, initialize_ledger
        f=ControlledSmokeTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        old=f.settings();initialize_ledger(old,operator_confirmed=True)
        ledger=BudgetLedger(old);rid=hashlib.sha256(MODELS[0].encode()).hexdigest()+':'+old.controlled_smoke.request_sha256[0]
        ledger.reserve_smoke(rid,'.1',model=MODELS[0]);ledger.settle(rid,'.02546')
        return old,ledger,rid

    def expanded(self,old,approved=True):
        from krugradeai.openrouter_evaluation import EvaluationOpenRouterSettings
        self.assertIn('controlled_benchmark',EvaluationOpenRouterSettings.model_fields,'Full benchmark policy is missing')
        d=old.model_dump(mode='json');smoke=d.pop('controlled_smoke');d['max_cost_usd']='15'
        for i,m in enumerate(MODELS):
            d['model_policies'][m]=dict(d['model_policies'][MODELS[0]],endpoint=['google-ai-studio','anthropic','google-ai-studio','relace/fp4'][i],provider_names=[['Google AI Studio','Anthropic','Google AI Studio','Relace'][i]],max_cost_usd='15',temperature_supported=i!=1)
            d['model_pricing'][m]=dict(d['model_pricing'][MODELS[0]])
        hashes={m:[hashlib.sha256((m+str(i)).encode()).hexdigest() for i in range(50)] for m in MODELS}
        hashes[MODELS[0]][:5]=smoke['request_sha256']
        d['controlled_benchmark']=dict(operator_approved=True,no_hard_ceiling_acknowledged=True,approval_sha256='c'*64,selection_sha256=smoke['selection_sha256'],baseline_key_usage=smoke['baseline_key_usage'],expires_at=smoke['expires_at'],request_sha256=hashes,retention_accepted={m:True for m in MODELS},byok_excluded_by_operator={m:approved for m in MODELS})
        return EvaluationOpenRouterSettings.model_validate(d)

    def test_migration_preserves_charge_order_and_all_200_attempts(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        old,ledger,first=self.fixture();new=self.expanded(old)
        self.assertTrue(hasattr(ledger,'migrate_policy'),'Explicit ledger migration is missing')
        ledger.migrate_policy(new,lambda:None,operator_confirmed=True)
        migrated=BudgetLedger(new);migrated.verify()
        with closing(sqlite3.connect(migrated.path)) as db:
            self.assertEqual(db.execute('select request_id,actual,status from charges').fetchall(),[(first,'0.02546','settled')])
        ids=new.controlled_benchmark.ordered_requests()
        with self.assertRaises(BudgetError):migrated.reserve_smoke(first,'.12546',model=MODELS[0])
        with self.assertRaises(BudgetError):migrated.reserve_smoke(ids[50],'.12546',model=MODELS[1])
        usage=Decimal('.12546')
        for i in range(1,200):
            model=MODELS[i//50]
            migrated.reserve_smoke(ids[i],usage,model=model)
            if i==1:
                with self.assertRaises(BudgetError):BudgetLedger(new).reserve_smoke(ids[2],usage,model=model)
            migrated.settle(ids[i],'.001');usage+=Decimal('.001')
        with self.assertRaises(BudgetError):migrated.reserve_smoke(ids[-1],usage,model=MODELS[-1])
        with closing(sqlite3.connect(migrated.path)) as db:self.assertEqual(db.execute('select count(*) from charges').fetchone()[0],200)

    def test_pending_byok_blocks_dispatch_but_not_offline_migration(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        old,ledger,_=self.fixture();new=self.expanded(old,False)
        ledger.migrate_policy(new,lambda:None,operator_confirmed=True);BudgetLedger(new).verify()
        self.assertTrue(new.readiness_errors(MODELS))
        with self.assertRaises(BudgetError):BudgetLedger(new).reserve_smoke(new.controlled_benchmark.ordered_requests()[1],'.12546',model=MODELS[0])

    def test_failed_migration_rolls_back_and_rejects_pending_charge(self):
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        old,ledger,_=self.fixture();new=self.expanded(old)
        def crash():raise OSError('fixture write failure')
        with self.assertRaises(BudgetError):ledger.migrate_policy(new,crash,operator_confirmed=True)
        ledger.verify()
        with self.assertRaises(BudgetError):BudgetLedger(new).verify()
        rid=hashlib.sha256(MODELS[0].encode()).hexdigest()+':'+old.controlled_smoke.request_sha256[1]
        ledger.reserve_smoke(rid,'.12546',model=MODELS[0])
        with self.assertRaises(BudgetError):ledger.migrate_policy(new,lambda:None,operator_confirmed=True)

    def test_migration_rejects_changed_baseline_reordered_history_and_no_confirmation(self):
        from krugradeai.openrouter_budget import BudgetError
        old,ledger,_=self.fixture();new=self.expanded(old)
        with self.assertRaises(BudgetError):ledger.migrate_policy(new,lambda:None)
        for field,value in [('baseline_key_usage',Decimal('0')),('selection_sha256','f'*64)]:
            bad=new.model_copy(update={'controlled_benchmark':new.controlled_benchmark.model_copy(update={field:value})})
            with self.assertRaises(BudgetError):ledger.migrate_policy(bad,lambda:None,operator_confirmed=True)
        hashes=dict(new.controlled_benchmark.request_sha256);hashes[MODELS[0]]=list(reversed(hashes[MODELS[0]]))
        bad=new.model_copy(update={'controlled_benchmark':new.controlled_benchmark.model_copy(update={'request_sha256':hashes})})
        with self.assertRaises(BudgetError):ledger.migrate_policy(bad,lambda:None,operator_confirmed=True)
        ledger.verify()

    def test_migrated_recovery_receipt_preserves_original_and_rejects_tampering(self):
        import tempfile
        from krugradeai.evaluation_runner import recovered_failure_keys
        from krugradeai.training import seal,write_json
        from krugradeai.training_data import digest
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);state={'experiment_id':'fixture','entries':[dict(key='first',status='failed',accounting_reconciled=True,request_id='gen-first',cost_usd='0.02546')]}
            original=dict(operator_confirmed=True,disposition='charged_failed_response_unavailable',experiment_id='fixture',entry_key='first',generation_id='gen-first',actual_cost_usd='0.02546',inputs_sha256='old-inputs',new_code_hashes={'old':'code'})
            write_json(p/'recovery.json',seal(original));before=(p/'recovery.json').read_bytes()
            manifest={'experiment_id':'fixture','code_hashes':{'new':'code'},'files':{'inputs.json':'new-inputs','recovery.json':digest(before)}}
            migration=dict(operator_confirmed=True,old_inputs_sha256='old-inputs',new_inputs_sha256='new-inputs',old_code_hashes={'old':'code'},new_code_hashes={'new':'code'},recovery_sha256=digest(before),experiment_id='fixture')
            write_json(p/'migration.json',seal(migration));manifest['files']['migration.json']=digest((p/'migration.json').read_bytes())
            self.assertEqual(recovered_failure_keys(p,manifest,state),{'first'})
            self.assertEqual((p/'recovery.json').read_bytes(),before)
            migration['old_inputs_sha256']='tampered';write_json(p/'migration.json',seal(migration))
            with self.assertRaises(ValueError):recovered_failure_keys(p,manifest,state)

    def runner_fixture(self):
        from contextlib import ExitStack
        from unittest.mock import patch
        from test_controlled_smoke import ControlledSmokeTests
        from test_training_data import row
        from krugradeai.training_data import normalize,digest
        from krugradeai.evaluation_config import EvaluationConfig
        from krugradeai.evaluation_migration import request_hashes
        from krugradeai.openrouter_budget import initialize_ledger
        from krugradeai import evaluation_runner as runner
        from krugradeai.training import checked,write_json,seal
        f=ControlledSmokeTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        prompt=f.root/'prompt.txt';prompt.write_text('Synthetic grading prompt')
        rows=[normalize(row(i,'development','Math')) for i in range(50)]
        old=f.settings();full=self.expanded(old,True)
        old=old.model_copy(update={'model_policies':{m:p.model_copy(update={'max_cost_usd':Decimal(95)}) for m,p in full.model_policies.items()},'model_pricing':full.model_pricing})
        config=EvaluationConfig(dataset='fixture',split='development',provider='openrouter',openrouter=old,
            experiment_type='model_comparison',benchmark_profile='four_model_50',execution_order='model_major',
            benchmark_selection='fixture',benchmark_selection_sha256='b'*64,reasoning_effort='high',max_calls=200,
            failure_policy='stop',output_directory=str(f.root/'runs'),
            prompts=[dict(name=str(i),model=m,file=str(prompt)) for i,m in enumerate(MODELS)])
        variants=runner.resolve_prompts(config);hashes=request_hashes(old,rows,variants)
        old=old.model_copy(update={'controlled_smoke':old.controlled_smoke.model_copy(update={'request_sha256':hashes[MODELS[0]][:5]})})
        config=config.model_copy(update={'openrouter':old});initialize_ledger(old,operator_confirmed=True)
        calls=[];cost=Decimal('.02546')
        def transport(body,*args):
            calls.append(body['model']);provider=old.model_policies[body['model']].provider_names[0]
            return dict(id='gen-'+str(len(calls)),model=body['model'],provider=provider,
                choices=[dict(finish_reason='stop',message={'content':json.dumps({'result':{'human_review_required':True,'review_reason':'fixture'}})})],
                usage=dict(prompt_tokens=3100,completion_tokens=653,total_tokens=3753,cost=str(cost),is_byok=False))
        def metadata(path,*args):
            if path=='key':
                usage=Decimal('.1')+len(calls)*cost
                return dict(limit=15,limit_reset=None,byok_usage=0,usage=str(usage),limit_remaining=str(15-usage))
            return dict(id='gen-'+str(len(calls)),model=calls[-1],provider_name=old.model_policies[calls[-1]].provider_names[0],service_tier='default',is_byok=False,total_cost=str(cost),native_tokens_prompt=3100,native_tokens_completion=653)
        stack=ExitStack();self.addCleanup(stack.close)
        for target,kwargs in [
            ('krugradeai.benchmark_preparation.load_benchmark_records',{'return_value':(rows,{'record_count':50})}),
            ('krugradeai.benchmark_preparation.FROZEN_V3',{'new':digest(prompt.read_bytes())}),
            ('krugradeai.openrouter_evaluation.evaluation_key',{'return_value':'fixture-secret'}),
            ('krugradeai.openrouter_evaluation.chat_request',{'side_effect':transport}),
            ('krugradeai.openrouter_evaluation.authenticated_metadata',{'side_effect':metadata})]:stack.enter_context(patch(target,**kwargs))
        result=runner.run(config,live=True,authorize_external_data=True,stop_after_records=1);directory=Path(result['run_directory'])
        state=checked(directory/'checkpoint.json');entry=state['entries'][0]
        entry.update(status='failed',accounting_reconciled=True);entry.pop('response',None);entry.pop('response_sha256',None)
        state['outcomes'][entry['key']].update(status='provider_failure',score=None)
        write_json(directory/'checkpoint.json',seal(state));manifest=checked(directory/'manifest.json')
        receipt=dict(operator_confirmed=True,disposition='charged_failed_response_unavailable',experiment_id=state['experiment_id'],entry_key=entry['key'],generation_id=entry['request_id'],actual_cost_usd='0.02546',inputs_sha256=manifest['files']['inputs.json'],new_code_hashes=manifest['code_hashes'])
        write_json(directory/'recovery.json',seal(receipt));manifest['files']['recovery.json']=digest((directory/'recovery.json').read_bytes());write_json(directory/'manifest.json',seal(manifest))
        approval=dict(operator_approved=True,maximum_primary_attempts=200,credential_sha256=old.provider_spending_protection.credential_sha256,selection_sha256='b'*64,provider_limit_usd='15',cumulative_key_usage_stop_usd='12',retention_accepted={m:True for m in MODELS},byok_excluded_by_operator={m:False for m in MODELS})
        return directory,config,approval,calls,rows,variants

    def test_run_migration_preserves_checkpoint_and_receipt_and_blocks_live(self):
        from krugradeai.evaluation_migration import migrate_run
        from krugradeai.evaluation_runner import run,_verify,_inputs,recovered_failure_keys
        from krugradeai.openrouter_budget import BudgetLedger
        directory,old,approval,calls,_,_=self.runner_fixture()
        original={n:(directory/n).read_bytes() for n in ['checkpoint.json','recovery.json']}
        result=migrate_run(directory,approval,operator_confirmed=True)
        self.assertEqual(result['next_record_position'],2);self.assertEqual(result['preserved_charge_usd'],'0.02546')
        for n,b in original.items():self.assertEqual((directory/n).read_bytes(),b)
        m,s=_verify(directory);self.assertEqual(len(recovered_failure_keys(directory,m,s)),1)
        new,*_=_inputs(directory);BudgetLedger(new.openrouter).verify()
        self.assertEqual(new.openrouter.max_cost_usd,15)
        with self.assertRaises(ValueError):run(resume=directory,live=True,authorize_external_data=True)
        migrate_run(directory,approval,operator_confirmed=True)
        self.assertEqual(calls,[MODELS[0]])

    def test_interrupted_run_migration_fails_closed_and_explicitly_resumes(self):
        from unittest.mock import patch
        from krugradeai import evaluation_migration as migration
        from krugradeai.evaluation_runner import _verify,_inputs
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        directory,old,approval,calls,_,_=self.runner_fixture();native=migration.durable_write
        def interrupted(path,data,guard):
            if path==directory/'manifest.json':raise OSError('simulated crash after inputs replacement')
            return native(path,data,guard)
        with patch.object(migration,'durable_write',side_effect=interrupted):
            with self.assertRaises(BudgetError):migration.migrate_run(directory,approval,operator_confirmed=True)
        BudgetLedger(old.openrouter).verify()
        with self.assertRaises(ValueError):_verify(directory)
        migration.migrate_run(directory,approval,operator_confirmed=True)
        _verify(directory);new,*_=_inputs(directory);BudgetLedger(new.openrouter).verify()
        self.assertEqual(calls,[MODELS[0]])

    def test_full_model_major_resume_skips_paid_failure_and_finishes_200_without_replay(self):
        from krugradeai.evaluation_migration import expand_settings
        from krugradeai.evaluation_runner import run,code_hashes
        from krugradeai.openrouter_budget import BudgetLedger
        from krugradeai.training import checked,write_json,seal
        from krugradeai.training_data import digest
        directory,old,approval,calls,rows,variants=self.runner_fixture()
        approval['byok_excluded_by_operator']={m:True for m in MODELS}
        settings=expand_settings(old,rows,variants,approval)
        # Synthetic fully authorized run; production migration always remains preparation-only.
        inputs=json.loads((directory/'inputs.json').read_text());inputs['config']['openrouter']=settings.model_dump(mode='json')
        def persist():
            write_json(directory/'inputs.json',inputs);m=checked(directory/'manifest.json')
            m['files']['inputs.json']=digest((directory/'inputs.json').read_bytes())
            r=checked(directory/'recovery.json');r['inputs_sha256']=m['files']['inputs.json']
            write_json(directory/'recovery.json',seal(r));m['files']['recovery.json']=digest((directory/'recovery.json').read_bytes())
            write_json(directory/'manifest.json',seal(m))
        BudgetLedger(old.openrouter).migrate_policy(settings,persist,operator_confirmed=True)
        result=run(resume=directory,live=True,authorize_external_data=True)
        self.assertEqual(result['attempts'],200);self.assertEqual(calls,[m for m in MODELS for _ in range(50)])
        run(resume=directory,live=True,authorize_external_data=True)
        self.assertEqual(len(calls),200)

    def test_full_policy_enforces_threshold_expiry_and_global_concurrency(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from krugradeai.openrouter_budget import BudgetLedger,BudgetError
        old,ledger,_=self.fixture();new=self.expanded(old)
        ledger.migrate_policy(new,lambda:None,operator_confirmed=True)
        rid=new.controlled_benchmark.ordered_requests()[1];barrier=Barrier(2)
        def reserve():
            barrier.wait()
            try:BudgetLedger(new).reserve_smoke(rid,'.12546',model=MODELS[0]);return True
            except BudgetError:return False
        with ThreadPoolExecutor(2) as pool:self.assertEqual(sorted(pool.map(lambda _:reserve(),range(2))),[False,True])
        BudgetLedger(new).settle(rid,'.001')
        with self.assertRaises(BudgetError):BudgetLedger(new).reserve_smoke(new.controlled_benchmark.ordered_requests()[2],'12',model=MODELS[0])
        expired=new.model_copy(update={'controlled_benchmark':new.controlled_benchmark.model_copy(update={'expires_at':datetime.now(timezone.utc)-timedelta(seconds=1)})})
        self.assertTrue(expired.readiness_errors(MODELS))

    def test_migration_rejects_charge_change_since_staging(self):
        from krugradeai.openrouter_budget import BudgetError
        old,ledger,_=self.fixture();new=self.expanded(old)
        with self.assertRaises(BudgetError):
            ledger.migrate_policy(new,lambda:None,operator_confirmed=True,expected_charges_sha256='0'*64)
        ledger.verify()
