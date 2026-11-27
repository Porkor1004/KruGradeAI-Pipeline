"""Deterministic full-agent acceptance. No historical datasets or live calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from test_training_data import row
from test_reflector import finding, reflection_json
from test_refiner import rule


class ScenarioProvider:
    def __init__(self,role,scenario='better'):
        self.role,self.scenario=role,scenario
    def generate(self,request):
        item=json.loads(request.split('\nINPUT_JSON\n',1)[1])
        if self.role in ('grader','validation_grader'):
            assert 'ta_output' not in item and 'provenance' not in item
            if 'REVIEW' in item['response']['text']:
                return json.dumps({'human_review_required':True,'review_reason':'Synthetic unreadable response'})
            active=bool(item['adaptation_rules']['rules'])
            score='1' if active else '2'
            if self.scenario=='worse' and self.role=='validation_grader': score='2' if active else '1'
            return json.dumps(dict(criterion_scores=[dict(criterion_id='c',score=score,rationale='Synthetic reasoning assessment')],total_score=score,overall_feedback='Synthetic assessment'))
        if self.role=='reflector':
            return reflection_json(criterion_differences=[],findings=[finding(criterion_id=None,status='supported')],human_review_required=False,review_reasons=[])
        return json.dumps({'rules':[rule()]})


class TrainingAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
    def dataset(self, name='data',offset=0,subjects=('Math',)):
        path=self.root/(name+'.jsonl')
        rows=[row(offset+n,'development' if n==0 else 'validation',s) for s in subjects for n in range(2)]
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return path
    def config(self, **kw):
        from krugradeai.training_config import TrainingConfig
        return TrainingConfig(runtime='schema_mock',output_root=str(self.root/'runs'),max_iterations=1,**kw)
    def train(self,path=None,scenario='better',**kw):
        from krugradeai.training import train
        return train(path or self.dataset(),self.config(),provider_factory=lambda role,model:ScenarioProvider(role,scenario),**kw)

    def test_g1_full_agent_flow_selected_and_rubric_immutable(self):
        path=self.dataset(subjects=('Math','Statistics')); before=path.read_bytes()
        result=self.train(path)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(set(result['selected_versions'].values()),{1})
        self.assertEqual(result['provider_attempts'],10)
        self.assertEqual(result['refiner_calls'],2)
        self.assertEqual(path.read_bytes(),before)
        prompt=Path(result['system_prompt']).read_text()
        self.assertNotIn('2x = 4',prompt)
        self.assertNotIn('ta_output',prompt)
        self.assertTrue(Path(result['run_directory'],'release.json').exists())

    def test_worse_g1_retains_g0(self):
        result=self.train(scenario='worse')
        self.assertEqual(set(result['selected_versions'].values()),{0})
        self.assertEqual(result['candidate_count'],1)

    def test_incremental_parent_revalidation_dedup_and_rollback(self):
        from krugradeai.training import rollback,inspect_run
        first=self.train()
        parent=Path(first['run_directory'],'system-prompt.txt').read_bytes()
        second=self.train(self.dataset('second',offset=10),resume_best=first['run_directory'])
        self.assertEqual(second['parent_prompt_sha256'],first['prompt_sha256'])
        self.assertEqual(second['prompt_sha256'],first['prompt_sha256'])
        self.assertEqual(second['validation_count'],2)
        self.assertEqual(Path(first['run_directory'],'system-prompt.txt').read_bytes(),parent)
        self.assertEqual(rollback(second['run_directory'])['selected_run'],first['run_directory'])
        self.assertEqual(inspect_run(first['run_directory'])['status'],'completed')

    def test_resume_does_not_repeat_completed_calls(self):
        from krugradeai.training import JournalProvider,train
        original=JournalProvider.generate
        state={'count':0}
        def interrupt(provider,request):
            response=original(provider,request)
            state['count']+=1
            if state['count']==2: raise KeyboardInterrupt()
            return response
        path=self.dataset()
        with patch.object(JournalProvider,'generate',interrupt), self.assertRaises(KeyboardInterrupt): self.train(path)
        run=next(p for p in (self.root/'runs').iterdir() if p.is_dir())
        result=train(None,None,resume=run,provider_factory=lambda role,model:ScenarioProvider(role))
        self.assertEqual(result['provider_attempts'],5)
        self.assertEqual(set(result['selected_versions'].values()),{1})

    def test_budget_failure_and_failed_attempt_accounting(self):
        from krugradeai.training import train
        result=train(self.dataset(),self.config(max_calls=2),provider_factory=lambda role,model:ScenarioProvider(role))
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['provider_attempts'],2)
        self.assertFalse(Path(result['run_directory'],'release.json').exists())

    def test_tampered_prompt_or_dataset_rejected(self):
        from krugradeai.training import inspect_run
        result=self.train()
        path=Path(result['run_directory'],'system-prompt.txt'); path.write_text('tampered')
        with self.assertRaises(ValueError): inspect_run(result['run_directory'])

    def test_human_review_does_not_become_score_and_other_evidence_continues(self):
        path=self.dataset(); rows=[json.loads(x) for x in path.read_text().splitlines()]
        extra=row(3,'development'); extra['response']['text']='REVIEW'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows+[extra]))
        result=self.train(path)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(set(result['selected_versions'].values()),{1})
        self.assertEqual(result['human_reviews'],1)

    def test_explicit_ai_validation_provenance_is_allowed_for_training(self):
        path=self.dataset(); rows=[json.loads(x) for x in path.read_text().splitlines()]
        for r in rows: r['provenance']['source_dataset']='zip'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.assertEqual(self.train(path)['status'],'completed')

    def test_failed_provider_attempt_is_counted_and_never_retried(self):
        from krugradeai.training import train
        class Broken:
            def generate(self,request): raise RuntimeError('PRIVATE failure')
        first=train(self.dataset(),self.config(),provider_factory=lambda role,model:Broken())
        self.assertEqual(first['provider_attempts'],1)
        self.assertEqual(first['failed_attempts'],1)
        second=train(None,None,resume=first['run_directory'],provider_factory=lambda role,model:ScenarioProvider(role))
        self.assertEqual(second['provider_attempts'],1)
        self.assertEqual(second['status'],'failed')
        self.assertNotIn('PRIVATE',Path(second['run_directory'],'status.json').read_text())

    def test_uncertain_interrupted_attempt_is_never_resent(self):
        from krugradeai.training import train
        class Interrupted:
            def generate(self,request): raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            train(self.dataset(),self.config(),provider_factory=lambda role,model:Interrupted())
        run=next(p for p in (self.root/'runs').iterdir() if p.is_dir())
        result=train(None,None,resume=run,provider_factory=lambda role,model:ScenarioProvider(role))
        self.assertEqual(result['provider_attempts'],1)
        self.assertEqual(result['status'],'failed')

    def test_schema_mock_does_not_invent_supported_g1(self):
        from krugradeai.training import train
        result=train(self.dataset(),self.config())
        self.assertEqual(result['candidate_count'],0)
        self.assertEqual(set(result['selected_versions'].values()),{0})

    def test_incremental_duplicate_is_not_ingested_twice(self):
        first=self.train()
        second=self.train(resume_best=first['run_directory'])
        self.assertEqual(second['development_count'],1)
        self.assertEqual(second['validation_count'],1)
        data=json.loads(Path(second['run_directory'],'dataset.json').read_text())
        self.assertEqual(data['duplicates'],2)
        self.assertEqual(data['new_record_count'],0)

    def test_incremental_incompatible_rubric_is_rejected(self):
        first=self.train(); path=self.dataset('changed',10)
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        for r in rows: r['rubric']['criteria'][0]['description']='Different rubric'
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        with self.assertRaisesRegex(ValueError,'scope'): self.train(path,resume_best=first['run_directory'])

    def test_checkpoint_and_dataset_hashes_verified(self):
        from krugradeai.training import inspect_run
        for filename in ('dataset.json','call-checkpoint.json'):
            result=self.train(self.dataset(filename.replace('.','_')))
            path=Path(result['run_directory'],filename)
            content=json.loads(path.read_text()); content['tampered']=True
            path.write_text(json.dumps(content))
            with self.subTest(file=filename), self.assertRaises(ValueError): inspect_run(result['run_directory'])

    def test_models_change_through_config_only_and_are_recorded(self):
        from krugradeai.training import train
        from krugradeai.training_config import load_training_config
        path=self.root/'config.json'
        path.write_text(json.dumps({'runtime':'schema_mock','output_root':'runs','max_iterations':1,
            'models':{'grader':'configured-grader','reflector':'configured-reflector','refiner':'configured-refiner','validation_grader':'configured-validation'}}))
        result=train(self.dataset(),load_training_config(path,env={}),provider_factory=lambda role,model:ScenarioProvider(role))
        entries=json.loads(Path(result['run_directory'],'call-checkpoint.json').read_text())['entries']
        self.assertEqual({e['requested_model'] for e in entries},{'configured-grader','configured-reflector','configured-refiner','configured-validation'})
        self.assertTrue(all(e['actual_model'] is None and e['identity_status']=='UNVERIFIED' for e in entries))

    def test_cli_failure_returns_nonzero(self):
        from krugradeai.__main__ import main
        config=self.root/'config.json'; config.write_text(self.config(max_calls=1).model_dump_json())
        self.assertEqual(main(['train','--dataset',str(self.dataset()),'--config',str(config)]),1)

    def test_incremental_rejects_candidate_that_regresses_parent_validation(self):
        from krugradeai.training import train
        first=self.train(scenario='worse')  # selected G0, old validation score is correct
        path=self.root/'new.jsonl'
        rows=[row(10,'development')]+[row(n,'validation') for n in (11,12,13)]
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        class RegressesParent(ScenarioProvider):
            def generate(self,request):
                if self.role=='validation_grader':
                    item=json.loads(request.split('\nINPUT_JSON\n',1)[1])
                    active=bool(item['adaptation_rules']['rules'])
                    old=item['response']['id']=='Math-1'
                    score='2' if active==old else '1'
                    return json.dumps(dict(criterion_scores=[dict(criterion_id='c',score=score,rationale='Synthetic')],total_score=score,overall_feedback='Synthetic'))
                return super().generate(request)
        result=train(path,self.config(),resume_best=first['run_directory'],provider_factory=lambda role,model:RegressesParent(role))
        self.assertEqual(set(result['selected_versions'].values()),{0})
        self.assertEqual(result['prompt_sha256'],first['prompt_sha256'])
        self.assertEqual(result['candidate_count'],1)

    def test_explicit_missing_validation_policy_retains_initial_for_unvalidated_scope(self):
        from krugradeai.training import train
        path=self.dataset(); path.write_text(path.read_text()+json.dumps(row(7,'development','Unvalidated'))+'\n')
        result=train(path,self.config(missing_validation='retain_parent'),provider_factory=lambda role,model:ScenarioProvider(role))
        self.assertEqual(result['status'],'completed')
        self.assertEqual(len(result['scopes_skipped_no_validation']),1)
        self.assertEqual(result['provider_attempts'],5)

    def test_candidate_is_delivered_in_system_instructions_with_scope_key(self):
        from krugradeai.training import train
        class InspectCandidate(ScenarioProvider):
            def generate(self,request):
                if self.role in ('grader','validation_grader'):
                    instructions,payload=request.split('\nINPUT_JSON\n',1)
                    item=json.loads(payload)
                    if item['adaptation_rules']['rules']:
                        assert item.get('scope_key') in instructions
                        assert item['adaptation_rules']['rules'][0]['instruction'] in instructions
                return super().generate(request)
        result=train(self.dataset(),self.config(),provider_factory=lambda role,model:InspectCandidate(role))
        self.assertEqual(result['status'],'completed')

    def test_cli_resume_uses_saved_config_without_loading_environment(self):
        from krugradeai.__main__ import main
        first=self.train()
        with patch('krugradeai.__main__.load_training_config',side_effect=AssertionError('must use saved config')),patch('builtins.print'):
            self.assertEqual(main(['train','--resume',first['run_directory']]),0)

    def interrupted(self, parent=None):
        from krugradeai.training import JournalProvider
        original=JournalProvider.generate
        state={'count':0}
        def interrupt(provider,request):
            response=original(provider,request); state['count']+=1
            if state['count']==2: raise KeyboardInterrupt()
            return response
        with patch.object(JournalProvider,'generate',interrupt), self.assertRaises(KeyboardInterrupt):
            self.train(self.dataset('interrupted',10),resume_best=parent)
        return next(p for p in (self.root/'runs').iterdir() if p.is_dir() and json.loads((p/'status.json').read_text())['status']=='interrupted')

    def test_missing_checkpoint_cannot_reset_budget_or_repeat_calls(self):
        from krugradeai.training import train
        run=self.interrupted(); (run/'call-checkpoint.json').unlink()
        with self.assertRaises(ValueError):
            train(None,None,resume=run,provider_factory=lambda *args:self.fail('Provider must not be constructed'))

    def test_changed_parent_is_rejected_before_incremental_resume(self):
        from krugradeai.training import train
        first=self.train(); run=self.interrupted(first['run_directory'])
        parent=Path(first['run_directory'],'dataset.json'); data=json.loads(parent.read_text())
        data['validation']=[]; parent.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            train(None,None,resume=run,provider_factory=lambda *args:self.fail('Provider must not be constructed'))
