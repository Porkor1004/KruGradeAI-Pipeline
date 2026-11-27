import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from test_training_data import row


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = [row(i, 'validation', 'Math' if i < 2 else 'Stats') for i in range(3)]
        self.dataset = self.root/'data.jsonl'
        self.dataset.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        self.prompt = self.root/'prompt.txt'; self.prompt.write_text('Grade by the fixed rubric.')

    def config(self, **kw):
        from krugradeai.evaluation_config import EvaluationConfig
        data = dict(dataset=str(self.dataset), split='validation', provider='mock',
                    model='configured-model', output_directory=str(self.root/'runs'),
                    prompts=[dict(name='ours', file=str(self.prompt))], max_calls=20)
        data.update(kw)
        return EvaluationConfig.model_validate(data)

    def test_config_model_precedence(self):
        from krugradeai.evaluation_config import load_config
        p=self.root/'config.json'; p.write_text(self.config().model_dump_json())
        self.assertEqual(load_config(p,env={'EVALUATION_MODEL':'env-model'}).model,'configured-model')
        d=json.loads(p.read_text());d.pop('model');p.write_text(json.dumps(d))
        self.assertEqual(load_config(p,env={'EVALUATION_MODEL':'env-model'}).model,'env-model')
        (self.root/'.env').write_text('EVALUATION_MODEL=dotenv-model\n')
        self.assertEqual(load_config(p,env={}).model,'dotenv-model')

    def test_test_split_rejected_before_read(self):
        with self.assertRaises(ValueError): self.config(split='test')

    def test_no_retry(self):
        with self.assertRaises(ValueError): self.config(auto_retry=True)

    def test_dataset_validation_and_csv(self):
        from krugradeai.evaluation_config import load_records
        rows,meta=load_records(self.config())
        self.assertEqual(len(rows),3)
        self.assertEqual(len(meta['split_sha256']),64)
        import csv
        p=self.root/'data.csv'
        with p.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=self.rows[0]);writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()} for r in self.rows)
        self.assertEqual(load_records(self.config(dataset=str(p)))[0],rows)

    def test_conflicting_identity_rejected(self):
        from krugradeai.evaluation_config import load_records
        r=copy.deepcopy(self.rows[0]);r['ta_output']['total_score']='0'
        with self.dataset.open('a') as f:f.write(json.dumps(r)+'\n')
        with self.assertRaises(ValueError):load_records(self.config())

    def score(self, value='1'):
        return json.dumps(dict(criterion_scores=[dict(criterion_id='c',score=value,rationale='Evidence')],total_score=value,overall_feedback='Feedback'))

    def test_canonical_adapter_label_isolation(self):
        from krugradeai.evaluation_adapters import build_request, normalize_output
        before=copy.deepcopy(self.rows[0])
        text=build_request('canonical_v1','EXACT PROMPT',before)
        self.assertNotIn('ta_output',text);self.assertNotIn('label_origin',text)
        self.assertTrue(text.startswith('EXACT PROMPT\n'))
        self.assertEqual(normalize_output('canonical_v1',self.score(),before)['score'],'1')
        self.assertEqual(self.rows[0],before)

    def company_score(self, review=False, score='1'):
        from krugradeai.evaluation_adapters import criterion_uuid
        return json.dumps(dict(extracted_answer='Student reasoning',ai_feedback='Feedback',needs_human_review=review,
            criterion_scores=[dict(rubric_criterion_id=criterion_uuid(self.rows[0],'c'),score=score,rationale='Evidence')]))

    def test_company_adapter(self):
        from krugradeai.evaluation_adapters import build_request,normalize_output
        text=build_request('company_question_v1','ORIGINAL',self.rows[0])
        self.assertTrue(text.startswith('ORIGINAL\n'));self.assertIn('TEXT-MODE ADAPTED',text)
        self.assertNotIn('ta_output',text)
        self.assertEqual(normalize_output('company_question_v1',self.company_score(),self.rows[0])['score'],'1')

    def test_company_review_not_zero(self):
        from krugradeai.evaluation_adapters import normalize_output
        out=normalize_output('company_question_v1',self.company_score(True,'0'),self.rows[0])
        self.assertEqual(out['status'],'human_review');self.assertIsNone(out['score'])

    def test_company_invalid_bounds_and_ids(self):
        from krugradeai.evaluation_adapters import normalize_output
        for raw in [self.company_score(score='3'),self.company_score().replace('rubric_criterion_id','wrong_id')]:
            with self.assertRaises(ValueError):normalize_output('company_question_v1',raw,self.rows[0])

    def test_invalid_canonical_and_duplicate_json(self):
        from krugradeai.evaluation_adapters import normalize_output
        for raw in [self.score('3'),'{}','{"total_score":1,"total_score":2}','NaN']:
            with self.assertRaises(ValueError):normalize_output('canonical_v1',raw,self.rows[0])

    def test_unsupported_language(self):
        from krugradeai.evaluation_adapters import build_request,UnsupportedInput
        r=copy.deepcopy(self.rows[0]);r['source_metadata']={'rubric_language':'unrecognized'}
        with self.assertRaises(UnsupportedInput):build_request('company_question_v1','prompt',r)

    def test_metrics_denominators_and_exact_arithmetic(self):
        from krugradeai.evaluation_metrics import summarize
        outcomes=[dict(record_id=r['id'],status=s,score=v) for r,s,v in zip(self.rows,['direct','direct','human_review'],['0','1',None])]
        result=summarize(self.rows,outcomes)
        self.assertEqual(result['mae'],'0.5');self.assertEqual(result['normalized_mae'],'0.25')
        self.assertEqual(result['exact_match'],'0.5');self.assertEqual(result['accuracy_denominator'],2)
        self.assertEqual(result['rates']['direct']['numerator'],2)
        self.assertEqual(result['rates']['direct']['denominator'],3)
        self.assertEqual(result['rates']['human_review']['numerator'],1)

    def test_metrics_all_abstain(self):
        from krugradeai.evaluation_metrics import summarize
        outcomes=[dict(record_id=r['id'],status=s,score=None) for r,s in zip(self.rows,['human_review','invalid','unsupported'])]
        result=summarize(self.rows,outcomes)
        self.assertIsNone(result['mae']);self.assertIsNone(result['exact_match'])
        self.assertEqual(result['total_eligible_count'],3)
        for s in ['human_review','invalid','unsupported']:self.assertEqual(result['rates'][s]['numerator'],1)

    def test_paired_common_population_and_changes(self):
        from krugradeai.evaluation_metrics import compare
        a=[dict(record_id=r['id'],status=s,score=v) for r,s,v in zip(self.rows,['direct','human_review','direct'],['0',None,'2'])]
        b=[dict(record_id=r['id'],status=s,score=v) for r,s,v in zip(self.rows,['direct','direct','invalid'],['1','1',None])]
        result=compare(self.rows,a,b,'hash-a','hash-b')
        self.assertEqual(result['common_direct_count'],1)
        self.assertEqual(result['paired_a']['mae'],'1');self.assertEqual(result['paired_b']['mae'],'0')
        self.assertEqual(result['mae_difference_b_minus_a'],'-1')
        self.assertEqual(result['relative_mae_difference'],'-1')
        self.assertEqual(result['newly_direct_ids'],[self.rows[1]['id']])
        self.assertEqual(result['lost_direct_ids'],[self.rows[2]['id']])

    def test_identical_prompts_and_breakdowns(self):
        from krugradeai.evaluation_metrics import report_metrics,compare
        out=[dict(record_id=r['id'],status='direct',score='1') for r in self.rows]
        result=report_metrics(self.rows,out)
        self.assertEqual(result['by_subject']['Stats']['accuracy_denominator'],1)
        self.assertEqual(result['by_provenance']['ai_derived']['total_eligible_count'],3)
        paired=compare(self.rows,out,out,'same','same')
        self.assertTrue(paired['identical_prompt_hashes']);self.assertTrue(paired['exploratory'])
        self.assertIsNone(paired['relative_mae_difference'])

    def test_human_provenance_groups(self):
        from krugradeai.evaluation_metrics import provenance_group
        r=copy.deepcopy(self.rows[0]);r['provenance']['label_origin']='human_derived'
        r['provenance']['score_origin']='original_ta'
        self.assertEqual(provenance_group(r),'ta_instructor_derived')
        r['provenance']['score_origin']='other'
        self.assertEqual(provenance_group(r),'other_human_derived')

    def execute(self, config=None, responses=None, **kw):
        from krugradeai.evaluation_runner import run
        class Provider:
            effective_model=None
            def generate(inner,request):
                self.requests.append(request)
                value=next(self.responses)
                if isinstance(value,BaseException):raise value
                return value
        self.requests=[];self.responses=iter(responses or [self.score()]*20)
        return run(config if kw.get('resume') else config or self.config(),provider_factory=lambda *args:Provider(),**kw)

    def test_single_prompt_end_to_end(self):
        result=self.execute()
        self.assertEqual(result['status'],'completed');self.assertEqual(result['attempts'],3)
        self.assertEqual(result['metrics']['ours']['overall']['mae'],'0')
        self.assertTrue((Path(result['run_directory'])/'outcomes.json').exists())

    def test_multiple_prompts(self):
        config=self.config(prompts=[dict(name='a',file=str(self.prompt)),dict(name='b',file=str(self.prompt))])
        result=self.execute(config)
        self.assertEqual(result['attempts'],6)
        self.assertTrue(result['comparisons']['a vs b']['overall']['identical_prompt_hashes'])

    def test_budget_enforced(self):
        result=self.execute(self.config(max_calls=1))
        self.assertEqual(result['status'],'budget_exhausted');self.assertEqual(len(self.requests),1)
        self.assertEqual(result['metrics']['ours']['overall']['rates']['pending']['numerator'],2)

    def test_partial_failure_resume_never_retries(self):
        from krugradeai.evaluation_runner import run
        result=self.execute(self.config(failure_policy='stop'),responses=[RuntimeError('failure')])
        self.assertEqual(result['attempts'],1)
        resumed=self.execute(resume=result['run_directory'])
        self.assertEqual(len(self.requests),2);self.assertEqual(resumed['attempts'],3)
        self.assertEqual(resumed['metrics']['ours']['overall']['rates']['provider_failure']['numerator'],1)

    def test_interruption_unknown_attempt_is_not_resent(self):
        from krugradeai.evaluation_runner import run
        with self.assertRaises(KeyboardInterrupt):self.execute(responses=[KeyboardInterrupt()])
        directory=next((self.root/'runs').iterdir())
        result=self.execute(resume=str(directory))
        self.assertEqual(len(self.requests),2);self.assertEqual(result['attempts'],3)

    def test_prompt_integrity(self):
        with self.assertRaises(ValueError):self.execute(self.config(prompts=[dict(name='a',file=str(self.prompt),sha256='0'*64)]))

    def test_checkpoint_integrity(self):
        from krugradeai.evaluation_runner import inspect_evaluation
        result=self.execute();p=Path(result['run_directory'])/'checkpoint.json'
        data=json.loads(p.read_text());data['entries'][0]['response']='tampered';p.write_text(json.dumps(data))
        with self.assertRaises(ValueError):inspect_evaluation(result['run_directory'])

    def test_model_comparison_requires_same_prompt(self):
        p=self.root/'other.txt';p.write_text('Other')
        config=self.config(experiment_type='model_comparison',prompts=[dict(name='a',file=str(self.prompt),model='a'),dict(name='b',file=str(p),model='b')])
        with self.assertRaises(ValueError):self.execute(config)

    def test_model_switch_identity_unverified(self):
        result=self.execute(self.config(model='other-model'))
        self.assertEqual(result['variants'][0]['requested_model'],'other-model')
        self.assertEqual(result['identity_status'],'UNVERIFIED')

    def test_invalid_and_review_outcomes(self):
        result=self.execute(responses=['{}',json.dumps(dict(human_review_required=True,review_reason='Unreadable')),self.score()])
        metrics=result['metrics']['ours']['overall']
        self.assertEqual(metrics['rates']['invalid']['numerator'],1)
        self.assertEqual(metrics['rates']['human_review']['numerator'],1)
        self.assertEqual(metrics['accuracy_denominator'],1)

    def test_selected_best_release(self):
        from krugradeai.training import train
        from krugradeai.training_config import TrainingConfig
        data=self.root/'training.jsonl'
        data.write_text(''.join(json.dumps(row(i,'development' if i<3 else 'validation'))+'\n' for i in range(6)))
        release=train(str(data),TrainingConfig(runtime='schema_mock',output_root=str(self.root/'training'),max_iterations=1))
        directory=release.get('run_directory') or release.get('run_dir')
        self.assertIsNotNone(directory)
        result=self.execute(self.config(prompts=[dict(name='best',release=directory)]))
        self.assertEqual(result['status'],'completed')

    def test_provider_invalid_subclasses_resume(self):
        from krugradeai.codex_provider import CodexJSONError,CodexValidationError
        for index,error in enumerate([CodexJSONError('bad json'),CodexValidationError('bad schema')]):
            with self.subTest(error=type(error).__name__):
                result=self.execute(self.config(failure_policy='stop',output_directory=str(self.root/f'runs{index}')),responses=[error])
                self.assertEqual(result['metrics']['ours']['overall']['rates']['invalid']['numerator'],1)
                result=self.execute(resume=result['run_directory'])
                self.assertEqual(len(self.requests),2)
                self.assertEqual(result['metrics']['ours']['overall']['rates']['invalid']['numerator'],1)

    def test_company_full_pipeline(self):
        from krugradeai.evaluation_adapters import criterion_uuid
        responses=[]
        for r in self.rows:
            value=json.loads(self.company_score());value['criterion_scores'][0]['rubric_criterion_id']=criterion_uuid(r,'c')
            responses.append(json.dumps(value))
        result=self.execute(self.config(prompts=[dict(name='company',file=str(self.prompt),adapter='company_question_v1')]),responses=responses)
        self.assertEqual(result['status'],'completed');self.assertEqual(result['attempts'],3)
        self.assertEqual(result['variants'][0]['mode'],'TEXT-MODE ADAPTED')

    def test_unsupported_no_provider_attempt(self):
        for r in self.rows:r['source_metadata']={'rubric_language':'unsupported'}
        self.dataset.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        result=self.execute(self.config(prompts=[dict(name='company',file=str(self.prompt),adapter='company_question_v1')]))
        self.assertEqual(result['attempts'],0)
        self.assertEqual(result['metrics']['company']['overall']['rates']['unsupported']['numerator'],3)

    def test_cli_mock_and_inspect(self):
        import contextlib,io
        from krugradeai.__main__ import main
        responses=self.root/'responses.json';responses.write_text(json.dumps({'ours':{r['id']:self.score() for r in self.rows}}))
        config=self.config(mock_responses=str(responses))
        p=self.root/'config.json';p.write_text(config.model_dump_json())
        output=io.StringIO()
        with contextlib.redirect_stdout(output):code=main(['evaluate','--config',str(p)])
        self.assertEqual(code,0);result=json.loads(output.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):code=main(['evaluate','--inspect',result['run_directory']])
        self.assertEqual(code,0)

    def test_snapshots_resume_after_source_removed(self):
        result=self.execute(self.config(failure_policy='stop'),responses=[RuntimeError('failed')])
        self.dataset.unlink();self.prompt.unlink()
        resumed=self.execute(resume=result['run_directory'])
        self.assertEqual(resumed['completed_cells'],3)

    def test_live_requires_explicit_opt_in(self):
        from krugradeai.evaluation_runner import run
        with self.assertRaises(ValueError):run(self.config(provider='codex_cli'))

    def test_model_comparison_with_constant_prompt(self):
        result=self.execute(self.config(experiment_type='model_comparison',prompts=[dict(name='a',file=str(self.prompt),model='model-a'),dict(name='b',file=str(self.prompt),model='model-b')]))
        self.assertEqual(result['attempts'],6)
        self.assertEqual([v['requested_model'] for v in result['variants']],['model-a','model-b'])

    def test_company_cli_schema_has_no_lookaround_and_keeps_precision(self):
        from krugradeai.evaluation_adapters import CompanyOutput,normalize_output
        from krugradeai.codex_provider import generate_output_schema
        schema=json.dumps(generate_output_schema(CompanyOutput))
        self.assertNotIn('(?!',schema);self.assertNotIn('(?=',schema)
        with self.assertRaises(ValueError):normalize_output('company_question_v1',self.company_score(score='1.001'),self.rows[0])
