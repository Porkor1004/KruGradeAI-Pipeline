"""Synthetic subset integrity and profile regression tests; no private data."""
import copy
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter


class BenchmarkSubsetTests(unittest.TestCase):
    def rows(self):
        return [dict(id=str(i),subject='fixture',question={'id':str(i%3)},
            rubric={'id':str(i%3),'total_score':'10'},ta_output={'total_score':str(i%10)},
            provenance={'split_group':str(i%6),'answer_origin':'original_student',
                'score_origin':'original_ta','label_origin':'human_derived'},
            source_metadata={'benchmark_eligibility':{'eligible':True,'cohorts':['A','B']}})
            for i in range(54)]

    def test_subset_is_reproducible_stratified_and_ta_only(self):
        from krugradeai import benchmark_preparation as b
        self.assertTrue(hasattr(b,'select_ta50'),'Missing deterministic TA subset support')
        rows=self.rows()
        ai=copy.deepcopy(rows[0]);ai['id']='ai';ai['provenance']['score_origin']='ai'
        selected=b.select_ta50(rows+[ai])
        self.assertEqual(selected,b.select_ta50(list(reversed(rows))+[ai]))
        self.assertEqual(len({r['id'] for r in selected}),50)
        self.assertNotIn('ai',[r['id'] for r in selected])
        self.assertEqual(sorted(Counter(r['question']['id'] for r in selected).values()),[16,17,17])
        with self.assertRaises(ValueError):b.select_ta50(rows[:49])
        with self.assertRaises(ValueError):b.select_ta50(rows+[rows[0]])

    def test_selection_binds_parent_labels_and_order(self):
        from krugradeai import benchmark_preparation as b
        self.assertTrue(hasattr(b,'make_ta50_selection'),'Missing selection integrity support')
        rows=self.rows();selection=b.make_ta50_selection(rows,'a'*64)
        b.verify_ta50_selection(selection,rows,'a'*64)
        changed=copy.deepcopy(rows);changed[0]['ta_output']['total_score']='9'
        for candidate,parent in [(changed,'a'*64),(rows,'b'*64)]:
            with self.assertRaises(ValueError):b.verify_ta50_selection(selection,candidate,parent)
        selection['selected_records'].reverse()
        with self.assertRaises(ValueError):b.verify_ta50_selection(selection,rows,'a'*64)

    def test_four_model_profile_enforces_order_calls_and_guarded_transport(self):
        from krugradeai.evaluation_config import EvaluationConfig
        models=['google/gemini-4-argon','anthropic/claude-fable-5.1',
                'google/gemini-3.8-flash','z-ai/glm-5.3-flash']
        data=dict(dataset='fixture.jsonl',split='development',provider='openrouter',
            openrouter={'mode':'evaluation'},experiment_type='model_comparison',
            benchmark_profile='four_model_50',execution_order='model_major',reasoning_effort='high',
            failure_policy='stop',
            benchmark_selection='selection.json',benchmark_selection_sha256='a'*64,max_calls=200,
            prompts=[dict(name=str(i),model=m,file='fixture.txt') for i,m in enumerate(models)])
        try:config=EvaluationConfig.model_validate(data)
        except ValueError:self.fail('Four-model subset profile is not supported')
        self.assertEqual(config.max_calls,200)
        for field,value in [('max_calls',201),('execution_order','record_major'),
                            ('benchmark_selection',None),('limit',50)]:
            with self.assertRaises(ValueError):EvaluationConfig.model_validate(dict(data,**{field:value}))
        wrong=copy.deepcopy(data);wrong['prompts'].reverse()
        with self.assertRaises(ValueError):EvaluationConfig.model_validate(wrong)

    def test_loader_verifies_parent_and_subset_before_returning_50(self):
        from krugradeai import benchmark_preparation as b
        from krugradeai.benchmark_eligibility import POLICY
        from krugradeai.training_data import canonical,digest
        rows=self.rows()
        for i in range(54,100):
            r=copy.deepcopy(rows[0]);r['id']=str(i)
            r['provenance']['score_origin']='ai_generated'
            r['source_metadata']['benchmark_eligibility']['cohorts']=['B'];rows.append(r)
        for r in rows:r['source_metadata']['benchmark_eligibility'].update(policy=POLICY,reference_status='fixture')
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/'parent.json';subset=Path(tmp)/'subset.json'
            parent.write_text(canonical(b.make_manifest(rows,'b'*64,b.FROZEN_V3)))
            sha=digest(parent.read_bytes())
            subset.write_text(canonical(b.make_ta50_selection(rows,sha)))
            config=SimpleNamespace(benchmark_manifest=str(parent),benchmark_manifest_sha256=sha,
                benchmark_profile='four_model_50',benchmark_selection=str(subset),
                benchmark_selection_sha256=digest(subset.read_bytes()),dataset='fixture.jsonl',
                benchmark_eligibility_policy=POLICY)
            with patch.object(b,'audit_dataset',return_value=(rows,{'dataset_source_sha256':'b'*64})),patch(
                'krugradeai.benchmark_eligibility.select_mixed',return_value=rows):
                selected,metadata=b.load_benchmark_records(config)
                self.assertEqual(metadata['record_count'],50)
                self.assertEqual(len({r['id'] for r in selected}),50)
                self.assertTrue(all(int(r['id'])<54 for r in selected))
                value=json.loads(subset.read_text());value['selected_records'][0]['record_id']='99'
                subset.write_text(canonical(value))
                with self.assertRaisesRegex(ValueError,'file_hash'):b.load_benchmark_records(config)
                config.benchmark_selection_sha256=digest(subset.read_bytes())
                with self.assertRaisesRegex(ValueError,'subset_mismatch'):b.load_benchmark_records(config)

    def test_four_models_reuse_50_records_and_resume_without_replay(self):
        from krugradeai.evaluation_runner import run
        from krugradeai.providers import LLMProvider
        from test_reusable_evaluation import EvaluationTests
        from test_training_data import row
        f=EvaluationTests();f.setUp();self.addCleanup(f.tmp.cleanup)
        f.dataset.write_text(''.join(json.dumps(row(i,'validation','Math'))+'\n' for i in range(50)))
        c=f.config(execution_order='model_major',max_calls=200,failure_policy='stop',
            prompts=[dict(name=n,file=str(f.prompt)) for n in ('one','two','three','four')])
        calls=[]
        class Fake(LLMProvider):
            def __init__(self,name):self.name=name
            def generate(self,request):calls.append((self.name,request));return f.score()
        factory=lambda v,*a:Fake(v['name'])
        first=run(c,provider_factory=factory,stop_after_records=5)
        self.assertEqual(first['attempts'],5)
        complete=run(resume=first['run_directory'],provider_factory=factory)
        self.assertEqual(complete['attempts'],200)
        self.assertEqual([n for n,_ in calls],['one']*50+['two']*50+['three']*50+['four']*50)
        self.assertEqual([r for _,r in calls[:50]],[r for _,r in calls[50:100]])
        self.assertEqual([r for _,r in calls[:50]],[r for _,r in calls[100:150]])
        self.assertEqual([r for _,r in calls[:50]],[r for _,r in calls[150:]])
        run(resume=first['run_directory'],provider_factory=factory)
        self.assertEqual(len(calls),200)
