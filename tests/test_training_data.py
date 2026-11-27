import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


def row(n=0, split=None, subject='Math'):
    return dict(id=f'{subject}-{n}', subject=subject,
        question=dict(id=subject+'-q', text='Explain the reasoning.'),
        rubric=dict(id=subject+'-r', total_score='2', criteria=[dict(id='c', description='Reasoning', max_score='2')]),
        response=dict(id=f'{subject}-{n}', question_id=subject+'-q', text=f'2x = 4, so x = 2; work {n}'),
        ta_output=dict(total_score='1', criterion_scores=[]), split=split,
        provenance=dict(source='synthetic-fixture', item_id=f'{subject}-{n}', label_origin='ai_derived',
                        score_origin='ai_generated', split_group=f'{subject}-{n}'))


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def load(self, rows, name='data.jsonl', **kw):
        from krugradeai.training_data import load_dataset
        p = self.root / name
        p.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
        return load_dataset(p, **kw)

    def test_multisubject_deterministic_total_only_split(self):
        rows = [row(n, subject=s) for s in ('Math','Statistics') for n in range(8)]
        a = self.load(rows)
        b = self.load(list(reversed(rows)))
        self.assertEqual(a['fingerprint'], b['fingerprint'])
        self.assertEqual(len(a['development'])+len(a['validation']), 16)
        self.assertEqual({r['subject'] for r in a['validation']}, {'Math','Statistics'})
        self.assertTrue(all(not r['ta_output']['criterion_scores'] for r in a['development']))

    def test_duplicate_and_conflicting_identity(self):
        rows = [row(n) for n in range(5)]
        self.assertEqual(self.load(rows+[rows[0]])['duplicates'], 1)
        conflict = copy.deepcopy(rows[0]); conflict['ta_output']['total_score']='0'
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.load(rows+[conflict])

    def test_split_source_and_answer_leakage(self):
        a, b = row(0,'development'), row(1,'validation')
        for key in ('split_group','source_ids'):
            left, right = copy.deepcopy(a), copy.deepcopy(b)
            left['provenance'][key] = right['provenance'][key] = ['shared'] if key=='source_ids' else 'shared'
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'overlap'):
                self.load([left,right])
        b['response']['text']=a['response']['text']
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.load([a,b])

    def test_bounds_missing_provenance_and_test_rejected(self):
        for change in ('bounds','provenance','answer','test'):
            rows=[row(n) for n in range(5)]
            if change=='bounds': rows[0]['ta_output']['total_score']='3'
            if change=='provenance': rows[0]['provenance']=None
            if change=='answer': rows[0]['response'].pop('text')
            if change=='test': rows[0]['split']='test'
            with self.subTest(change=change), self.assertRaises(ValueError): self.load(rows)

    def test_csv_zip_directory_without_opening_test(self):
        from krugradeai.training_data import load_dataset
        rows=[row(0,'development'), row(1,'validation')]
        expected=self.load(rows)['fingerprint']
        csvpath=self.root/'data.csv'
        with csvpath.open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()} for r in rows)
        self.assertEqual(load_dataset(csvpath)['fingerprint'],expected)
        manifest={'schema':'krugradeai-training-v1','development':'development.jsonl','validation':'validation.jsonl'}
        for split in ('development','validation'):
            (self.root/f'{split}.jsonl').write_text(json.dumps(rows[split=='validation'])+'\n')
        (self.root/'test.jsonl').write_text('PROTECTED CONTENT MUST NEVER BE PARSED')
        (self.root/'dataset.json').write_text(json.dumps(manifest))
        self.assertEqual(load_dataset(self.root)['fingerprint'],expected)
        with zipfile.ZipFile(self.root/'data.zip','w') as z:
            for name in ('dataset.json','development.jsonl','validation.jsonl','test.jsonl'): z.write(self.root/name,name)
        self.assertEqual(load_dataset(self.root/'data.zip')['fingerprint'],expected)

    def test_criterion_evidence_requires_matching_provenance(self):
        rows=[row(n) for n in range(5)]
        rows[0]['ta_output']['criterion_scores']=[dict(criterion_id='c',score='1')]
        with self.assertRaisesRegex(ValueError,'provenance'): self.load(rows)

    def test_criterion_evidence_preserved_with_explicit_ai_provenance(self):
        rows=[row(n) for n in range(5)]
        evidence=dict(source='ai_criterion_hypothesis',label_origin='ai_derived',operational_role='pseudo_ground_truth',
            original_criterion_id='c',source_response_id='Math-0',source_question_id='Math-q',
            source_locator='synthetic fixture',source_sha256='a'*64,extraction_evidence=['Synthetic criterion hypothesis'])
        rows[0]['ta_output']['criterion_scores']=[dict(criterion_id='c',score='1',provenance=evidence)]
        data=self.load(rows)
        saved=next(r for r in data['development']+data['validation'] if r['id']=='Math-0')
        self.assertEqual(saved['ta_output']['criterion_scores'][0]['provenance'],evidence)

    def test_split_group_transitive_overlap(self):
        rows=[row(0,'development'),row(1,'development'),row(2,'validation')]
        rows[0]['provenance']['source_ids']=['a']; rows[1]['provenance']['source_ids']=['a','b']; rows[2]['provenance']['source_ids']=['b']
        with self.assertRaisesRegex(ValueError,'overlap'): self.load(rows)

    def test_zip_rejects_traversal_and_unrecognized_layout(self):
        from krugradeai.training_data import load_dataset
        for member in ('../records.jsonl','test.jsonl'):
            p=self.root/'bad.zip'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('dataset.json',json.dumps({'schema':'krugradeai-training-v1','records':member}))
            with self.assertRaises(ValueError): load_dataset(p)

    def test_original_and_derived_lineage_cannot_cross_splits(self):
        for field in ('source_ids','source_response_id'):
            rows=[row(0,'development'),row(1,'validation')]
            rows[1]['provenance'][field]=['Math-0'] if field=='source_ids' else 'Math-0'
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'overlap'): self.load(rows)

    def test_original_and_derived_auto_split_stay_together(self):
        rows=[row(n) for n in range(8)]
        rows[1]['provenance']['source_ids']=['Math-0']
        data=self.load(rows)
        partitions={r['id']:r['split'] for r in data['development']+data['validation']}
        self.assertEqual(partitions['Math-0'],partitions['Math-1'])
