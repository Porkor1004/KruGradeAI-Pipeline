"""Canonical training ingestion. Never discovers or opens Test partition files."""
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
from krugradeai.optimization_models import DevelopmentRecord, ValidationRecord
from krugradeai.system_prompt_export import scope_key


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode('utf8')).hexdigest()


def _decode(content, suffix):
    text = content.decode('utf-8-sig')
    if suffix == '.jsonl':
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if suffix == '.csv':
        rows = list(csv.DictReader(io.StringIO(text)))
        for row in rows:
            for key in ('question', 'rubric', 'response', 'ta_output', 'provenance', 'source_metadata'):
                if row.get(key):
                    row[key] = json.loads(row[key])
            if not row.get('split'):
                row['split'] = None
        return rows
    raise ValueError('Expected canonical .jsonl or .csv')


def _member(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or 'test' in p.stem.lower():
        raise ValueError('Unsafe or Test dataset member')
    return name


def read_rows(path):
    path = Path(path).resolve()
    sources = {}
    def parse(content, name, split=None):
        sources[name] = digest(content)
        rows = _decode(content, Path(name).suffix.lower())
        for row in rows:
            if split:
                if row.get('split') not in (None, '', split):
                    raise ValueError('Manifest split conflicts with record')
                row['split'] = split
        return rows
    def manifest_rows(manifest, read):
        if manifest.get('schema') != 'krugradeai-training-v1':
            raise ValueError('ZIP/directory requires dataset.json schema krugradeai-training-v1')
        if 'records' in manifest:
            names = [(manifest['records'], None)]
        else:
            names = [(manifest[key], key) for key in ('development','validation')]
        rows = []
        for name, split in names:
            rows.extend(parse(read(_member(name)), name, split))
        return rows
    if path.is_dir():
        manifest = path / 'dataset.json'
        if manifest.exists():
            def read(name):
                target=(path/name).resolve()
                if not target.is_relative_to(path): raise ValueError('Member escapes dataset directory')
                return target.read_bytes()
            rows=manifest_rows(json.loads(manifest.read_text(encoding='utf8')),read)
        else:
            # Existing multi-subject partition layout; never open combined/test.
            rows=[]
            for split in ('development','validation'):
                member=path/f'{split}.jsonl'
                rows.extend(parse(member.read_bytes(),member.name,split))
    elif path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as archive:
            if len(set(archive.namelist())) != len(archive.namelist()):
                raise ValueError('Duplicate ZIP member')
            def read(name):
                if archive.getinfo(name).file_size > 100_000_000:
                    raise ValueError('Dataset member exceeds 100 MB limit')
                return archive.read(name)
            rows=manifest_rows(json.loads(read('dataset.json')),read)
    else:
        if 'test' in path.stem.lower(): raise ValueError('Test input is prohibited')
        rows=parse(path.read_bytes(),path.name)
    return rows,sources


def normalize(row):
    row=dict(row)
    split=row.get('split') or None
    if split not in (None,'development','validation'):
        raise ValueError('Training accepts only Development and Validation; keep Test separate')
    subject=row.pop('subject',None)
    # Existing multi-subject adapter encodes subject in the question namespace.
    if not subject and '::' in row.get('question',{}).get('id',''):
        subject=row['question']['id'].split('::',1)[0]
    if not isinstance(subject,str) or not subject.strip():
        raise ValueError('Required subject is missing')
    metadata=row.pop('source_metadata',{})
    if not isinstance(metadata,dict): raise ValueError('source_metadata must be an object')
    p=row.get('provenance')
    if not p or p.get('label_origin') not in ('human_derived','ai_derived','unverified'):
        raise ValueError('Explicit label provenance required')
    if p.get('partition') not in (None,split):
        raise ValueError('Provenance partition conflicts with split')
    row['split']=split or 'development'
    record=(ValidationRecord if split=='validation' else DevelopmentRecord).model_validate(row)
    for criterion in record.ta_output.criterion_scores:
        evidence=getattr(criterion,'provenance',None)
        if evidence is None:
            raise ValueError('Criterion evidence requires explicit provenance')
        if (evidence.original_criterion_id != criterion.criterion_id or
            evidence.source_question_id != record.question.id or
            evidence.source_response_id not in (record.response.id,p.get('source_response_id'))):
            raise ValueError('Criterion evidence provenance does not match record')
    result=record.model_dump(mode='json')
    result.update(subject=subject.strip(),source_metadata=metadata,split=split)
    return result


def typed(row):
    data={k:v for k,v in row.items() if k not in ('subject','source_metadata')}
    return (ValidationRecord if row['split']=='validation' else DevelopmentRecord).model_validate(data)


def scope(row):
    r=typed(dict(row,split=row.get('split') or 'development'))
    return scope_key(r.question,r.rubric)


def identity_keys(row):
    p=row['provenance']
    return [('id',row['id']),('response',row['question']['id'],row['response']['id']),
            ('source',p['source'],p['item_id'])]


def leakage_keys(row, policy='source'):
    p=row['provenance']
    keys=identity_keys(row)
    keys.extend(('lineage',value) for value in (row['id'],row['response']['id'],p['item_id']))
    if p.get('split_group'): keys.append(('group',p['split_group']))
    keys.extend(('lineage',s) for s in p.get('source_ids',[]))
    if p.get('source_response_id'): keys.append(('lineage',p['source_response_id']))
    if row['response']['text'].strip():
        keys.append(('answer',scope(row),digest(' '.join(row['response']['text'].split()))))
    if policy=='question': keys.append(('question',row['question']['id']))
    return keys


def prepare_rows(raw, *, seed=42, validation_fraction=0.2, grouping_policy='source', require_validation=True):
    rows=[]; seen={}; duplicates=0; definitions={}
    for raw_row in raw:
        row=normalize(raw_row)
        key=row['rubric']['id']; signature=scope(row)
        if key in definitions and definitions[key]!=signature:
            raise ValueError('Incompatible question/rubric scope identity')
        definitions[key]=signature
        matches={seen[k] for k in identity_keys(row) if k in seen}
        if matches:
            if len(matches)!=1 or rows[next(iter(matches))]!=row:
                raise ValueError('Duplicate identity conflict (including split or labels)')
            duplicates+=1; continue
        for k in identity_keys(row): seen[k]=len(rows)
        rows.append(row)
    if not rows: raise ValueError('Dataset is empty')
    rows.sort(key=lambda r:r['id'])
    supplied={r['split'] is not None for r in rows}
    if len(supplied)>1: raise ValueError('Do not mix split and unsplit records')
    parents=list(range(len(rows)))
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]; i=parents[i]
        return i
    seen={}
    for i,row in enumerate(rows):
        for key in leakage_keys(row,grouping_policy):
            if key in seen: parents[find(i)]=find(seen[key])
            seen[key]=i
    groups={}
    for i,row in enumerate(rows): groups.setdefault(find(i),[]).append(row)
    if supplied=={False}:
        if grouping_policy=='question':
            raise ValueError('Question grouping cannot supply both splits for each exact rubric; provide separate compatible splits or use source grouping')
        by_scope={}
        for gid,group in groups.items():
            for key in {scope(r) for r in group}: by_scope.setdefault(key,set()).add(gid)
        assignment={g:'development' for g in groups}
        order=sorted(groups,key=lambda g:digest(str(seed)+canonical([r['id'] for r in groups[g]])))
        for key in sorted(by_scope):
            gids=by_scope[key]
            if len(gids)<2: raise ValueError('Each scope needs at least two independent leakage groups')
            target=max(1,round(len(gids)*validation_fraction))
            for gid in order:
                if gid not in gids or sum(assignment[g]=='validation' for g in gids)>=target: continue
                affected=[gs for gs in by_scope.values() if gid in gs]
                if all(sum(assignment[g]=='development' for g in gs)>1 for gs in affected): assignment[gid]='validation'
        for gid,group in groups.items():
            for r in group:
                r['split']=assignment[gid]
                r['provenance']['partition']=assignment[gid]
    else:
        for group in groups.values():
            if len({r['split'] for r in group})>1: raise ValueError('Development/Validation source or answer overlap')
    dev=[r for r in rows if r['split']=='development']; val=[r for r in rows if r['split']=='validation']
    if not dev: raise ValueError('Development is empty')
    if require_validation and ({scope(r) for r in dev}!={scope(r) for r in val}):
        raise ValueError('Every Development scope needs matching isolated Validation')
    return dict(development=dev,validation=val,duplicates=duplicates,
                fingerprint=digest(canonical(rows)),heldout_loaded=False)


def load_dataset(path, **kwargs):
    rows,sources=read_rows(path)
    return dict(prepare_rows(rows,**kwargs),source_hashes=sources)
