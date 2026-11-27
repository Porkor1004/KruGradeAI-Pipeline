"""Full preparation uses the same authorized inventory as the corrected loader."""
from collections import defaultdict
import argparse
import unicodedata

from krugradeai.real_data import canonical, digest


def normalize(text):
    return ''.join(unicodedata.normalize('NFKC', str(text)).casefold().split())


def connect(rows):
    """Use identities, attempts, ancestry and scoped exact text, across sources."""
    parents = {r['id']: r['id'] for r in rows}
    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    owners, edges = {}, []
    for r in rows:
        keys = ['response:' + str(x) for x in r['source_ids'] if x]
        keys += ['attempt:' + str(r['attempt'])] if r.get('attempt') else []
        if r.get('source_file'):
            keys += ['file:' + normalize(str(r['source_file']).replace('\\', '/'))]
        if r.get('text') and r.get('question_id'):
            keys += ['text:' + r['question_id'] + ':' + digest(normalize(r['text']).encode())]
        for key in keys:
            if key in owners:
                other = owners[key]
                a, b = root(r['id']), root(other)
                parents[max(a, b)] = min(a, b)
                edges.append(dict(left=other, right=r['id'], relation=key.split(':')[0]))
            else:
                owners[key] = r['id']
    for r in rows:
        r['split_group'] = root(r['id'])
    return edges


def assign(rows):
    """No reserve/cap: every supervised row gets a whole-component partition.

    Human certification is a separate evidence gate. With no certified rows,
    validation stays empty; available data go to Development and Test. Search
    uses only component counts/source, never scores or observed model quality.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[r['split_group']].append(r)
    usable = {g: [r for r in rs if r['category'] == 'supervised'] for g, rs in groups.items()}
    usable = {g: rs for g, rs in usable.items() if rs}
    total = sum(map(len, usable.values()))
    # Greedy deterministic best improvements to target heldout 15%, 80% Untitled.
    selected = set()
    def objective(gs):
        rs = [r for g in gs for r in usable[g]]
        n = len(rs)
        untitled = sum(r['source'] == 'untitled' for r in rs)
        return abs(n - .15 * total) + .35 * abs(untitled - .8 * n)
    while usable:
        options = [(objective(selected ^ {g}), g) for g in usable]
        value, best = min(options)
        if value >= objective(selected):
            break
        selected ^= {best}
    for r in rows:
        if r['category'] == 'supervised':
            r['partition'] = 'test' if r['split_group'] in selected else 'development'
            r['reason'] = 'valid_label_and_teacher_rubric; whole_connected_component; label_origin=' + r['label_origin']
        else:
            r['partition'] = r['category']


def prepare(raw_directory, destination):
    from krugradeai.corrected_dataset import prepare as prepare_authorized
    return prepare_authorized(raw_directory, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    print(canonical(prepare(args.raw_dir, args.output_dir)))


if __name__ == '__main__':
    main()
