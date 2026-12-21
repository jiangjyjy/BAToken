"""Leakage, casing and frozen-ledger checks for the CATH downstream benchmark."""
import csv
import importlib.util
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('stage6_cath_build', HERE / 'build.py')
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


def test_split_keys_and_insufficient_support():
    labels = {}
    for cat, multiplicity in [('1.10.1',1), ('1.10.2',2), ('1.10.3',3), ('1.10.4',5)]:
        for h in range(multiplicity):
            for replicate in range(3):
                labels[f'{cat}/{h}/{replicate}'] = (cat, f'{cat}.{h}')
    result = build.assign(labels)
    assert result == build.assign(dict(reversed(list(labels.items()))))
    h_to_split, t_to_split = defaultdict(set), defaultdict(set)
    for key,(cat,cath) in labels.items():
        fold, inverse = result[key]
        h_to_split[cath].add(fold)
        t_to_split[cat].add(inverse)
        assert (fold == 'excluded') == (cat in {'1.10.1','1.10.2'})
    assert all(len(values)==1 for values in h_to_split.values())
    assert all(len(values)==1 for values in t_to_split.values())
    assert {next(iter(v)) for v in t_to_split.values()} == set(build.SPLITS)


def test_duplicate_truncated_wrong_version_labels(tmp_path):
    labels = tmp_path/'labels'
    row = '1aBcA01 1 10 1 2 5 6 7 8 9 111 1.11\n'
    valid = '# CATH VERSION: v4.4.0\n' + row
    for malformed in [valid+row, valid.replace('v4.4.0','v4.3.0'), valid.replace(' 111 ', ' '), valid.replace('1aBcA01','1abca01')]:
        labels.write_text(malformed)
        with pytest.raises(ValueError):
            build.read_labels(labels,{'1aBcA01'})
    labels.write_text(valid)
    assert build.read_labels(labels,{'1aBcA01'})['1aBcA01'] == ('1.10.1','1.10.1.2')


def test_archive_case_restoration_and_mismatch(tmp_path):
    orig = tmp_path/'data/splits/cath'
    orig.mkdir(parents=True)
    output = tmp_path/'isolated'
    output.mkdir()
    samples = {'1vwxg01':b'ATOM g\n','1vwxG01':b'ATOM G\n','234aB02':b'ATOM b\n'}
    archive = tmp_path/'coords.tgz'
    with tarfile.open(archive,'w:gz') as archive_file:
        for name,data in samples.items():
            member = tarfile.TarInfo('dompdb/'+name)
            member.size=len(data)
            archive_file.addfile(member,io.BytesIO(data))
    (orig/'234aB02.pdb').write_bytes(b'ATOM b\r\n')
    exact,recovery = build.inventory(tmp_path, set(samples), set(samples), archive, output, Path('isolated'))
    assert len(recovery)==2
    assert len({v[0].casefold() for v in exact.values()})==3
    for name,(path,_,disk_sha,archive_sha,canonical_sha) in exact.items():
        assert build.file_hash(tmp_path/path)==disk_sha
        assert build.digest(samples[name])==archive_sha==canonical_sha
    (orig/'234aB02.pdb').write_bytes(b'ATOM wrong\r\n')
    with pytest.raises(ValueError,match='coordinate mismatch'):
        build.inventory(tmp_path,set(samples),set(samples),archive,output,Path('isolated'))


def test_frozen_release_and_full_manifest():
    if not (HERE/'audit.json').is_file():
        pytest.skip('needs audit.json/domains.csv from build.py on the CATH v4.4 S40 release')
    audit = json.loads((HERE/'audit.json').read_text())
    assert audit['cath_release']=='v4.4.0' and audit['retained_domains']==33956
    with (HERE/'domains.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len({r['domain_id'] for r in rows})==33956
    assert len({r['pdb_path'].casefold() for r in rows})==len(rows)
    assert set(r['domain_id'] for r in rows)==build.exact_ids(HERE.parents[2]/'data/splits/protein_train.txt')
    for key, group_key in [('fold_split','superfamily'),('inverse_split','topology')]:
        groups=defaultdict(set)
        for r in rows:
            groups[r[group_key]].add(r[key])
        assert all(len(values)==1 for values in groups.values())
        assert dict(Counter(r[key] for r in rows))==audit['split_counts'][key]
    with (HERE/'fold_support.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['excluded']):
                assert int(r['n_superfamilies'])<3 and int(r['excluded'])==int(r['n_domains'])
            else:
                assert all(int(r[s])>=1 for s in build.SPLITS)
    with (HERE/'case_recovery.csv').open() as f:
        for r in csv.DictReader(f):
            assert build.file_hash(HERE.parents[2]/r['pdb_path'])==r['sha256']
    for name,sha in audit['output_sha256'].items():
        assert build.file_hash(HERE/name)==sha
