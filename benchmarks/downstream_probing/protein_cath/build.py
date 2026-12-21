"""Build case-safe, content-verified CATH v4.4.0 splits from the frozen S40 inventory."""
import argparse
import csv
import gzip
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
STAGE = Path('outputs/benchmarks/track2_protein_rna/cath')
SOURCE = 'https://download.cathdb.info/cath/releases/latest-release/'
S40_SHA256 = 'a4b32ed9738a45aacd3a2c0db8d4987704b56730da49ff9460deb4c55d6e4989'
SPLITS = ('train', 'val', 'test')


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exact_ids(path):
    items = path.read_text().splitlines()
    if not all(items) or len(items) != len(set(items)):
        raise ValueError(f'invalid or duplicate ID in {path}')
    return set(items)


def read_labels(path, domains):
    labels = {}
    version = None
    with path.open() as f:
        for line in f:
            if line.startswith('# CATH VERSION:'):
                version = line.split(':')[1].strip()
            if line.startswith('#') or not line.strip():
                continue
            fields = line.split()
            if fields[0] not in domains:
                continue
            if len(fields) != 12 or fields[0] in labels:
                raise ValueError(f'invalid or repeated official row for {fields[0]}')
            labels[fields[0]] = ('.'.join(fields[1:4]), '.'.join(fields[1:5]))
    if version != 'v4.4.0' or set(labels) != domains:
        raise ValueError(f'official labels incomplete or version mismatch: {version}, {len(domains-set(labels))} missing')
    return labels


def partition(counts, namespace):
    """Keep groups intact; target 80/10/10 by domains, reserving a group per split."""
    if len(counts) < 3:
        raise ValueError('three group-disjoint splits require at least three groups')
    total = sum(counts.values())
    remaining = dict(zip(SPLITS, (0.8 * total, 0.1 * total, 0.1 * total)))
    groups = sorted(counts, key=lambda g: (-counts[g], digest(f'stage6-v1|{namespace}|{g}'.encode())))
    assignment = {}
    used = set()
    for i, group in enumerate(groups):
        candidates = [s for s in SPLITS if s not in used] if len(groups) - i == len(set(SPLITS)-used) else SPLITS
        target = max(candidates, key=remaining.get)
        assignment[group] = target
        remaining[target] -= counts[group]
        used.add(target)
    return assignment


def assign(labels):
    superfamilies = defaultdict(Counter)
    topologies = Counter()
    for cat, cath in labels.values():
        superfamilies[cat][cath] += 1
        topologies[cat] += 1
    fold = {}
    for cat, groups in superfamilies.items():
        if len(groups) < 3:
            fold.update(dict.fromkeys(groups, 'excluded'))
        else:
            fold.update(partition(groups, 'fold:' + cat))
    inverse = partition(topologies, 'inverse')
    return {d: (fold[cath], inverse[cat]) for d, (cat, cath) in labels.items()}


def inventory(root, wanted, all_domains, archive, out, stage_relative=STAGE):
    groups = Counter(d.casefold() for d in all_domains)
    exact = {}
    recovery = []
    recovered_dir = out / 'case_safe'
    recovered_dir.mkdir(exist_ok=True)
    seen = set()
    with gzip.open(archive, 'rb') as gz, tarfile.open(fileobj=gz, mode='r|', bufsize=1024*1024) as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).name
            if member.name != 'dompdb/' + name or name in seen:
                raise ValueError(f'unexpected or duplicate archive member {member.name}')
            seen.add(name)
            if name not in wanted:
                continue
            data = tar.extractfile(member).read()
            archived_sha = digest(data)
            if groups[name.casefold()] > 1:
                # The ASCII ID hex encoding stays unique on case-insensitive filesystems.
                leaf = name.encode('ascii').hex() + '.pdb'
                path = stage_relative / 'case_safe' / leaf
                target = recovered_dir / leaf
                if target.exists() and target.read_bytes() != data:
                    raise ValueError(f'conflicting prior restoration {target}')
                if not target.exists():
                    target.write_bytes(data)
                historical = root / 'data/splits/cath' / (name + '.pdb')
                equivalent = historical.is_file() and historical.read_bytes().replace(b'\r\n', b'\n') == data.replace(b'\r\n', b'\n')
                recovery.append({'domain_id': name, 'member': member.name, 'sha256': archived_sha,
                                 'local_historical_matches_member': equivalent, 'pdb_path': str(path)})
            else:
                path = Path('data/splits/cath') / (name + '.pdb')
                target = root / path
            local = target.read_bytes()
            if local != data and local.replace(b'\r\n',b'\n') != data.replace(b'\r\n',b'\n'):
                raise ValueError(f'coordinate mismatch for {name}')
            exact[name] = (str(path), member.name, digest(local), archived_sha, digest(data.replace(b'\r\n',b'\n')))
    if seen != all_domains or set(exact) != wanted:
        raise ValueError(f'archive IDs disagree with S40 or whitelist: {len(seen ^ all_domains)}, {len(set(exact) ^ wanted)}')
    return exact, sorted(recovery, key=lambda r:r['domain_id'])


def write_rows(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    src = HERE/'sources'
    whitelist = root/'data/splits/protein_train.txt'
    raw_s40 = root/'data/raw/cath-S40.list'
    archive = root/'data/raw/cath-S40.pdb.tgz'
    if file_hash(raw_s40) != S40_SHA256 or file_hash(src/'release-s40.list') != S40_SHA256:
        raise ValueError('release and project S40 manifests must match the pinned digest')
    domains, all_domains = exact_ids(whitelist), exact_ids(raw_s40)
    exclusions = set(json.loads((root/'data/splits/protein_holdout_removed.json').read_text()))
    if not (len(domains) == 33956 and len(all_domains) == 34653 and domains == all_domains - exclusions and not domains & exclusions):
        raise ValueError('frozen whitelist inconsistent with frozen CASP exclusion ledger')
    labels = read_labels(src/'cath-domain-list.txt', domains)
    splits = assign(labels)
    coords, recovery = inventory(root, domains, all_domains, archive, HERE)
    rows = []
    by_fold = defaultdict(list)
    for d in sorted(domains):
        path, member, disk_sha, archive_sha, lf_sha = coords[d]
        cat, cath = labels[d]
        fold, inverse = splits[d]
        rows.append(dict(domain_id=d, pdb_path=path, archive_member=member, pdb_sha256=disk_sha,
                         archive_member_sha256=archive_sha, canonical_lf_sha256=lf_sha,
                         topology=cat, superfamily=cath, fold_split=fold, inverse_split=inverse))
        by_fold[cat].append(rows[-1])
    support = []
    for cat, members in sorted(by_fold.items()):
        counts = Counter(r['fold_split'] for r in members)
        groups = {s: len({r['superfamily'] for r in members if r['fold_split']==s}) for s in (*SPLITS,'excluded')}
        support.append(dict(topology=cat,n_domains=len(members),n_superfamilies=sum(groups.values()),
                            **{s: counts[s] for s in (*SPLITS,'excluded')},
                            **{s+'_superfamilies':n for s,n in groups.items()},
                            exclusion_reason='fewer_than_three_distinct_superfamilies' if counts['excluded'] else ''))
    write_rows(HERE/'domains.csv', rows)
    write_rows(HERE/'fold_support.csv', support)
    write_rows(HERE/'case_recovery.csv', recovery)
    source_files = [whitelist, raw_s40, archive, root/'data/splits/protein_holdout_removed.json', src/'release-s40.list',src/'cath-domain-list.txt']
    audit = dict(cath_release='v4.4.0', release_date='2024-12-16',
                 official_urls={'S40':SOURCE+'non-redundant-data-sets/cath-dataset-nonredundant-S40.list',
                                'classification':SOURCE+'cath-classification-data/cath-domain-list.txt'},
                 source_sha256={str(p.relative_to(root)):file_hash(p) for p in source_files},
                 splits_policy='Greedy whole groups; target 80/10/10 of domains, descending group size, SHA256 stage6-v1 tie-break; reserve at least one group for each split. Folds with <3 H groups stay in the denominator as excluded.',
                 s40_rule='Official CATH BLAST 40% identity at 60% longer-sequence coverage; complete 34,653-member source ID list matches byte-for-byte.',
                 full_s40_domains=len(all_domains), casp_removed=len(exclusions), retained_domains=len(rows),
                 case_safe_members=len(recovery), original_paths_not_matching=sum(not r['local_historical_matches_member'] for r in recovery),
                 fold_eligible_classes=sum(not r['excluded'] for r in support), fold_excluded_classes=sum(bool(r['excluded']) for r in support),
                 split_counts={k:dict(Counter(r[k] for r in rows)) for k in ('fold_split','inverse_split')},
                 clusters_by_split={k:{s:len({r[group] for r in rows if r[k]==s}) for s in sorted({r[k] for r in rows})} for k,group in [('fold_split','superfamily'),('inverse_split','topology')]},
                 output_sha256={p.name:file_hash(p) for p in [HERE/'domains.csv',HERE/'fold_support.csv',HERE/'case_recovery.csv']})
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:audit[k] for k in ['retained_domains','case_safe_members','original_paths_not_matching','fold_eligible_classes','fold_excluded_classes','split_counts','clusters_by_split']},sort_keys=True))


if __name__ == '__main__':
    main()
