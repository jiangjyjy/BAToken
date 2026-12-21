"""Build the tile dictionary from the Chemical Component Dictionary and training structures.

    python scripts/build_dictionary.py --out data/dictionary.json \
        [--train-dir DIR ...] [--train-list LIST ROOT] [--sample-per-source N] \
        [--ligand-sdf data/geom.sdf --min-count 10]

Steps: (1) fetch CCD ideal coordinates for standard residues and nucleotides
(plus --extra components); (2) derive atom-subset variants observed in the
training structures (terminal residues, 5' nucleotides without phosphate);
(3) refine geometry and split ring conformers; (4) add enantiomers; (5) build
the ligand fragment library above a frequency threshold; (6) give every
titratable residue template one identity per protonation state (shared
geometry). Only
training structures are used, so test coverage is measured, not assumed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from batoken.structure import Structure  # noqa: E402
from batoken.tiles.ccd import subset_variant, templates_from_ccd_file  # noqa: E402
from batoken.tiles.dictionary import TileDictionary  # noqa: E402
from batoken.tiles.torsions import AMINO_ACIDS, DNA_NUCLEOTIDES, RNA_NUCLEOTIDES  # noqa: E402

CCD_URL = "https://files.rcsb.org/ligands/view/{}.cif"
COMMON_MODIFIED = ["MSE", "SEP", "TPO", "PTR", "HYP", "MLY", "CSO", "PSU", "5MC", "1MA", "2MG", "M2G", "OMC", "OMG"]


def fetch(comp: str, cache: Path) -> Path:
    path = cache / f"{comp}.cif"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CCD_URL.format(comp), path)
    return path


def load_any(p: Path) -> Structure:
    return Structure.from_pdb(p) if p.suffix == ".pdb" else Structure.from_mmcif(p)


_D: TileDictionary | None = None


def _init(dictionary_json: str) -> None:
    global _D
    _D = TileDictionary.from_json(dictionary_json)


def _observed_parts(path: Path) -> list[tuple[str, str, frozenset]]:
    """Atom sets of residue parts that no template matches."""
    D = _D
    try:
        s = load_any(path).heavy_atoms()
    except Exception as e:  # noqa: BLE001
        print(f"  unreadable {path.name}: {e}")
        return []
    out = []
    for (_, _, _, resname), idx in s.residues():
        names = frozenset(s.atom_names[i] for i in idx)
        base_names = {a for t in D.variants(resname, "base") for a in D[t].atom_names}
        for kind in D.kinds_for(resname):
            part = names if kind == "residue" else (
                names - base_names if kind == "sugar_phosphate" else names & base_names)
            if part and D.lookup(resname, kind, part) is None:
                out.append((resname, kind, part))
    return out


def _instances(path: Path) -> list[tuple[int, np.ndarray]]:
    from batoken.geometry.se3 import frame_from_three_atoms
    from batoken.tiling import tile_structure
    D = _D
    try:
        tiling = tile_structure(load_any(path), D)
    except Exception as e:  # noqa: BLE001
        print(f"  unreadable {path.name}: {e}")
        return []
    out = []
    for ti in tiling.tiles:
        x = tiling.structure.coords[ti.atoms]
        t = D[ti.template]
        local = frame_from_three_atoms(*x[list(t.frame_atoms)]).apply_inverse(x)
        out.append((ti.template, local.astype(np.float32)))
    return out


def refine_dictionary(D: TileDictionary, files: list[Path], min_cluster: int, workers: int,
                      mirror_kinds: tuple[str, ...] = (), max_instances: int = 20000) -> TileDictionary:
    """Set template internal coordinates from training instances; split ring conformers.

    For tiles of ``mirror_kinds``, instances of the opposite chirality (e.g.
    L-RNA in a D-RNA template) are left out of refinement, and the enantiomers
    of the refined templates are added afterwards. At most ``max_instances``
    instances per template are kept (uniform reservoir, fixed seed).
    """
    from batoken.tiles.refine import mirror_variants, prefers_mirror, refine_template

    rng = np.random.default_rng(0)
    instances: dict[int, list] = {i: [] for i in range(len(D))}
    seen = Counter()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(D.to_json(),)) as ex:
        for result in ex.map(_instances, files, chunksize=8):
            for t, x in result:
                seen[t] += 1
                if len(instances[t]) < max_instances:
                    instances[t].append(x)
                else:
                    j = rng.integers(seen[t])
                    if j < max_instances:
                        instances[t][j] = x
    out = TileDictionary()
    for i, t in enumerate(D.templates):
        xs = [x.astype(float) for x in instances[i]]
        if t.kind in mirror_kinds:
            kept = [x for x in xs if not prefers_mirror(t, x)]
            if len(kept) < len(xs):
                print(f"  {t.name}: {len(xs) - len(kept)} instances of opposite chirality left out")
            xs = kept
        refined = refine_template(t, xs, min_cluster=min_cluster)
        for r in refined:
            out.add(r)
        if len(refined) > 1:
            print(f"  {t.name}: {seen[i]} instances -> {len(refined)} ring-conformer variants")
    n_refined = sum(len(v) >= 10 for v in instances.values())
    print(f"  refined {n_refined} templates from training instances; kept CCD geometry for {len(D) - n_refined}")
    mirrors = mirror_variants(out.templates, mirror_kinds)
    for m in mirrors:
        out.add(m)
    if mirror_kinds:
        print(f"  added {len(mirrors)} enantiomer templates for {', '.join(mirror_kinds)}")
    return out


def sample(files: list[Path], n: int | None, salt: str) -> list[Path]:
    """Deterministic uniform sample by hashing file names."""
    if n is None or n >= len(files):
        return files
    return sorted(sorted(files, key=lambda p: hashlib.sha1(f"{salt}:{p.name}".encode()).hexdigest())[:n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ccd-cache", default="data/ccd")
    ap.add_argument("--extra", nargs="*", default=COMMON_MODIFIED)
    ap.add_argument("--train-dir", nargs="*", default=[],
                    help="directories of training structures (.pdb/.cif) for atom-subset variants")
    ap.add_argument("--train-list", nargs=2, action="append", default=[], metavar=("LIST", "ROOT"),
                    help="file of structure names (whitespace separated) found as ROOT/<name>.pdb|.cif")
    ap.add_argument("--sample-per-source", type=int, help="deterministic sample size per training source")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-variant-count", type=int, default=20)
    ap.add_argument("--no-refine", action="store_true",
                    help="keep CCD ideal geometry instead of training-set internal coordinates")
    ap.add_argument("--min-cluster", type=int, default=20, help="instances per ring-conformer variant")
    ap.add_argument("--mirror-kinds", nargs="*", default=["sugar_phosphate"],
                    help="tile kinds that also get enantiomer templates (L-RNA); D-amino acids have their "
                         "own CCD components, so residues are not mirrored by default")
    ap.add_argument("--no-protonation", action="store_true",
                    help="do not add protonation identities (HIS:HID/HIE/HIP, ASP:ASH, ...) to titratable residues")
    ap.add_argument("--ligand-sdf", help="ligand corpus for the fragment library (needs RDKit)")
    ap.add_argument("--min-count", type=int, default=10)
    args = ap.parse_args()

    D = TileDictionary()
    comps = sorted(AMINO_ACIDS) + sorted(RNA_NUCLEOTIDES) + sorted(DNA_NUCLEOTIDES) + list(args.extra)
    for comp in comps:
        try:
            path = fetch(comp, Path(args.ccd_cache))
            base = templates_from_ccd_file(path)
            for t in base:
                D.add(t)
            # terminal forms that keep leaving atoms (OXT, OP3)
            for t in templates_from_ccd_file(path, keep_leaving=True):
                if t.variant:
                    D.add(t)
        except Exception as e:  # noqa: BLE001
            print(f"skip {comp}: {e}")
    print(f"CCD templates: {len(D)}")

    sources = [sorted(f for f in Path(d).glob("*") if f.suffix in (".pdb", ".cif")) for d in args.train_dir]
    for lst, root in args.train_list:
        found = []
        for n in Path(lst).read_text(encoding="utf-8").split():
            for ext in (".pdb", ".cif"):
                if (Path(root) / f"{n}{ext}").exists():
                    found.append(Path(root) / f"{n}{ext}")
                    break
        sources.append(sorted(found))
    files = []
    for k, src in enumerate(sources):
        chosen = sample(src, args.sample_per_source, f"src{k}")
        print(f"training source {k}: {len(chosen)} of {len(src)} structures")
        files += chosen

    if files:
        seen = Counter()
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(D.to_json(),)) as ex:
            for parts in ex.map(_observed_parts, files, chunksize=8):
                seen.update(parts)
        for (resname, kind, part), n in seen.most_common():
            if n < args.min_variant_count:
                break
            # smallest existing template that contains the observed atoms
            refs = sorted((D[i] for i in D.variants(resname, kind) if set(part) <= set(D[i].atom_names)),
                          key=lambda t: t.n_atoms)
            if not refs:
                print(f"skip variant {resname}/{kind}: atoms {sorted(part)} not in any template")
                continue
            try:
                D.add(subset_variant(refs[0], part))
            except ValueError as e:
                print(f"skip variant {resname}/{kind}: {e}")
        print(f"after variants: {len(D)}")

        if not args.no_refine:
            D = refine_dictionary(D, files, args.min_cluster, args.workers, tuple(args.mirror_kinds))
            print(f"after geometry refinement and ring-conformer variants: {len(D)}")

    if args.ligand_sdf:
        from rdkit import Chem

        from batoken.tiles.fragments import FragmentLibraryBuilder
        lib = FragmentLibraryBuilder(min_count=args.min_count)
        for mol in Chem.SDMolSupplier(args.ligand_sdf, removeHs=True):
            if mol is not None and mol.GetNumConformers():
                lib.add(mol, mol.GetConformer().GetPositions())
        for t in lib.build():
            D.add(t)
        print(f"after fragments: {len(D)}")

    if not args.no_protonation:
        from batoken.protonation import protonation_variants
        n = len(D)
        D = TileDictionary(protonation_variants(D.templates))
        print(f"after protonation identities: {len(D)} (+{len(D) - n})")

    D.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
