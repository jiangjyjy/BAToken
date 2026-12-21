import csv
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

coordinates = pytest.importorskip('native_assets', reason='native_assets (local CATH asset loader) is not included in this repository').coordinates
from backbone import SLOTS, anonymous_pdb, clean_spans, domain_from_lines, geometry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

@pytest.fixture(scope="module")
def native():
    row = next(csv.DictReader((HERE/"local_smoke/domains.csv").open()))
    return coordinates(row).decode("ascii").splitlines()

def erased(lines):
    result=[]
    for atom in lines:
        if atom.startswith("ATOM  "):
            if atom[12:16].strip() not in SLOTS:
                continue
            atom = atom[:17]+"UNK"+atom[20:]
        result.append(atom)
    return result

def test_zero_slot_change_after_erasing_labels_and_all_sidechains(native):
    first, second = [domain_from_lines(s) for s in (native, erased(native))]
    assert (first.native>=0).any() and (second.native==-1).all()
    np.testing.assert_array_equal(first.coords,second.coords)
    np.testing.assert_array_equal(first.segments,second.segments)
    assert list(clean_spans(first))==list(clean_spans(second))
    for a,b in clean_spans(first):
        assert anonymous_pdb(first.coords[a:b])==anonymous_pdb(second.coords[a:b])
        for categorical in (True, False):
            np.testing.assert_array_equal(geometry(first.coords[a:b],categorical),
                                          geometry(second.coords[a:b],categorical))

def test_extracted_inputs_drop_native_numbering_and_sidechains(native):
    raw=domain_from_lines(native).coords[:5]
    surrogate=[r for r in anonymous_pdb(raw).splitlines() if r.startswith("ATOM")]
    assert set(r[17:20] for r in surrogate)=={"GLY"}
    assert {r[12:16].strip() for r in surrogate}==set(SLOTS)
    assert set(int(r[22:26]) for r in surrogate)==set(range(1,6))

def test_rigid_transform_invariance(native):
    domain=domain_from_lines(native)
    a,b=max(clean_spans(domain),key=lambda v:v[1]-v[0])
    x=domain.coords[a:b]
    y=x@Rotation.from_rotvec([1.132,.428,-.394]).as_matrix()+[2,-3,10]
    np.testing.assert_array_equal(geometry(x,True),geometry(y,True))
    np.testing.assert_allclose(geometry(x,False),geometry(y,False),atol=1e-6)

def test_missing_atom_breaks_encoder_spans(native):
    d=domain_from_lines(native)
    d.coords[3,3]=np.nan
    spans=list(clean_spans(d))
    assert all(not a<=3<b for a,b in spans)
    assert len(d.coords)==len(d.native)

def test_fixed_scoring_roster_handles_sidechain_only_and_ambiguous_native(native):
    atom = next(r for r in native if r.startswith("ATOM"))
    extra = atom[:12]+" CB "+atom[16:22]+"9801"+atom[26:]
    conflict = atom[:17]+"UNK"+atom[20:]
    lines = [atom, conflict, extra]
    source = domain_from_lines(lines)
    blind = domain_from_lines(erased(lines), source.positions)
    assert len(source.coords)==len(blind.coords)==2
    assert source.native[0]==-1 and np.isnan(blind.coords[1]).all()
    np.testing.assert_array_equal(source.coords, blind.coords)
    np.testing.assert_array_equal(source.segments, blind.segments)
