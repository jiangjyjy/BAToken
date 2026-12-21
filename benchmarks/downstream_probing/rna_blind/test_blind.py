import io
import zipfile
from pathlib import Path
import pytest
gemmi = pytest.importorskip('gemmi')
import numpy as np
from blind import coordinates,sanitize,freeze
features = pytest.importorskip('features', reason='needs the RNA tokenizer adapters (tess_ribo, bio2_rna) via STAGE1_RNA_CODE')
geometry, feature, cube, runs, N_SLOTS = features.geometry, features.feature, features.cube, features.runs, features.N_SLOTS
from batoken.geometry.quantize import ProgressiveCubeCode

ROOT=Path(__file__).resolve().parents[3]


def sample():
    p=ROOT/'data/splits/train/rna'
    files=sorted(p.glob('*.cif'))
    if not files:
        pytest.skip('needs RNA3DB training split in data/splits/train/rna (run benchmarks/core/prepare_splits.py)')
    return gemmi.read_structure(str(files[0]))


def test_base_relabel_and_sidechain_deletion():
    st=sample();ch=st[0][0]
    original=coordinates(sanitize(ch))
    for r in ch:
        r.name='Z'
        for a in r:
            if a.name not in ("P","C5'","C4'","C3'","C2'","C1'","O5'","O4'","O3'","O2'"):
                a.name='X'
    blind=coordinates(sanitize(ch))
    np.testing.assert_equal(blind,original)
    # Removing all base geometry leaves the ten-slot readouts and their presence masks identical.
    blind[:,10]=np.nan
    for a in ('batoken','continuous'):
        f,m=feature(original,a)
        g,n=feature(blind,a)
        np.testing.assert_equal(f,g);np.testing.assert_equal(m,n)
    assert len(original)==len(ch) and feature(original,'batoken')[0].shape==(len(ch),N_SLOTS)


def test_geometry_only_bio_and_c4():
    class Bio:
        def encode(self,coordinates):
            assert coordinates.ndim==2 and coordinates.shape[1]==3
            return np.repeat(17,len(coordinates))
    x=np.random.default_rng(5).normal(size=(8,11,3)).astype('float32')
    y=x.copy();y[:,10]=np.nan
    a,m=feature(x,'bio2token',Bio());b,n=feature(y,'bio2token',Bio())
    assert a.shape==(8,N_SLOTS)
    np.testing.assert_equal(a,b);np.testing.assert_equal(m,n)
    assert (a[:,:10]==18).all() and not a[:,10:].any()


def test_cube_matches_batoken_and_fixed_missing_shape():
    xyz=np.random.default_rng(17).uniform(-3,3,(12,3))
    np.testing.assert_equal(cube(xyz,np.pi,8)-1,[ProgressiveCubeCode(np.pi,8).encode(v,0)[0] for v in xyz])
    x=np.random.default_rng(19).normal(size=(5,11,3));x[1,2]=np.nan
    ids,cont,ok=geometry(x);assert ids.shape==(5,16) and cont.shape==(5,36)
    assert not ok[1] and not ids[1].any() and ids[2,0]==1


def test_split_is_frozen_by_cluster():
    if not (ROOT/'data/splits/rna_manifest.json').is_file():
        pytest.skip('needs data/splits/rna_manifest.json (run benchmarks/core/prepare_splits.py on RNA3DB)')
    r=freeze(ROOT)
    tr={a['cluster'] for a in r if a['split']=='train'}
    va={a['cluster'] for a in r if a['split']=='val'}
    assert not tr&va and len(tr)==1246 and len(va)==138
    assert sum(a['split']=='test' for a in r)==619
    assert all('sequence' not in a for a in r)


def test_structure_features_are_rigid_motion_invariant():
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(3);x=rng.normal(size=(45,11,3))
    r=Rotation.random(random_state=rng).as_matrix()
    a,c,m=geometry(x);b,d,n=geometry(x@r+np.array([30.,-3.,7.]))
    np.testing.assert_equal(a,b);np.testing.assert_allclose(c,d,atol=1e-5)

