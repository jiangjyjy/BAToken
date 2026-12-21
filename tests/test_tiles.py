import numpy as np

from batoken.tiles import TileDictionary
from batoken.tiles.ccd import parse_cif, subset_variant, templates_from_ccd
from batoken.tiling import tile_structure

ALA_CCD = """data_ALA
_chem_comp.id ALA
_chem_comp.type "L-PEPTIDE LINKING"
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
ALA N   N N -0.966 0.493 1.500
ALA CA  C N 0.257 0.418 0.692
ALA C   C N -0.094 0.017 -0.716
ALA O   O N -1.056 -0.682 -0.923
ALA CB  C N 1.204 -0.620 1.296
ALA OXT O Y 0.661 0.439 -1.742
ALA H   H N -1.383 -0.425 1.482
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
ALA N  CA SING
ALA CA C  SING
ALA CA CB SING
ALA C  O  DOUB
ALA C  OXT SING
ALA N  H  SING
"""


def test_torsions_preserve_bonds_and_angles(dictionary):
    rng = np.random.default_rng(0)
    for t in dictionary.templates:
        for _ in range(5):
            x = t.build(rng.uniform(-np.pi, np.pi, t.n_torsions))
            db, da = t.check_internal(x)
            assert db < 1e-10 and da < 1e-10
            assert np.allclose(t.measure_torsions(x)[: t.n_torsions], t.measure_torsions(t.build(t.measure_torsions(x))))
            assert np.linalg.norm(x, axis=1).max() <= t.radius_bound() + 1e-9


def test_frame_atoms_never_move(dictionary):
    rng = np.random.default_rng(1)
    for t in dictionary.templates:
        x = t.build(rng.uniform(-np.pi, np.pi, t.n_torsions))
        assert np.allclose(x[list(t.frame_atoms)], t.coords[list(t.frame_atoms)])


def test_dictionary_roundtrip(tmp_path, dictionary):
    p = tmp_path / "dict.json"
    dictionary.save(p)
    d2 = TileDictionary.load(p)
    assert [t.name for t in d2.templates] == [t.name for t in dictionary.templates]
    assert np.allclose(d2[3].coords, dictionary[3].coords, atol=1e-6)


def test_ccd_parser_drops_leaving_atoms_and_hydrogens():
    cif = parse_cif(ALA_CCD)
    assert cif["_chem_comp"][0]["type"] == "L-PEPTIDE LINKING"
    (t,) = templates_from_ccd(ALA_CCD)
    assert t.atom_names == ["N", "CA", "C", "O", "CB"]
    assert [x.name for x in t.torsions] == ["psi_o"]
    v = subset_variant(t, ["N", "CA", "C", "CB"])
    assert v.name == "ALA[-O]" and v.n_torsions == 0


def test_tiling_covers_peptide(dictionary, peptide):
    tiling = tile_structure(peptide, dictionary)
    assert tiling.coverage == 1.0
    assert len(tiling.entities) == 1 and tiling.entities[0].kind == "protein"
    assert len(tiling.inter_bonds) == len(tiling.tiles) - 1     # one peptide bond per residue pair


def test_zmatrix_roundtrip_and_refinement(dictionary):
    from batoken.tiles.refine import refine_template, zmatrix

    rng = np.random.default_rng(2)
    for t in dictionary.templates:
        z = zmatrix(t)
        assert z is not None
        x = z.build(z.measure(t.coords), t.n_atoms)
        assert np.allclose(x, t.coords, atol=1e-8)          # Z-matrix is exact on the template itself
    pro = dictionary[dictionary.index("PRO")]
    z = zmatrix(pro)
    # two ring conformers: perturb the ring dihedrals in opposite directions
    insts = []
    for sign in (1, -1):
        for _ in range(30):
            v = z.measure(pro.coords)
            for k, e in enumerate(z.entries):
                if e.ring:
                    v[3 + 3 * k + 2] += sign * np.radians(30) + rng.normal(0, 0.02)
            insts.append(z.build(v, pro.n_atoms))
    refined = refine_template(pro, insts, min_cluster=10)
    assert len(refined) == 2 and refined[1].name == "PRO~c1"
    for r in refined:
        assert r.atom_names == pro.atom_names and r.check_internal(r.coords) == (0.0, 0.0)


def test_enantiomer_templates(dictionary, peptide):
    """Mirror templates: achiral tiles are skipped; a mirrored structure tiles onto them and stays certified."""
    from batoken.code import Codec, CodecConfig
    from batoken.tiles.refine import MIRROR_SUFFIX, mirror_variants

    mirrors = mirror_variants(dictionary.templates, ("residue",))
    names = {m.name for m in mirrors}
    assert "GLY" + MIRROR_SUFFIX not in names and "ALA" + MIRROR_SUFFIX in names
    for m in mirrors:
        assert m.check_internal(m.coords) == (0.0, 0.0)
    D = TileDictionary(dictionary.templates + mirrors)
    mirrored = peptide.subset(np.arange(peptide.n_atoms))
    mirrored.coords = peptide.coords * np.array([-1.0, 1, 1])
    tiling = tile_structure(mirrored, D)
    for ti in tiling.tiles:
        t = D[ti.template]
        assert t.name.endswith(MIRROR_SUFFIX) == (t.component != "GLY")
    codec = Codec(D, CodecConfig(trans_half_extent=32.0))
    res = codec.encode(tiling=tiling, epsilon=0.25)
    err = np.linalg.norm(codec.decode(res.tokens).coords - res.target_coords, axis=1)
    assert np.all(err <= res.bound_terms.bounds(res.certificate.k) + 1e-9)
