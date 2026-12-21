import importlib.util

import numpy as np
import pytest

from batoken.code import Codec, CodecConfig
from batoken.code.tokens import Action
from batoken.protonation import Protonation, assign_protonation, attach, default_state, protonation_variants
from batoken.tiles import TileDictionary
from batoken.tiling import tile_structure
from batoken.validity import structural_validity
from batoken.world import apply_symbolic


@pytest.fixture
def prot_dictionary(dictionary):
    return TileDictionary(protonation_variants(dictionary.templates))


def test_variants_share_geometry_and_differ_in_identity(dictionary, prot_dictionary):
    asp = [t for t in prot_dictionary.templates if t.component == "ASP"]
    assert sorted(t.name for t in asp) == ["ASP:ASH", "ASP:ASP"]
    ref = dictionary[dictionary.index("ASP")]
    for t in asp:
        assert np.array_equal(t.coords, ref.coords) and t.base_name == "ASP"
    assert "ALA" in prot_dictionary and "ALA:ALA" not in prot_dictionary      # non-titratable untouched
    again = TileDictionary.from_json(prot_dictionary.to_json())
    assert [t.protonation for t in again.templates] == [t.protonation for t in prot_dictionary.templates]


def test_default_state_follows_model_pka():
    assert default_state("HIS", 7.0) == "HIE" and default_state("HIS", 5.0) == "HIP"
    assert default_state("ASP", 7.0) == "ASP" and default_state("ASP", 3.0) == "ASH"
    assert default_state("LYS", 7.0) == "LYS" and default_state("LYS", 11.0) == "LYN"


def test_tiling_uses_labels_and_falls_back(prot_dictionary, peptide):
    keys = [(c, r, i) for (c, r, i, n), _ in peptide.heavy_atoms().residues() if n == "ASP"]
    assert keys
    s = peptide.subset(np.arange(peptide.n_atoms))
    s.protonation = {keys[0]: "ASH"}
    t = tile_structure(s, prot_dictionary)
    labels = [prot_dictionary[x.template].protonation for x in t.tiles
              if prot_dictionary[x.template].component == "ASP"]
    assert labels[0] == "ASH" and set(labels[1:]) <= {"ASP"}
    assert t.protonation_given == 1 and t.protonation_default == len(keys) + sum(
        n == "CYS" for (_, _, _, n), _ in s.heavy_atoms().residues()) - 1


def test_protonate_action_keeps_geometry(prot_dictionary, peptide):
    codec = Codec(prot_dictionary, CodecConfig(trans_half_extent=32.0))
    state = codec.encode(peptide, k=4).code
    i = next(n for n, tc in enumerate(state.entities[0].tiles) if prot_dictionary[tc.template].name == "ASP:ASP")
    after = apply_symbolic(codec, state, Action("protonate", 0, i, prot_dictionary.index("ASP:ASH")))
    a, b = codec.decode(codec.vocab.serialize(state)), codec.decode(codec.vocab.serialize(after))
    assert np.allclose(a.coords, b.coords) and structural_validity(b, prot_dictionary).valid
    with pytest.raises(ValueError):          # protonation never changes the component
        apply_symbolic(codec, state, Action("protonate", 0, i, prot_dictionary.index("CYS:CYS")))


@pytest.mark.skipif(importlib.util.find_spec("pdb2pqr") is None, reason="pdb2pqr not installed")
def test_pdb2pqr_prediction_tracks_ph(peptide, tmp_path):
    neutral = assign_protonation(peptide, ph=7.0)
    acidic = assign_protonation(peptide, ph=1.0)
    assert neutral.method == "pdb2pqr+propka" and neutral.n_fallback == 0
    assert neutral.counts.get("ASH", 0) == 0 and acidic.counts.get("ASH", 0) > 0
    p = tmp_path / "prot.json"
    acidic.save(p)
    assert Protonation.load(p).labels == acidic.labels
    s = attach(peptide.subset(np.arange(peptide.n_atoms)), acidic)
    assert s.protonation == acidic.labels and s.ph == 1.0


@pytest.mark.skipif(importlib.util.find_spec("pdb2pqr") is None, reason="pdb2pqr not installed")
def test_pdb2pqr_parses_residue_numbers_above_999(peptide):
    s = peptide.subset(np.arange(peptide.n_atoms))
    s.res_ids = s.res_ids + 1000                      # the PQR chain and residue columns run together
    p = assign_protonation(s, ph=7.0)
    assert p.n_fallback == 0 and all(r >= 1000 for _, r, _ in p.labels)
