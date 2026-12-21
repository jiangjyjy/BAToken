import numpy as np
import pytest

from batoken.code import Codec, CodecConfig
from batoken.structure import Structure
from batoken.synthetic import build_peptide
from batoken.tiles import TileDictionary

RESIDUES = ["GLY", "ALA", "SER", "CYS", "ASP", "PHE", "PRO"]


@pytest.fixture(scope="session")
def dictionary():
    return TileDictionary.builtin()


@pytest.fixture
def codec(dictionary):
    return Codec(dictionary, CodecConfig(trans_half_extent=32.0))


@pytest.fixture
def peptide(dictionary):
    rng = np.random.default_rng(7)
    return build_peptide(dictionary, list(rng.choice(RESIDUES, 40)), rng=rng)


@pytest.fixture
def complex_ab(dictionary):
    """Two chains in contact plus a distant third chain that needs a <link> record."""
    rng = np.random.default_rng(3)
    a = build_peptide(dictionary, list(rng.choice(RESIDUES, 20)), rng=rng, chain="A")
    b = build_peptide(dictionary, list(rng.choice(RESIDUES, 12)), rng=rng, chain="B")
    c = build_peptide(dictionary, ["ALA", "PHE", "SER"], rng=rng, chain="C")
    b.coords = b.coords - b.coords.mean(0) + a.coords.mean(0) + np.array([4.0, 0, 0])
    c.coords = c.coords - c.coords.mean(0) + a.coords.mean(0) + np.array([60.0, 0, 0])
    parts = [a, b, c]
    return Structure(np.concatenate([p.coords for p in parts]),
                     np.concatenate([p.elements for p in parts]), np.concatenate([p.atom_names for p in parts]),
                     np.concatenate([p.res_names for p in parts]), np.concatenate([p.res_ids for p in parts]),
                     np.concatenate([p.chain_ids for p in parts]))
