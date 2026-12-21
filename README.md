<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="BAToken" width="440">
</picture>

**A certified all-atom structure language across biomolecules**

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Jiyue Jiang, Yuheng Shan, Yitain Xiao, Wei Wu<br>
Carnegie Mellon University · National University of Singapore<br>

</div>

BAToken turns a 3D all-atom biomolecular structure (coordinates **x** plus chemical graph **G**) into a finite, grammar-structured token string, and decodes it back with a per-structure error bound you can check. One vocabulary covers **proteins, RNA/DNA, small-molecule ligands and multi-entity interfaces**.

<p align="center">
  <img src="assets/overview.png" width="92%" alt="BAToken overview">
</p>

## Why BAToken

Existing structure representations sit on either side of an accuracy gap:

- **Archival codecs** (Foldcomp, PDC, ProteStAr) rebuild proteins to 0.01–0.13 Å, but their bitstreams are protein-only and opaque, so a model cannot edit them and they cannot carry RNA, ligands or interfaces.
- **Learned tokenizers** (VQ/FSQ codebooks) feed neural models, but reconstruct at 0.17–1.55 Å, can break covalent bonds, leave steric clashes, and give no guarantee for any individual structure.

BAToken is built to be both precise and model-friendly:

| Property | How BAToken gets it |
|---|---|
| **Chemically valid by construction** | Rigid chemical tiles (residues with protonation state, nucleobase and sugar–phosphate tiles, ligand fragments cut at rotatable bonds) fix every intra-tile bond length and angle through the grammar, not through a loss term. |
| **Per-structure error certificate** | Tiles are placed by progressive SE(3) relative frames on a low-depth spanning tree. Each refinement level halves the bin width, and a telescoping bound gives every atom an upper error `b_a(k)`, so `RMSD ≤ ε_k ≤ τ` holds for each encoding. |
| **Side-chain detail at force-field grade** | An optional detail layer (element-grouped residual codebooks, decode-then-select, a 1-bit symmetry flip and a contact guard) brings protein side chains below 0.1 Å. |
| **One vocabulary, composable** | Complexes are written as `s(A:B) = s(A) ⊕ s(B) ⊕ s_int(A,B)`: partners are encoded independently and joined by interface tokens. |
| **Usable downstream** | Sequence-blind projections (BAToken-Blind) for leakage-free probing, action-conditioned multi-step editing, and grammar-masked autoregressive generation in which every sample decodes. |

### Main results (from the paper)

| Setting | Result |
|---|---|
| Protein reconstruction, 791 states | **0.059 Å** all-atom RMSD, TM-score 0.99994, 116/116 states pass repeated OpenMM ff14SB checks |
| RNA, 619 structurally dissimilar RNA3DB chains (τ = 1.0 Å) | **0.122 Å** all-atom RMSD, TM-score 0.972, C4′-lDDT 1.000 |
| Certificate | No atom violated the bound across **3,490** CASP14/15 and RNA3DB encodings, τ ∈ [0.1, 2.0] Å |
| Sensitivity | Detects every 0.2 Å single-site displacement (16/16 protein chains, 599/599 RNA chains) |
| Frozen-token transfer | Top-1 retrieval on all 264 NMR conformers; first among discrete tokenizers for fold classification on 33,956 CATH domains |
| Multi-step editing | 29/31 five-step mutation trajectories pass repeated force-field checks, against 0/31 for two ESM3 all-atom decoding pipelines |
| Multi-entity complexes, 6,386 interfaces | iRMSD 0.50–0.59 Å, 99.64–99.83 % of per-bond checks pass |

## Installation

Requires Python ≥ 3.10. The core codec only needs NumPy, SciPy and PyYAML.

```bash
git clone https://github.com/jiangjyjy/BAToken.git
cd BAToken

# core package + test runner
pip install -e ".[dev]"

# optional extras, needed by some benchmarks
pip install -e ".[io]"        # gemmi: mmCIF/PDB reading for real structures
pip install -e ".[model]"     # torch: world model and autoregressive RNA generation
pip install -e ".[physics]"   # openmm + pdbfixer: force-field audits
pip install -e ".[ligand]"    # rdkit: ligand fragment tiles
pip install -e ".[eval]"      # posebusters: physical validity checks
```

Check the install:

```bash
pytest -q          # 107 passed, 9 skipped (the skips need optional extras)
```

## Quick start

### Python

```python
from pathlib import Path
from batoken.code import Codec, CodecConfig
from batoken.geometry import rmsd
from batoken.structure import Structure
from batoken.tiles import TileDictionary

dictionary = TileDictionary.load(Path("data/dictionary_paper.json"))
codec = Codec(dictionary, CodecConfig.from_yaml(Path("configs/default.yaml")))

structure = Structure.from_pdb("my_protein.pdb")       # or Structure.from_mmcif(...)
encoded = codec.encode(structure, epsilon=0.5)          # ask for RMSD <= 0.5 A

tokens = list(encoded.tokens)                           # the token string
cert = encoded.certificate
print(len(tokens), cert.k, cert.rmsd_bound, cert.met)  # refinement levels, certified bound

decoded = codec.decode(tokens)                          # back to heavy-atom coordinates
print(rmsd(decoded.coords, encoded.target_coords))      # measured error, never above the bound
decoded.to_structure(dictionary).to_pdb("decoded.pdb")
```

A self-contained version that builds a synthetic peptide (no input file needed):

```bash
python examples/quickstart.py
```

```text
tolerance 1.00 A |  107 tokens | levels k= 4 | certified bound 0.6546 A | measured RMSD 0.1663 A | met=True
tolerance 0.50 A |  121 tokens | levels k= 5 | certified bound 0.3567 A | measured RMSD 0.1125 A | met=True
tolerance 0.10 A |  179 tokens | levels k= 8 | certified bound 0.0666 A | measured RMSD 0.0390 A | met=True
```

A tighter tolerance adds refinement levels, one token per level on each tree edge.

### Command line

```bash
python benchmarks/core/encode.py my_protein.pdb --epsilon 0.25 \
    --dictionary data/dictionary_paper.json --config configs/default.yaml \
    --tokens tokens.txt --decoded decoded.pdb
```

This prints the certificate as JSON (levels `k`, `rmsd_bound`, `realized_rmsd`, `coverage`, `bits_per_atom`, tree depth and so on) and writes the token string and the decoded structure.

## How it works

**1. Chemical tiles** (`batoken/tiling.py`, `batoken/tiles/`). A tile is a maximal rigid chemical unit with quantized internal torsions ψ. Proteins split at residues, with protonation variants such as HID/HIE/HIP; nucleic acids split into a nucleobase tile and a sugar–phosphate tile; ligands split at rotatable bonds into frequent rigid fragments. Each tile emits a dictionary index κ built from training CCD topologies, so any accepted token string decodes with exact intra-tile bonds and angles and never creates a bond that is absent from G. Rare or modified atoms that no template matches go into a **sparse carrier** (atom name plus a quantized offset from the nearest decoded anchor), so no heavy atom is silently dropped.

**2. Certified SE(3) frames** (`batoken/code/tree.py`, `batoken/geometry/`). Each tile has an intrinsic frame from three non-collinear atoms (N, Cα, C for residues; C4′, C3′, O4′ or base anchors for nucleotides). Along each edge of a minimum-depth spanning tree over the tile contact graph, the encoder emits the SE(3)-invariant relative transform `T_ij = T_i⁻¹ T_j`, quantized progressively: rotations on an SO(3) base partition refined by k binary levels (θ_k = θ₀ 2⁻ᵏ), translations on a cubic lattice (δ_k = δ₀ 2⁻ᵏ).

**3. Error certificate** (`batoken/code/certificate.py`). For every atom *a* reached through edges e₁ … e_d,

```
‖x̂_a − x_a‖ ≤ r_a + 2⁻ᵏ Σ_m ( τ_m(0) + θ₀ ‖x̃_a − o_m‖ ) =: b_a(k)
```

and `RMSD(x, x̂) ≤ sqrt(mean_a b_a(k)²) =: ε_k`. The encoder picks the smallest k with ε_k ≤ τ. A shallow tree keeps the bound tight; a sequential chain tree would let angular error accumulate along a macromolecule.

**4. Protein side-chain detail** (`batoken/code/local_detail31.py`, `batoken/energy/`). An optional layer with element-grouped 64-entry residual codebooks (6 bits per atom in each residue's backbone frame), closed-loop decode-then-select quantization scored after projection, a 1-bit flip for symmetric terminal atoms (ASP, GLU, PHE, TYR, ARG, VAL, LEU), and a contact guard that resolves clashes introduced by explicit protonation.

**5. Interfaces, readouts and generation** (`batoken/code/codec.py`, `batoken/code/tokens.py`, `batoken/world/`). Interface tokens store progressive relative transforms across contacting inter-entity tile pairs. Fixed-width sequence-blind projections strip residue and base identity for leakage-free probing. A grammar parser (`CodeParser`) masks illegal next tokens during sampling, so every generated string decodes.

## Configuration

Codec hyperparameters live in [`configs/default.yaml`](configs/default.yaml):

| Key | Default | Meaning |
|---|---|---|
| `codec.torsion_n_base` | 36 | 10° base bins for tile torsions |
| `codec.rot_n_base` | 8 | coarse SO(3) partition (8³ cells), refined by binary levels |
| `codec.trans_half_extent`, `trans_n_base` | 24 Å, 12 | translation lattice for tree and interface edges (δ₀ = 4 Å) |
| `codec.max_levels` | 24 | upper limit on refinement levels; the certificate picks k |
| `codec.tree` | `min_depth` | spanning tree (BFS from a graph centre); chain and Fenwick trees are ablations |
| `codec.tree_contact_cutoff` | 4.5 Å | heavy-atom contact for tile-graph edges |
| `codec.interface_cutoff` | 5.0 Å | contact threshold for interface tokens |

## Tile dictionaries

| File | Contents |
|---|---|
| `data/dictionary_paper.json` | Dictionary used in the paper: CCD topologies refined on training structures, with protonation and modified-residue variants |
| `data/dictionary_ccd.json` | CCD ideal geometry only, without training-set refinement |
| `data/dictionary.json` | Small base dictionary |
| `data/ccd/*.cif` | CCD templates for standard amino acids, nucleotides and common modified residues |

To build a dictionary from your own training split: `python benchmarks/core/build_dictionary.py --train-dir <dir> --out my_dictionary.json`.

## Repository layout

```text
BAToken/
├── batoken/                    # the library
│   ├── structure.py            # all-atom Structure container, PDB / mmCIF I/O
│   ├── tiling.py               # chemical tiling and the sparse carrier
│   ├── validity.py             # bond, angle and steric checks
│   ├── protonation*.py         # protonation-aware tile identities
│   ├── synthetic.py            # synthetic peptides and nucleic acids for tests and examples
│   ├── tiles/                  # templates, CCD loader, dictionary building and refinement
│   ├── geometry/               # SE(3)/SO(3) utilities, progressive quantizers
│   ├── code/                   # codec, spanning trees, certificate, token grammar, detail layer
│   ├── energy/                 # chemistry-preserving projection, OpenMM utilities
│   ├── world/                  # edit actions, transition datasets, world model
│   └── eval/                   # metrics, baselines, cluster-paired bootstrap
├── benchmarks/                 # scripts behind the paper's experiments (see below)
├── configs/default.yaml
├── data/                       # tile dictionaries and CCD templates
├── examples/quickstart.py
└── tests/                      # unit tests for the library
```

## Reproducing the paper

The scripts in `benchmarks/` are the ones used for the paper. The structural datasets are public but not bundled (see [Data](#data)).

| Paper | Script(s) | Notes |
|---|---|---|
| Data splits (§2.3) | `benchmarks/core/prepare_splits.py` | writes sequence- and cluster-disjoint protein and RNA3DB splits to `data/splits/` |
| Tile dictionary (§2.1) | `benchmarks/core/build_dictionary.py` | |
| Protonation labels | `benchmarks/core/assign_protonation.py` | needs `[physics]` |
| Certificate sweep (Table 1, Fig. 2e–f) | `benchmarks/core/certify_sweep.py` | `--set protein=<dir> --set rna=<dir> --tolerances 2 1 0.5 0.25 0.1` |
| Tree ablation, serialization stability | `benchmarks/core/serialization_stability.py`, `residual_budget.py` | |
| World model (§3.4) | `benchmarks/core/train_world_model.py`, `eval_table5.py` | needs `[model]` |
| Closed-loop side-chain detail (§2.2, Table 4) | `benchmarks/closed_loop_detail/` | see the [folder README](benchmarks/closed_loop_detail/README.md) |
| Autoregressive RNA generation (§3.6, Table 5) | `benchmarks/rna_ar/build_dataset.py`, then `train_rna_ar.py` | needs `[model,io]` |
| Frozen-token RNA probes (§3.3, Fig. 4a–d) | `benchmarks/downstream_probing/rna_blind/` | baseline arms need the RiboSphere and Bio2Token code |
| CATH protein probes (§3.3, Table 2) | `benchmarks/downstream_probing/protein_cath/` | needs the CATH v4.4 S40 archive |
| Five-step rollout (§3.4, Table 3) | `benchmarks/rollout/run.py` | needs `[physics,io]`; the Bio2Token arm needs its official code |
| ESM3 force-field audit (§3.5, Table 4) | `benchmarks/esm3_eval/` | needs `esm==3.2.3` and OpenMM |

**Additional dependencies.** The library, the dictionaries and the `core`, `closed_loop_detail` and `rna_ar` benchmarks run on their own. The probing, rollout and ESM3 scripts also import data loaders and precomputed artifacts that are not included in this repository: the CATH archive helpers (`native_assets`, `repair_cath_archive`), the rollout exporters (`export_real`, `carrier`, `closed_archive`, `partial_geometry`), the learned side-chain codebook and the archived per-sample results. Baseline tokenizers (Bio2Token, RiboSphere, ESM3) have to be installed from their own releases; the scripts find them through environment variables (`BIO2_SOURCE`, `A2_BIO_SOURCE`, `STAGE1_RNA_CODE`, `STAGE7_ROOT`). Treat these folders as the reference for the exact evaluation protocol.

## Tests

```bash
pytest -q                                              # library tests
(cd benchmarks/closed_loop_detail && pytest -q)
(cd benchmarks/rna_ar && pytest -q)                    # needs torch
(cd benchmarks/downstream_probing/rna_blind && pytest -q)
(cd benchmarks/downstream_probing/protein_cath && pytest -q)
```

Tests that need a dataset or an optional dependency are skipped when it is missing.

## Data

All experiments use public data:

- **Proteins**: [CATH v4.4 S40](https://www.cathdb.info/) (dictionary building; 33,956 domains for frozen-token transfer), [CASP14/15](https://predictioncenter.org/) (certification), [RCSB PDB](https://www.rcsb.org/)
- **RNA**: [RNA3DB](https://github.com/marcellszi/rna3db) component-disjoint splits, plus deduplicated PDB NMR ensembles (264 conformers)
- **Complexes**: PDB protein–ligand, protein–protein and protein–nucleic-acid interfaces (6,386 shared interfaces)
- **Ligands**: [GEOM](https://github.com/learningmatter-mit/geom) fragments and [PLINDER](https://www.plinder.sh/) protein–ligand splits

## Citation

If you use BAToken, please cite:

```bibtex
@misc{jiang2027batoken,
  title  = {{BAToken}: a certified all-atom structure language across biomolecules},
  author = {Jiang, Jiyue and Shan, Yuheng and Xiao, Yitain and Wu, Wei},
  year   = {2027},
  url    = {https://github.com/jiangjyjy/BAToken}
}
```

## License

BAToken is licensed under the [MIT License](LICENSE): you may use, modify and redistribute it, including commercially, as long as the copyright notice is kept.

The logo files in `assets/` (generated by `assets/make_logo.py`) are covered by the same license.
