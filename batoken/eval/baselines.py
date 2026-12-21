"""Baseline registry for Table 1 (Sec. 4.2).

Each baseline declares the modalities it supports; unsupported cells are
marked, never filled with a degraded number. Adapters wrap external code and
are added as the corresponding repositories are integrated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

MODALITIES = ("protein", "rna", "dna", "ligand", "complex")
UNSUPPORTED = "n/a"


class StructureCode(Protocol):
    def encode(self, coords: np.ndarray, **meta) -> list[int]: ...

    def decode(self, tokens: list[int], **meta) -> np.ndarray: ...


@dataclass(frozen=True)
class Baseline:
    name: str
    modalities: tuple[str, ...]
    reference: str
    factory: Callable[[], StructureCode] | None = None   # None until the adapter is integrated

    def supports(self, modality: str) -> bool:
        return modality in self.modalities


BASELINES = {
    "foldseek_3di": Baseline("Foldseek alphabet", ("protein",), "van Kempen et al., 2024"),
    "esm3_structure": Baseline("ESM3 structure tokens", ("protein",), "Hayes et al., 2025"),
    "confseq": Baseline("Conformation description language", ("ligand",), "ConfSeq authors, 2025"),
    "bio2token": Baseline("Bio2Token", MODALITIES, "Liu et al., 2024"),
    "vqvae": Baseline("Vector quantized autoencoder", MODALITIES, "van den Oord et al., 2017"),
    "fsq": Baseline("Finite scalar quantization", MODALITIES, "Mentzer et al., 2024"),
    "independent_rigid_fit": Baseline("Independent tokenization then rigid fit", ("complex",),
                                      "non-learned control"),
}

# BAToken ablations of Table 6, expressed as codec / dictionary overrides.
ABLATIONS = {
    "full": {},
    "torsion_chain": {"note": "replace frames by a torsion chain (ConfSeq-style internal coordinates)"},
    "chain_tree": {"codec": {"tree": "chain"}},
    "single_level": {"codec": {"max_levels": 0}},
    "learned_codebook": {"note": "replace tile dictionary by a VQ codebook over local geometry"},
    "no_protonation_variants": {"dictionary": {"drop_variants": True}},
    "drop_rare_fragments": {"dictionary": {"fragment_min_count": "above threshold only"}},
    "no_interface_tokens": {"codec": {"interface_cutoff": 0.0}},
}
