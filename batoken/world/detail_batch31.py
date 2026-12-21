"""PyTorch batching for the 6-bit protein detail streams.

Use `DataLoader(state_paths, batch_size=..., collate_fn=collate_detail_states)`
on the before and after state paths separately. The returned codes keep their
on-disk IDs at all atom positions.
"""
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..code.local_detail31 import DETAIL_PAD_ID, K, unpack_tokens


class DetailBatch(NamedTuple):
    codes: torch.Tensor  # Signed, shape (states, atoms); also the 64-class target IDs.

    @property
    def padding_mask(self) -> torch.Tensor:
        """True at padding positions, as expected by an attention key_padding_mask."""
        return self.codes.eq(DETAIL_PAD_ID)

    @property
    def embedding_ids(self) -> torch.Tensor:
        """Indices for lookup with padding_idx=0 in a K+1 row detail embedding."""
        return self.codes + 1

    def token_losses(self, logits: torch.Tensor) -> torch.Tensor:
        """Per-atom cross entropy with zero loss and zero gradient at padding."""
        if logits.shape != (*self.codes.shape, K):
            raise ValueError(f"Expected logits of shape {(*self.codes.shape, K)}")
        valid = ~self.padding_mask
        losses = F.cross_entropy(logits[valid], self.codes[valid], reduction="none")
        return losses.new_zeros(self.codes.shape).masked_scatter(valid, losses)


def collate_detail_states(state_paths, *, stream="learned") -> DetailBatch:
    """DataLoader collate_fn for detail-stream state NPZ paths; batch each pair role separately."""
    if stream not in ("learned", "fixed"):
        raise ValueError("Expected the learned or fixed protein detail stream")
    rows = []
    for path in state_paths:
        with np.load(path, allow_pickle=False) as state:
            codes = unpack_tokens(state[stream].tobytes(), state["detail_count"].item())
        rows.append(torch.from_numpy(codes).long())
    if not rows:
        return DetailBatch(torch.empty((0, 0), dtype=torch.long))
    return DetailBatch(pad_sequence(rows, batch_first=True, padding_value=DETAIL_PAD_ID))
