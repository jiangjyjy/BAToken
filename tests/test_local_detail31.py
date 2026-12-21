import numpy as np
import pytest

from batoken.code.local_detail31 import (
    DETAIL_PAD_ID, K, DetailCodec, base_map, collect_residuals, pack_tokens, token_keys, unpack_tokens,
)
from batoken.geometry.se3 import kabsch


def example():
    base = {}
    for i, ca in enumerate(np.array([[0, 0, 0], [8, 0, 0], [0, 9, 0], [0, 0, 7]], dtype=float)):
        for name, offset in {"N": (0, 1, 0), "CA": (0, 0, 0), "C": (1, 0, 0), "CB": (0, 0, -1)}.items():
            base[i, name] = ca + offset
    target = dict(base)
    for i in range(4):
        target[i, "CB"] = target[i, "CB"] + [.25, .50, -.35]
    return base, target


def rotate(obj):
    return {k: np.asarray([xyz[2], xyz[0], xyz[1]]) + [8., -2., 4.] for k, xyz in obj.items()}


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 37, 64])
def test_packed_stream(n):
    codes = (np.arange(n, dtype=np.uint8)*13) % 64
    blob = pack_tokens(codes)
    assert len(blob) == (n*6 + 7)//8
    assert np.array_equal(unpack_tokens(blob, n), codes)
    if n % 4:
        with pytest.raises(ValueError, match="padding"):
            unpack_tokens(blob[:-1] + bytes([blob[-1] | 128]), n)
    with pytest.raises(ValueError):
        unpack_tokens(blob + b"x", n)
    with pytest.raises(ValueError):
        pack_tokens([64])


def test_fit_roundtrip_blind_decode_invariant_to_pose_and_input_order(tmp_path):
    base, target = example()
    codec = DetailCodec.fit(collect_residuals(base, target), seed=22)
    codes = codec.encode(base, target)
    assert len(codes) == len(base) and np.count_nonzero(codes) == 4
    p = tmp_path / "codebook.npz"
    codec.save(p)
    rebuilt = DetailCodec.load(p).decode(dict(reversed(list(base.items()))), unpack_tokens(pack_tokens(codes), len(codes)))
    for key in base:
        assert rebuilt[key] == pytest.approx(target[key], abs=1e-9)
    assert np.array_equal(codec.encode(base, rotate(target)), codes)
    assert np.array_equal(codec.encode(rotate(base), target), codes)
    moved = codec.decode(rotate(base), codes)
    for key, value in rotate(target).items():
        assert moved[key] == pytest.approx(value, abs=1e-9)
    assert not codec.encode(base, base).any()


def test_missing_reference_atom_keeps_its_slot_and_fixed_has_same_size():
    base, target = example()
    del target[0, "CB"]
    learned = DetailCodec.fit(collect_residuals(base, target))
    fixed = DetailCodec.fixed()
    for codec in (learned, fixed):
        tokens = codec.encode(base, target)
        assert tokens[token_keys(base).index((0, "CB"))] == 0
        assert len(tokens) == len(base)
        assert len(pack_tokens(tokens)) == 12
        for k, x in codec.decode(base, np.zeros_like(tokens)).items():
            assert x == pytest.approx(base[k])
        with pytest.raises(ValueError, match="count"):
            codec.decode(base, tokens[1:])
    no_frame = {(0, "N"): [0., 0., 0.], (0, "CA"): [1., 0., 0.], (0, "C"): [2., 0., 0.]}
    assert np.array_equal(fixed.encode(no_frame, no_frame), [0, 0, 0])
    assert collect_residuals(no_frame, no_frame) == {}


def test_independently_redecoded_old_stream(codec, peptide):
    state = codec.encode(peptide, k=5)
    decoded = codec.decode(state.tokens)
    base, target = base_map(decoded), base_map(decoded, coords=state.target_coords)
    detail = DetailCodec.fixed()
    blob = pack_tokens(detail.encode(base, target))
    independent = base_map(codec.decode(list(state.tokens)))
    output = detail.decode(independent, unpack_tokens(blob, len(token_keys(independent))))
    anchors = [k for k in base if k[1] == "CA"]
    fit = kabsch(np.array([target[k] for k in anchors]), np.array([base[k] for k in anchors]))
    ids = token_keys(base)
    ref = fit.apply(np.array([target[k] for k in ids]))
    assert np.linalg.norm(np.array([output[k] for k in ids])-ref) <= np.linalg.norm(np.array([base[k] for k in ids])-ref)+1e-8


def test_decode_only_accepts_padding_after_the_last_atom():
    base, target = example()
    codec = DetailCodec.fixed()
    codes = codec.encode(base, target).astype(np.int64)
    padded = np.append(codes, [DETAIL_PAD_ID, DETAIL_PAD_ID])
    expected = codec.decode(base, codes)
    actual = codec.decode(base, padded)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    with pytest.raises(ValueError):
        pack_tokens(padded)
    with pytest.raises(ValueError):
        codec.decode(base, np.append(codes, 0))
    padded[len(codes) - 1] = DETAIL_PAD_ID
    with pytest.raises(ValueError):
        codec.decode(base, padded)


@pytest.mark.parametrize("stream", ["learned", "fixed"])
def test_detail_state_dataloader_padding_and_loss(tmp_path, stream):
    torch = pytest.importorskip("torch")
    from functools import partial
    from batoken.world.detail_batch31 import collate_detail_states

    paths, expected_rows = [], []
    for i, row in enumerate(([0, 63, 0], [0, 14], [])):
        path = tmp_path / f"state{i}.npz"
        fixed = list(reversed(row))
        np.savez_compressed(path, detail_count=len(row),
                            learned=np.frombuffer(pack_tokens(row), dtype=np.uint8),
                            fixed=np.frombuffer(pack_tokens(fixed), dtype=np.uint8))
        paths.append(path)
        expected_rows.append(list(row) if stream == "learned" else fixed)
    loader = torch.utils.data.DataLoader(paths, batch_size=3,
                                         collate_fn=partial(collate_detail_states, stream=stream))
    batch = next(iter(loader))
    expected = [row + [DETAIL_PAD_ID] * (3 - len(row)) for row in expected_rows]
    assert batch.codes.dtype == torch.long
    assert batch.codes.tolist() == expected
    assert batch.padding_mask.tolist() == [[False]*3, [False, False, True], [True]*3]

    embedding = torch.nn.Embedding(K + 1, 2, padding_idx=0)
    vectors = embedding(batch.embedding_ids)
    assert torch.all(vectors[batch.padding_mask] == 0)
    vectors.sum().backward()
    assert torch.all(embedding.weight.grad[0] == 0)
    assert torch.all(embedding.weight.grad[1] == 3)  # Three actual code-0 atoms.

    logits = torch.zeros((*batch.codes.shape, K)).masked_fill(batch.padding_mask[..., None], float("nan"))
    logits.requires_grad_()
    terms = batch.token_losses(logits)
    assert torch.all(terms[batch.padding_mask] == 0)
    assert torch.allclose(terms[~batch.padding_mask], torch.full((5,), float(np.log(K))))
    terms.sum().backward()
    assert torch.all(logits.grad[batch.padding_mask] == 0)
    assert torch.all(logits.grad[..., 0][batch.codes == 0] < 0)

    for items in ([], [paths[-1]]):
        empty = collate_detail_states(items)
        assert empty.codes.shape == (len(items), 0)
        empty_logits = torch.empty((*empty.codes.shape, K), requires_grad=True)
        loss = empty.token_losses(empty_logits).sum()
        assert loss.item() == 0
        loss.backward()
