"""An optional 6-bit protein heavy-atom detail stream for a decoded BAToken state.

The old stream supplies atom identities, order and residue frames. Only encoding
uses observed coordinates. The detail stream contains no coordinates, masks or
per-state fitted transforms. Only the learned codebook is shared across states.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.vq import vq

from batoken.geometry.se3 import kabsch


K = 64
DETAIL_PAD_ID = -1  # In-memory batch padding; stored detail IDs occupy all six bits.
GROUPS = ("backbone", "carbon", "nitrogen", "oxygen", "sulfur", "other")
BACKBONE = frozenset(("N", "CA", "C", "O", "OXT"))
VERSION = "batoken-local-detail-v1"


def base_map(decoded_obj, coords=None):
    """Map decoded heavy atoms to ((entity, serialized tile position), atom name)."""
    xyz = np.asarray(decoded_obj.coords if coords is None else coords, dtype=float)
    if xyz.shape != (len(decoded_obj.atom_names), 3):
        raise ValueError("Expected one coordinate per decoded atom")
    positions, result = {}, {}
    for entity, tile_slice in zip(decoded_obj.entity_of_tile, decoded_obj.tile_slices, strict=True):
        e = int(entity)
        pos = positions.get(e, 0)
        positions[e] = pos + 1
        for i in range(tile_slice.start, tile_slice.stop):
            if decoded_obj.elements[i].strip().upper() in ("H", "D", "T"):
                continue
            key = ((e, pos), decoded_obj.atom_names[i])
            if key in result:
                raise ValueError("Ambiguous atom identity in decoded tile")
            result[key] = xyz[i]
    return result


def _codes(tokens):
    codes = np.asarray(tokens)
    if codes.ndim != 1 or (codes.size and (codes.dtype.kind not in "iu" or np.any(codes < 0) or np.any(codes >= K))):
        raise ValueError("Expected a one-dimensional sequence of unsigned 6-bit token IDs")
    return codes.astype(np.uint8, copy=False)


def pack_tokens(tokens):
    """Little-endian bit stream, padding only the last byte."""
    codes = _codes(tokens)
    bits = (codes[:, None] >> np.arange(6, dtype=np.uint8)) & 1
    return np.packbits(bits.ravel(), bitorder="little").tobytes()


def unpack_tokens(payload, n_tokens):
    if not isinstance(n_tokens, (int, np.integer)) or n_tokens < 0 or len(payload) != (6*n_tokens+7)//8:
        raise ValueError("Inconsistent 6-bit sidecar length")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")
    if np.any(bits[6*n_tokens:]):
        raise ValueError("Nonzero padding after last sidecar token")
    return (bits[:6*n_tokens].reshape(-1, 6) @ (1 << np.arange(6, dtype=np.uint8))).astype(np.uint8)


def _group(name):
    if name in BACKBONE:
        return "backbone"
    return {"C": "carbon", "N": "nitrogen", "O": "oxygen", "S": "sulfur"}.get(name.lstrip("0123456789")[:1], "other")


def _layout(base):
    # Sorting by decoder-derived ids, independent of file iteration order.
    ids = sorted({r for r, n in base if n == "CA" and (r, "N") in base and (r, "C") in base},
                 key=lambda r: (type(r).__name__, repr(r)))
    index = {r: i for i, r in enumerate(ids)}
    keys = [key for key in base if key[0] in index and not key[1].lstrip("0123456789").startswith(("H", "D", "T"))]
    keys.sort(key=lambda key: (index[key[0]], key[1]))
    frames = np.zeros((len(ids), 3, 3))
    if ids:
        n, ca, c = (np.asarray([base[r, name] for r in ids], dtype=float) for name in ("N", "CA", "C"))
        x, v = c - ca, n - ca
        nx = np.linalg.norm(x, axis=1)
        good = np.isfinite(nx) & (nx > 1e-6)
        x[good] /= nx[good, None]
        y = v - (v*x).sum(axis=1)[:, None]*x
        ny = np.linalg.norm(y, axis=1)
        good &= np.isfinite(ny) & (ny > 1e-6)
        y[good] /= ny[good, None]
        frames[good] = np.stack((x[good], y[good], np.cross(x[good], y[good])), axis=2)
    owners = np.asarray([index[r] for r, _ in keys], dtype=int)
    return keys, frames[owners]


def token_keys(decoded):
    """Ordered heavy atoms represented by the sidecar, determined by base alone."""
    return _layout(decoded)[0]


def _noncollinear(points):
    return len(points) >= 3 and np.linalg.svd(points-points.mean(axis=0), compute_uv=False)[1] > 1e-5


def _residuals(decoded, observed, keys, frames):
    matched = np.array([key in observed for key in keys], dtype=bool)
    xyz = np.asarray([decoded[key] for key in keys], dtype=float).reshape(-1, 3)
    ref = np.full_like(xyz, np.nan)
    if matched.any():
        ref[matched] = np.asarray([observed[key] for key, ok in zip(keys, matched) if ok], dtype=float)
    matched &= np.isfinite(xyz).all(axis=1) & np.isfinite(ref).all(axis=1) & np.any(frames, axis=(1, 2))
    for anchor_names in ({"CA"}, {"N", "CA", "C"}):
        anchors = matched & np.array([key[1] in anchor_names for key in keys], dtype=bool)
        if _noncollinear(xyz[anchors]) and _noncollinear(ref[anchors]):
            transform = kabsch(ref[anchors], xyz[anchors])
            delta = transform.apply(ref[matched]) - xyz[matched]
            # Sub-nanometre numerical noise from a rigid fit should not create
            # separate words for physically identical offsets.
            local = np.round(np.einsum("ni,nij->nj", delta, frames[matched]), decimals=8)
            return np.flatnonzero(matched), local
    return np.empty(0, dtype=int), np.empty((0, 3), dtype=float)


def collect_residuals(decoded, raw):
    """Group actual finite matched encoder residuals for training-set fitting only."""
    keys, frames = _layout(decoded)
    idx, delta = _residuals(decoded, raw, keys, frames)
    groups = np.asarray([_group(keys[i][1]) for i in idx], dtype="U10")
    return {g: delta[groups == g] for g in GROUPS if np.any(groups == g)}


def _fit_book(points, rng, n_iter):
    points = np.ascontiguousarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.zeros((K, 3), dtype=float)
    unique = np.unique(points, axis=0)
    nonzero = unique[np.any(unique != 0., axis=1)]
    centers = np.zeros((K, 3))
    n = min(K-1, len(nonzero))
    if n:
        centers[1:n+1] = nonzero[rng.choice(len(nonzero), n, replace=False)]
    for _ in range(n_iter):
        labels, _ = vq(points, centers)
        counts = np.bincount(labels, minlength=K)
        sums = np.stack([np.bincount(labels, weights=points[:, j], minlength=K) for j in range(3)], axis=1)
        update = counts > 0
        update[0] = False
        new = centers.copy()
        new[update] = sums[update] / counts[update, None]
        if np.allclose(centers, new, rtol=0., atol=1e-6):
            break
        centers = new
    return centers


class DetailCodec:
    """Code 0 copies the old atom, codes 1–63 select residue-local Cartesian offsets."""

    def __init__(self, books):
        self.books = np.asarray(books, dtype=np.float64).copy()
        if self.books.shape != (len(GROUPS), K, 3) or not np.isfinite(self.books).all() or self.books[:, 0].any():
            raise ValueError("Invalid detail codebooks")

    @classmethod
    def fixed(cls, *, k=K, span=2.0):
        """Training-free codebook: three concentric shells of 21 directions each."""
        if k != K or not np.isfinite(span) or span <= 0:
            raise ValueError("Expected 64 words and a finite positive span")
        i = np.arange(21, dtype=float)
        z = 1. - 2.*(i+.5)/len(i)
        a = np.pi*(3.-np.sqrt(5.))*i
        directions = np.stack((np.sqrt(1.-z*z)*np.cos(a), np.sqrt(1.-z*z)*np.sin(a), z), axis=1)
        book = np.concatenate([np.zeros((1, 3)), *(directions*r*span for r in (.18, .45, 1.))])
        return cls(np.stack([book]*len(GROUPS)))

    @classmethod
    def fit(cls, training_residuals, *, k=K, seed=31, max_samples=100_000, n_iter=20):
        """Fit shared codebooks from grouped residuals supplied by the train split.

        Groups absent from the fitting examples reuse the pooled training codebook.
        """
        if k != K or n_iter < 1 or max_samples < 1:
            raise ValueError("Expected 64 words and positive fitting limits")
        if set(training_residuals) - set(GROUPS):
            raise ValueError("Unknown residual training group")
        rng = np.random.default_rng(seed)
        def sample(values):
            x = np.asarray(values, dtype=float)
            if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
                raise ValueError("Expected finite local XYZ training offsets")
            if len(x) > max_samples:
                x = x[rng.choice(len(x), max_samples, replace=False)]
            return x
        data = {g: sample(training_residuals[g]) for g in GROUPS if g in training_residuals and len(training_residuals[g])}
        if not data:
            raise ValueError("No matched training residuals")
        pooled = _fit_book(sample(np.concatenate(list(data.values()))), rng, n_iter) if len(data) < len(GROUPS) else None
        return cls(np.stack([_fit_book(data[g], rng, n_iter) if g in data else pooled for g in GROUPS]))

    def encode(self, decoded, raw):
        keys, frames = _layout(decoded)
        idx, delta = _residuals(decoded, raw, keys, frames)
        groups = np.asarray([_group(keys[i][1]) for i in idx], dtype="U10")
        tokens = np.zeros(len(keys), dtype=np.uint8)
        for group_id, group in enumerate(GROUPS):
            members = groups == group
            if members.any():
                labels, _ = vq(delta[members], self.books[group_id])
                tokens[idx[members]] = labels
        return tokens

    def decode(self, decoded, tokens):
        """Decode one state, optionally taking a row with trailing batch padding."""
        keys, frames = _layout(decoded)
        row = np.asarray(tokens)
        count = len(keys)
        if row.ndim != 1 or row.size < count:
            raise ValueError("Sidecar count does not match the decoded base tokens")
        if row.size > count and (row.dtype.kind != "i" or np.any(row[count:] != DETAIL_PAD_ID)):
            raise ValueError("Only trailing -1 padding is allowed beyond the sidecar count")
        tokens = _codes(row[:count])
        corrected = dict(decoded)
        if keys:
            groups = [GROUPS.index(_group(name)) for _, name in keys]
            local = self.books[groups, tokens]
            xyz = np.asarray([decoded[key] for key in keys]) + np.einsum("nij,nj->ni", frames, local)
            corrected.update(zip(keys, xyz))
        return corrected

    def save(self, path):
        with open(path, "wb") as file:
            np.savez(file, version=VERSION, groups=np.asarray(GROUPS), books=self.books)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != VERSION or tuple(z["groups"]) != GROUPS:
                raise ValueError("Unsupported codebook version or group order")
            return cls(z["books"])
