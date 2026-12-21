import numpy as np
import pytest

from batoken.geometry import (
    Frame,
    OutOfRangeError,
    ProgressiveRotationCode,
    ProgressiveTorsionCode,
    ProgressiveTranslationCode,
    circular_difference,
    frame_from_three_atoms,
    geodesic_distance,
    random_rotation,
    relative_transform,
)


def test_relative_transform_is_invariant_to_global_motion():
    rng = np.random.default_rng(0)
    Ti = Frame(random_rotation(rng), rng.normal(size=3))
    Tj = Frame(random_rotation(rng), rng.normal(size=3))
    G = Frame(random_rotation(rng), rng.normal(size=3) * 10)
    a = relative_transform(Ti, Tj)
    b = relative_transform(G.compose(Ti), G.compose(Tj))
    assert np.allclose(a.R, b.R) and np.allclose(a.t, b.t)
    assert np.allclose(Ti.compose(a).t, Tj.t)


def test_frame_from_three_atoms_is_orthonormal():
    rng = np.random.default_rng(1)
    F = frame_from_three_atoms(*rng.normal(size=(3, 3)))
    assert np.allclose(F.R.T @ F.R, np.eye(3)) and np.isclose(np.linalg.det(F.R), 1.0)


@pytest.mark.parametrize("k", [0, 1, 3, 6, 10])
def test_rotation_code_error_bound(k):
    rng = np.random.default_rng(k)
    code = ProgressiveRotationCode(8)
    for _ in range(200):
        R = random_rotation(rng)
        b, r = code.encode(R, k)
        assert len(r) == k
        assert geodesic_distance(R, code.decode(b, r)) <= code.theta(k) + 1e-9


@pytest.mark.parametrize("k", [0, 2, 5, 9])
def test_translation_code_error_bound(k):
    rng = np.random.default_rng(k)
    code = ProgressiveTranslationCode(24.0, 12)
    for _ in range(200):
        t = rng.uniform(-24, 24, size=3)
        assert np.linalg.norm(code.decode(*code.encode(t, k)) - t) <= code.error_bound(k) + 1e-9
    with pytest.raises(OutOfRangeError):
        code.encode(np.array([30.0, 0, 0]), k)


def test_progressive_prefix_refines():
    """Truncating residuals gives the coarser code: the code is progressive."""
    code = ProgressiveTranslationCode(24.0, 12)
    t = np.array([3.21, -7.7, 11.05])
    b, r = code.encode(t, 8)
    for k in range(8):
        assert (b, r[:k]) == code.encode(t, k)


def test_torsion_code_error_bound():
    code = ProgressiveTorsionCode(36)
    for k in range(6):
        for a in np.linspace(-np.pi, np.pi, 97):
            assert abs(circular_difference(code.decode(*code.encode(a, k)), a)) <= code.half_width(k) + 1e-12
