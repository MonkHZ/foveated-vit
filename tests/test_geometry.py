"""Run with: python -m pytest tests/test_geometry.py  or  python tests/test_geometry.py  (NumPy only)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
try:
    import pytest
except ImportError:
    import _mini_pytest as pytest

from fovit.geometry import build_geometry
from fovit.reference import full_attention, foveated_attention

CONFIGS = [
    (14, 14, 3, (2.0, 5.0)),
    (14, 14, 4, (1.5, 3.0, 6.0)),
    (13, 9, 3, (2.0, 4.0)),        # odd, non-square grid -> ragged border cells
    (28, 28, 4, (2.0, 4.0, 8.0)),
    (7, 7, 1, ()),                 # single level == full attention
]


@pytest.mark.parametrize("H,W,L,radii", CONFIGS)
def test_each_query_covers_every_token_exactly_once(H, W, L, radii):
    g = build_geometry(H, W, L, radii)
    coverage = g.mask.astype(int) @ g.member.astype(int)          # (N, N)
    assert (coverage == 1).all()


@pytest.mark.parametrize("H,W,L,radii", CONFIGS)
def test_query_sees_itself_at_full_resolution(H, W, L, radii):
    g = build_geometry(H, W, L, radii)
    lvl0 = g.key_level == 0
    own = g.mask[:, lvl0][np.arange(g.N), np.arange(g.N)]
    assert own.all()


@pytest.mark.parametrize("H,W,L,radii", CONFIGS)
def test_pool_rows_are_averages(H, W, L, radii):
    g = build_geometry(H, W, L, radii)
    np.testing.assert_allclose(g.pool.sum(1), 1.0)
    assert g.counts.sum() == g.N * L


def test_huge_radii_reduce_to_full_attention():
    rng = np.random.default_rng(0)
    g = build_geometry(10, 12, 3, (1e9, 1e9))
    q, k, v = rng.normal(size=(3, g.N, 16))
    np.testing.assert_allclose(foveated_attention(q, k, v, g), full_attention(q, k, v), atol=1e-10)


@pytest.mark.parametrize("H,W,L,radii", CONFIGS)
def test_size_bias_is_exact_for_piecewise_constant_inputs(H, W, L, radii):
    """If k and v are constant inside every coarsest cell, pooling loses nothing,
    and the log(count) bias makes foveated attention equal full attention."""
    g = build_geometry(H, W, L, radii)
    rng = np.random.default_rng(1)
    top = np.where(g.top_mask)[0]
    cell_of_token = top[np.argmax(g.member[top], axis=0)]
    kc, vc = rng.normal(size=(2, g.K, 8))
    k, v = kc[cell_of_token], vc[cell_of_token]
    q = rng.normal(size=(g.N, 8))
    np.testing.assert_allclose(foveated_attention(q, k, v, g), full_attention(q, k, v), atol=1e-10)


def test_without_size_bias_it_is_not_exact():
    g = build_geometry(14, 14, 3, (2.0, 5.0))
    rng = np.random.default_rng(2)
    top = np.where(g.top_mask)[0]
    cell_of_token = top[np.argmax(g.member[top], axis=0)]
    kc, vc = rng.normal(size=(2, g.K, 8))
    q = rng.normal(size=(g.N, 8))
    out = foveated_attention(q, kc[cell_of_token], vc[cell_of_token], g, size_bias=False)
    assert not np.allclose(out, full_attention(q, kc[cell_of_token], vc[cell_of_token]))


def test_keys_grow_slower_than_tokens():
    small = build_geometry(14, 14, 4, (2.0, 4.0, 8.0)).keys_per_query().mean()
    big = build_geometry(28, 28, 5, (2.0, 4.0, 8.0, 16.0)).keys_per_query().mean()
    assert big / small < 2.0          # tokens grew 4x


def test_bad_radii_rejected():
    with pytest.raises(ValueError):
        build_geometry(14, 14, 3, (5.0, 2.0))
    with pytest.raises(ValueError):
        build_geometry(14, 14, 3, (2.0,))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
