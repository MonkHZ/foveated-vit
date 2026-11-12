"""PyTorch checks. Run with: python -m pytest tests/test_attention.py  or  python tests/test_attention.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
try:
    import pytest
except ImportError:
    import _mini_pytest as pytest

from fovit.attention import FoveatedAttention, apply_rope, rope_2d_tables
from fovit.reference import foveated_attention, local_attention
from fovit.vit import fovit_tiny

torch.manual_seed(0)


def _single_head_qkv(attn, x):
    """Recover the module's per-token q, k, v (single head) for the reference."""
    q, k, v = attn.qkv(x).chunk(3, dim=-1)
    return q[0].double().numpy(), k[0].double().numpy(), v[0].double().numpy()


def test_matches_numpy_reference_without_prefix_or_rope():
    attn = FoveatedAttention(16, 1, (10, 12), num_levels=3, radii=(2.0, 4.0),
                             num_prefix_tokens=0, use_rope=False).double()
    x = torch.randn(1, 120, 16, dtype=torch.float64)
    with torch.no_grad():
        got = attn(x)
        q, k, v = _single_head_qkv(attn, x)
        ref = foveated_attention(q, k, v, attn.geometry)
        ref = attn.proj(torch.from_numpy(ref)[None])
    torch.testing.assert_close(got, ref)


def test_single_level_is_plain_attention():
    attn = FoveatedAttention(32, 4, 6, num_levels=1, radii=(), num_prefix_tokens=1,
                             use_rope=False)
    x = torch.randn(2, 37, 32)
    with torch.no_grad():
        q, k, v = attn.qkv(x).reshape(2, 37, 3, 4, 8).permute(2, 0, 3, 1, 4)
        ref = torch.softmax(q @ k.transpose(-1, -2) / 8 ** 0.5, -1) @ v
        ref = attn.proj(ref.transpose(1, 2).reshape(2, 37, 32))
        torch.testing.assert_close(attn(x), ref, rtol=1e-4, atol=1e-5)


def test_rope_depends_only_on_offsets():
    cos, sin = rope_2d_tables(torch.tensor([[1.0, 2.0], [4.0, 7.5], [11.0, 12.5]],
                                           dtype=torch.float64), 16)
    q, k = torch.randn(2, 16)
    s01 = apply_rope(q[None], cos[:1], sin[:1]) @ apply_rope(k[None], cos[1:2], sin[1:2]).T
    # shift both positions by the same offset -> same score
    cos2, sin2 = rope_2d_tables(torch.tensor([[1.0 + 10, 2.0 - 3], [4.0 + 10, 7.5 - 3]],
                                             dtype=torch.float64), 16)
    s01b = apply_rope(q[None], cos2[:1], sin2[:1]) @ apply_rope(k[None], cos2[1:2], sin2[1:2]).T
    torch.testing.assert_close(s01, s01b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("foveated_layers", [None, [], [0, 1, 2, 3, 4, 5]])
def test_vit_forward_backward(foveated_layers):
    model = fovit_tiny(img_size=64, patch_size=8, num_classes=10,
                       foveated_layers=foveated_layers)
    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out.shape == (2, 10)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_no_nans_with_masks():
    attn = FoveatedAttention(64, 4, 14, num_levels=4, radii=(1.5, 3.0, 6.0))
    y = attn(torch.randn(3, 197, 64))
    assert torch.isfinite(y).all()


def test_local_only_matches_numpy_reference():
    attn = FoveatedAttention(16, 1, (10, 12), num_levels=3, radii=(2.0, 4.0),
                             num_prefix_tokens=0, use_rope=False, local_only=True).double()
    x = torch.randn(1, 120, 16, dtype=torch.float64)
    with torch.no_grad():
        got = attn(x)
        q, k, v = _single_head_qkv(attn, x)
        ref = attn.proj(torch.from_numpy(local_attention(q, k, v, attn.geometry))[None])
    torch.testing.assert_close(got, ref)


def test_local_only_drops_periphery_but_keeps_fovea():
    kw = dict(dim=32, num_heads=4, grid_size=16, num_levels=4, radii=(2.0, 4.0, 8.0))
    fov, loc = FoveatedAttention(**kw), FoveatedAttention(**kw, local_only=True)
    g, P = fov.geometry, 1
    fine = torch.from_numpy(g.key_level == 0)
    allowed_f = torch.isfinite(fov.attn_bias)[P:, P:]
    allowed_l = torch.isfinite(loc.attn_bias)[P:, P:]
    assert torch.equal(allowed_l, allowed_f & fine)       # same fovea, no pooled cells
    assert not allowed_l[:, ~fine].any()
    assert (loc.keys_per_query() < fov.keys_per_query()).all()
    cls = torch.isfinite(loc.attn_bias)[0]
    assert cls[:P].all() and torch.equal(cls[P:], fine)   # CLS sees every token once
    y = loc(torch.randn(2, 257, 32))
    assert torch.isfinite(y).all()


def test_foveated_layers_selects_blocks():
    model = fovit_tiny(img_size=32, patch_size=4, num_classes=10, num_levels=3, radii=(2.0, 4.0),
                       foveated_layers=[0, 2], local_only=True)
    kinds = [(b.attn.full, b.attn.local_only) for b in model.blocks]
    assert kinds[0] == (False, True) and kinds[2] == (False, True)
    assert all(k == (True, False) for i, k in enumerate(kinds) if i not in (0, 2))
    with pytest.raises(ValueError):
        fovit_tiny(img_size=32, patch_size=4, foveated_layers=[12])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
