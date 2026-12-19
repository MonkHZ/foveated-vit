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

from fovit.attention import FoveatedAttention, apply_rope, pyramid_pool, rope_2d_tables
from fovit.reference import foveated_attention
from fovit.vit import FoViT, fovit_tiny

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


@pytest.mark.parametrize("cls_view", ["coarse", "full"])
def test_no_nans_with_masks(cls_view):
    attn = FoveatedAttention(64, 4, 14, num_levels=4, radii=(1.5, 3.0, 6.0), cls_view=cls_view)
    y = attn(torch.randn(3, 197, 64))
    assert torch.isfinite(y).all()


def test_cls_view_masks():
    """coarse: CLS sees only the top level. full: CLS sees every token, at any radii."""
    for radii in [(2.0, 4.0, 8.0), (6.0, 12.0, 24.0)]:
        kw = dict(num_levels=4, radii=radii, use_rope=False)
        coarse = FoveatedAttention(32, 2, 16, **kw)
        full = FoveatedAttention(32, 2, 16, cls_view="full", **kw)
        g = coarse.geometry
        seen = lambda a: torch.isfinite(a.attn_bias[0, 1:]).numpy()
        assert (seen(coarse) == g.top_mask).all() and seen(coarse).sum() == 4
        assert (seen(full) == (g.key_level == 0)).all() and seen(full).sum() == 256
        # patch-query rows are unchanged by cls_view
        torch.testing.assert_close(coarse.attn_bias[1:], full.attn_bias[1:])
    with pytest.raises(ValueError):
        FoveatedAttention(32, 2, 16, num_levels=4, radii=(2.0, 4.0, 8.0), cls_view="nope")


def test_full_coverage_with_full_cls_equals_full_attention():
    """Radii so large that every patch sees all tokens at full resolution: with
    cls_view="full" the foveated model must equal the num_levels=1 model; with
    the default coarse CLS view it must not (CLS only sees 4 pooled cells)."""
    torch.manual_seed(0)
    mk = lambda **kw: FoViT(img_size=32, patch_size=2, num_classes=10, dim=64, depth=3,
                            num_heads=2, drop_path=0.0, **kw).eval()
    ref = mk(num_levels=1, radii=())
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        y_ref = ref(x)
        outs = {}
        for cv in ("full", "coarse"):
            m = mk(num_levels=4, radii=(100.0, 200.0, 400.0), cls_view=cv)
            m.load_state_dict(ref.state_dict())
            outs[cv] = m(x)
    torch.testing.assert_close(outs["full"], y_ref, rtol=1e-4, atol=1e-5)
    assert (outs["coarse"] - y_ref).abs().max() > 1e-3


def test_local_and_split_head_masks():
    """periphery=False: patch queries see only level-0 cells of their selection.
    fovea_heads=f: heads < f see the fovea, the rest the periphery; together
    they cover exactly the original selection."""
    kw = dict(num_levels=4, radii=(2.0, 4.0, 8.0), use_rope=False, cls_view="full")
    base = FoveatedAttention(48, 3, 16, **kw)
    g = base.geometry
    lvl0 = g.key_level == 0
    seen = lambda b: torch.isfinite(b[..., 1:, 1:]).numpy()
    local = FoveatedAttention(48, 3, 16, periphery=False, **kw)
    assert (seen(local.attn_bias) == (g.mask & lvl0)).all()
    split = FoveatedAttention(48, 3, 16, fovea_heads=1, **kw)
    m = seen(split.attn_bias)                                  # (h, N, K)
    assert m.shape[0] == 3
    assert (m[0] == (g.mask & lvl0)).all() and (m[1:] == (g.mask & ~lvl0)).all()
    assert ((m[0] | m[1]) == g.mask).all() and not (m[0] & m[1]).any()
    # CLS rows and the CLS key column are the same for every variant
    for a in (local, split):
        torch.testing.assert_close(a.attn_bias[..., :1, :].expand(3, 1, -1),
                                   base.attn_bias[:1].expand(3, 1, -1))
        assert torch.isfinite(a.attn_bias[..., :, 0]).all()
    for bad in (dict(fovea_heads=3), dict(fovea_heads=1, periphery=False)):
        with pytest.raises(ValueError):
            FoveatedAttention(48, 3, 16, **{**kw, **bad})


def test_pyramid_pool_matches_geometry():
    for H, W, L in [(16, 16, 4), (12, 10, 4), (7, 9, 3)]:
        a = FoveatedAttention(16, 1, (H, W), num_levels=L, radii=(1.5, 3.0, 6.0)[:L - 1])
        x = torch.randn(2, 3, H * W, 5, dtype=torch.float64)
        ref = torch.einsum("kn,bhnd->bhkd", torch.from_numpy(a.geometry.pool), x)
        torch.testing.assert_close(pyramid_pool(x, H, W, L), ref)


@pytest.mark.parametrize("kw", [dict(), dict(cls_view="full"), dict(periphery=False),
                                dict(fovea_heads=2, cls_view="full"),
                                dict(pool="rope", cls_view="full"), dict(pool="moment")])
def test_sparse_matches_dense(kw):
    """impl='sparse' (tile gather) computes exactly what the dense mask does."""
    for G, L, radii, tile in [(16, 4, (2.0, 4.0, 8.0), 4), (12, 4, (2.0, 4.0, 8.0), 2)]:
        dense = FoveatedAttention(48, 3, G, num_levels=L, radii=radii, **kw).double()
        sparse = FoveatedAttention(48, 3, G, num_levels=L, radii=radii, impl="sparse", tile=tile,
                                   **kw).double()
        sparse.load_state_dict(dense.state_dict())
        x = torch.randn(2, 1 + G * G, 48, dtype=torch.float64, requires_grad=True)
        yd, ys = dense(x), sparse(x)
        torch.testing.assert_close(ys, yd)
        gd = torch.autograd.grad(yd.square().sum(), x)[0]
        gs = torch.autograd.grad(ys.square().sum(), x)[0]
        torch.testing.assert_close(gs, gd)
    with pytest.raises(ValueError):
        FoveatedAttention(48, 3, 10, num_levels=3, radii=(2.0, 4.0), impl="sparse", tile=4)


def test_soft_falloff():
    """Level weights form a partition of unity; gradients reach the learned
    radii; with the first boundary beyond the image and a sharp edge, every
    query sees all tokens at full resolution, i.e. full attention."""
    a = FoveatedAttention(48, 3, 16, num_levels=4, radii=(2.0, 4.0, 8.0), cls_view="full",
                          falloff="soft", size_bias=False)
    g = a.geometry
    w = a.soft_falloff_bias().exp()                             # (h, N, K)
    assert w.shape == (3, 256, g.K) and (w > 0).all() and (w <= 1 + 1e-6).all()
    # At any one distance the level weights sum to 1: give every cell in row n
    # the same distance, then add up one cell from each level.
    saved = a.cell_dist
    a.cell_dist = torch.linspace(0, 30, 256)[:, None].expand(256, g.K).contiguous()
    w = a.soft_falloff_bias().exp()
    total = sum(w[:, :, o] for o in g.level_offsets)
    torch.testing.assert_close(total, torch.ones_like(total), rtol=0, atol=1e-5)
    a.cell_dist = saved
    y = a(torch.randn(2, 257, 48))
    y.sum().backward()
    assert torch.isfinite(a.falloff_gap.grad).all() and a.falloff_gap.grad.abs().sum() > 0
    assert torch.isfinite(a.falloff_temp.grad).all() and a.falloff_temp.grad.abs().sum() > 0

    torch.manual_seed(0)
    mk = lambda **kw: FoViT(img_size=32, patch_size=2, num_classes=10, dim=64, depth=2,
                            num_heads=2, drop_path=0.0, **kw).eval()
    ref = mk(num_levels=1, radii=())
    soft = mk(num_levels=4, radii=(2.0, 4.0, 8.0), cls_view="full", falloff="soft")
    soft.load_state_dict(ref.state_dict(), strict=False)
    with torch.no_grad():
        for blk in soft.blocks:
            blk.attn.falloff_gap.fill_(50.0)                     # boundaries at 50, 100, 150
            blk.attn.falloff_temp.fill_(-20.0)                   # tau ~ 2e-9
        x = torch.randn(2, 3, 32, 32)
        torch.testing.assert_close(soft(x), ref(x), rtol=1e-3, atol=1e-3)


def test_fovit_layer_options():
    kw = dict(img_size=32, patch_size=2, num_classes=10, dim=48, depth=4, num_heads=3,
              num_levels=4, radii=(2.0, 4.0, 8.0), cls_view="full")
    m = FoViT(local_layers=[2, 3], fovea_heads=1, **kw)
    assert [b.attn.periphery for b in m.blocks] == [True, True, False, False]
    assert [b.attn.fovea_heads for b in m.blocks] == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        FoViT(foveated_layers=[0, 1], local_layers=[2], **kw)
    for opts in (dict(falloff="soft", local_layers=[3]), dict(impl="sparse", fovea_heads=1)):
        model = FoViT(**opts, **kw)
        out = model(torch.randn(2, 3, 32, 32))
        out.sum().backward()
        assert out.shape == (2, 10)
        assert all(p.grad is not None for p in model.parameters())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_moment_pool_zero_variance_equals_mean():
    """Keys constant inside every cell: no variance, so moment == mean pooling."""
    G = 16
    mean = FoveatedAttention(48, 3, G, num_levels=4, radii=(2.0, 4.0, 8.0), use_rope=False,
                             cls_view="full").double()
    mom = FoveatedAttention(48, 3, G, num_levels=4, radii=(2.0, 4.0, 8.0), use_rope=False,
                            cls_view="full", pool="moment").double()
    mom.load_state_dict(mean.state_dict(), strict=False)
    blocks = torch.randn(2, 2, 2, 48, dtype=torch.float64)              # 8x8 constant blocks
    tok = blocks.repeat_interleave(8, 1).repeat_interleave(8, 2).reshape(2, G * G, 48)
    x = torch.cat([torch.randn(2, 1, 48, dtype=torch.float64), tok], 1)
    torch.testing.assert_close(mom(x), mean(x))


def test_moment_pool_matches_explicit_formula():
    """Extra q/k channels add exactly gain * sum_i |q_i|^2 var_i / (2d) per pooled cell."""
    G, dim, h = 16, 48, 3
    d = dim // h
    a = FoveatedAttention(dim, h, G, num_levels=4, radii=(2.0, 4.0, 8.0), use_rope=False,
                          pool="moment").double()
    with torch.no_grad():
        a.moment_gain.copy_(torch.tensor([0.5, 1.0, 2.0]))
    x = torch.randn(2, 1 + G * G, dim, dtype=torch.float64)
    q, k, v = a.qkv(x).reshape(2, -1, 3, h, d).permute(2, 0, 3, 1, 4).unbind(0)
    pool = torch.from_numpy(a.geometry.pool)
    kt, vt = k[:, :, 1:], v[:, :, 1:]
    kp = torch.einsum("kn,bhnd->bhkd", pool, kt)
    var = torch.einsum("kn,bhnd->bhkd", pool, kt * kt) - kp * kp
    var = var.clamp_min(0).unflatten(-1, (-1, 2)).mean(-1)
    var = var * torch.from_numpy(a.geometry.counts > 1)[:, None]
    qsq = q.unflatten(-1, (-1, 2)).pow(2).sum(-1)                        # (B, h, T, d/2)
    extra = torch.einsum("bhti,bhki->bhtk", qsq, var) * a.moment_gain.view(1, h, 1, 1) / (2 * d)
    K = torch.cat([k[:, :, :1], kp], 2)
    V = torch.cat([v[:, :, :1], torch.einsum("kn,bhnd->bhkd", pool, vt)], 2)
    logits = q @ K.transpose(-1, -2) / d ** 0.5 + a.attn_bias
    logits[..., 1:] = logits[..., 1:] + extra
    out = (logits.softmax(-1) @ V).transpose(1, 2).reshape(2, -1, dim)
    torch.testing.assert_close(a(x), a.proj(out))
    a(x).sum().backward()
    assert a.moment_gain.grad is not None and a.moment_gain.grad.abs().sum() > 0


def test_moment_correction_approximates_logsumexp():
    """The Gaussian correction brings a pooled logit closer to the true
    log-mean-exp over the cell than the plain mean does."""
    g = torch.Generator().manual_seed(0)
    d = 16
    mu, sd = torch.randn(d, generator=g), 0.7
    keys = mu + sd * torch.randn(64, d, generator=g)
    q = torch.randn(200, d, generator=g)
    true = torch.logsumexp(q @ keys.T / d ** 0.5, -1) - np.log(64)
    mean_k = keys.mean(0)
    var = keys.var(0, unbiased=False).unflatten(-1, (-1, 2)).mean(-1)
    plain = q @ mean_k / d ** 0.5
    corr = plain + q.unflatten(-1, (-1, 2)).pow(2).sum(-1) @ var / (2 * d)
    assert (corr - true).abs().mean() < 0.25 * (plain - true).abs().mean()


def test_rope_pool_cell_key_is_mean_logit():
    """pool='rope': q . (pooled key) equals the mean of q . k_j over the cell's tokens."""
    G, dim = 8, 16
    a = FoveatedAttention(dim, 1, G, num_levels=3, radii=(2.0, 4.0), pool="rope").double()
    x = torch.randn(1, 1 + G * G, dim, dtype=torch.float64)
    q, k, _ = a.qkv(x).reshape(1, -1, 3, 1, dim).permute(2, 0, 3, 1, 4).unbind(0)
    qt = apply_rope(q[:, :, 1:], a.q_cos, a.q_sin)
    kt = apply_rope(k[:, :, 1:], a.q_cos, a.q_sin)
    pool = torch.from_numpy(a.geometry.pool)
    pooled = torch.einsum("kn,bhnd->bhkd", pool, kt)
    per_token = qt @ kt.transpose(-1, -2)                                   # (1, 1, N, N)
    torch.testing.assert_close(qt @ pooled.transpose(-1, -2),
                               torch.einsum("kn,bhqn->bhqk", pool, per_token))



@pytest.mark.parametrize("patch", [2, 4])
def test_conv_stem(patch):
    """stem='conv' gives the same token grid as the patch embedding and trains."""
    m = FoViT(img_size=32, patch_size=patch, num_classes=10, dim=48, depth=2, num_heads=3,
              num_levels=3, radii=(2.0, 4.0), stem="conv")
    x = torch.randn(2, 3, 32, 32)
    assert m.patch_embed(x).shape == (2, 48, 32 // patch, 32 // patch)
    m(x).sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    with pytest.raises(ValueError):
        FoViT(img_size=30, patch_size=3, dim=48, depth=1, num_heads=3, stem="conv")
