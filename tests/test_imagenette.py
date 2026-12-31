import json
from pathlib import Path

import pytest
import numpy as np
import torch
import torch.nn.functional as F

from fovit.attention import FoveatedAttention, apply_rope
from scripts.imagenette_fixation import Fixation, choose_patches, partial_block
from scripts.imagenette_holdout import split_indices, summarize, paired_views
from scripts.imagenette_report import analyze, bootstrap_weights, per_photo
from scripts.imagenette_scale import Config, LEVELS, LOCAL, corrupt, interactions, network, views


@pytest.fixture(scope="module", autouse=True)
def small_tensors():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_scale_and_corruption_pairing():
    imgs = torch.randint(256, (4, 3, 144, 144), dtype=torch.uint8)
    small, large = [views(imgs, n, torch.Generator().manual_seed(3)) for n in (64, 128)]
    torch.testing.assert_close(small, F.avg_pool2d(large, 2))
    for img in (small, large):
        for name in LEVELS:
            for level in (1, 3, 5):
                out = corrupt(img, name, level)
                assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1
                torch.testing.assert_close(corrupt(img, name, level), out)


def test_interaction_sign_and_matching():
    runs = [dict(size=n, seed=1, variant=v, clean=c, degraded=c-1)
            for n, v, c in [(64, "prior", 40), (64, "local", 42),
                            (128, "prior", 51), (128, "local", 50)]]
    assert interactions(runs)[0]["clean"] == 3
    assert interactions(runs)[0]["degraded"] == 3
    runs[-1]["seed"] = 2
    assert not interactions(runs)


@pytest.mark.parametrize("variant", LOCAL)
def test_variants(variant):
    m = network(Config(dim=16), 32, variant)
    assert [i for i, b in enumerate(m.blocks) if not b.attn.periphery] == list(LOCAL[variant])
    assert all(b.attn.cls_view == "full" for b in m.blocks)
    assert all(b.attn.full == (variant == "full") for b in m.blocks)
    x = torch.randn(2, 3, 32, 32)
    m(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize("variant", ["prior", "delayed", "local", "full"])
def test_fixation_full_budget_and_last_cls_match(variant):
    model = network(Config(dim=16), 32, variant).eval()
    x = torch.randn(3, 3, 32, 32)
    for mode in ("adaptive", "center", "cls_only"):
        actual = Fixation(model, mode, side=8).eval()(x)
        torch.testing.assert_close(actual, model(x), rtol=1e-4, atol=1e-6)


def test_window_edges_and_unselected_residuals():
    patches = choose_patches(8, torch.tensor([0, 63]), 16)
    assert patches.shape == (2, 16)
    assert patches[0, 0] == 0 and patches[1, -1] == 63
    model = network(Config(dim=16), 32, "prior").eval()
    x = torch.randn(2, 65, 16)
    for block in (model.blocks[3], model.blocks[6]):
        out, fix = partial_block(block, x, patches, select=True)
        expected = block(x)
        active = torch.zeros(2, 65, dtype=torch.bool)
        active[:, 0] = True
        active.scatter_(1, patches + 1, True)
        torch.testing.assert_close(out[active], expected[active])
        assert torch.equal(out[~active], x[~active])
        assert (fix >= 0).all() and (fix < 64).all()


@pytest.mark.parametrize("kind", ["local", "full", "hard", "soft"])
def test_pooled_attention_matches_original_dense_gradients(kind):
    a = FoveatedAttention(16, 2, 6, num_levels=1 if kind == "full" else 3,
                           radii=() if kind == "full" else (2., 4.), cls_view="full",
                           periphery=kind != "local", falloff="soft" if kind == "soft" else "hard")
    x = torch.randn(2, 37, 16, requires_grad=True)
    q, k, v = a.qkv(x).reshape(2, 37, 3, 2, 8).permute(2, 0, 3, 1, 4).unbind()
    pool = lambda t: torch.einsum("kn,bhnd->bhkd", a.pool, t[:, :, 1:])
    q = torch.cat((q[:, :, :1], apply_rope(q[:, :, 1:], a.q_cos, a.q_sin)), 2)
    k = torch.cat((k[:, :, :1], apply_rope(pool(k), a.k_cos, a.k_sin)), 2)
    v = torch.cat((v[:, :, :1], pool(v)), 2)
    mask = a.attn_bias
    if kind == "soft":
        mask = mask.expand(2, -1, -1).clone()
        mask[:, 1:, 1:] = a.soft_falloff_bias()
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    expected = a.proj(y.transpose(1, 2).reshape_as(x))
    actual = a(x)
    torch.testing.assert_close(actual, expected)
    targets = [x, *a.parameters()]
    grad = torch.randn_like(actual)
    for u, v in zip(torch.autograd.grad(actual, targets, grad), torch.autograd.grad(expected, targets, grad)):
        torch.testing.assert_close(u, v, rtol=1e-4, atol=1e-5)


def test_embedded_colab_sources_match_checkout():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/FoViT-Imagenette.ipynb").read_text(encoding="utf8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            compile(src, "notebook", "exec")
            if src.startswith("#@title Write "):
                path = src.splitlines()[0].split("Write ")[1]
                assert repr((root / path).read_text(encoding="utf8")) in src


def test_holdout_keeps_class_balance_and_excludes_pilot():
    labels = torch.arange(10).repeat(28)
    original, new = split_indices(labels, 8, 20, 42)
    assert len(set(new)) == 200 and len(set(original)) == 80
    assert set(new).isdisjoint(original)
    assert labels[new].tolist() == [c for c in range(10) for _ in range(20)]
    assert original == split_indices(labels, 8, 10, 42)[0]
    with pytest.raises(ValueError):
        split_indices(labels, 8, 21, 42)


def test_bootstrap_samples_photos_within_class():
    counts = bootstrap_weights(30, 15).reshape(15, 10, 3)
    np.testing.assert_allclose(counts.sum(2), np.full((15, 10), .1))
    hits = dict(clean=np.arange(30) % 2, noise_3=np.ones(30, bool), blur_3=np.zeros(30, bool))
    photos = per_photo(summarize(hits), 30)
    np.testing.assert_array_equal(photos["clean"], hits["clean"]*100)
    np.testing.assert_equal(photos["degraded"], np.full(30, 50.))


def test_report_accounts_for_pairing_and_rejects_missing_arms():
    pack = dict(n=20, holdout_id="hold", pilot_id="val", train_id="train", torch="2",
                gpu="gpu", source="source", precision="fp32", rows=[],
                config=dict(seeds=[1], sizes=[64, 128], variants=["prior", "full"]))
    for size in (64, 128):
        for variant, mode in (("prior", "dense"), ("prior", "center"), ("prior", "adaptive"),
                              ("full", "dense")):
            hits = np.ones(20, bool) if variant == "prior" and size == 128 else np.zeros(20, bool)
            pack["rows"].append(dict(size=size, variant=variant, mode=mode, seed=1,
                                     **summarize({"clean": hits, "blur_3": hits})))
    report = analyze([pack], repeats=20)
    effect = next(x for x in report["effects"] if x["left"] == "prior" and x["right"] == "full"
                  and x["size"] == "interaction" and x["metric"] == "degraded")
    assert effect["delta_pp"] == 100
    np.testing.assert_allclose(effect["photo_ci95_pp"], [100, 100])
    with pytest.raises(ValueError):
        analyze([pack, pack])
    pack["rows"].pop()
    with pytest.raises(ValueError):
        analyze([pack])


def test_downsample_after_degradation_and_fuse_logits(monkeypatch):
    x = torch.randn(2, 3, 16, 16)
    def fake_predict(size, images, bs):
        torch.testing.assert_close(images, x if size == 16 else F.avg_pool2d(x, 2))
        return torch.tensor([[1., 0.], [0., 1.]]) if size == 16 else torch.tensor([[0., 2.], [0., 1.]])
    monkeypatch.setattr("scripts.imagenette_holdout.predict", fake_predict)
    scores = paired_views({8: 8, 16: 16}, {"clean": x, "blur_3": x}, torch.tensor([1, 1]), 2)
    assert scores["dense"]["clean"] == 50
    assert scores["fused"]["clean"] == scores["downsample"]["degraded"] == 100
