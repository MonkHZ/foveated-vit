import json

import pytest
import torch
from torch import nn

from scripts import build_imagenette100 as notebook
from scripts import imagenette100 as exp


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_training_schedule_and_initialization():
    assert exp.STEPS == 74 and (exp.STEPS - 1) * exp.BATCH + 125 == 9469
    assert exp.lr_at(5 * exp.STEPS) == pytest.approx(.001)
    assert exp.lr_at(100 * exp.STEPS - 1) == pytest.approx(.00001)
    baseline = exp.make_model("full", 3)
    for v in exp.VARIANTS:
        model = exp.make_model(v, 3)
        m = model.backbone if v == "fixation" else model
        assert tuple(i for i, b in enumerate(m.blocks) if not b.attn.periphery) == exp.LOCAL[v]
        assert all(b.attn.full == (v == "full") for b in m.blocks)
        for i, b in enumerate(m.blocks):
            assert (b.attn.falloff == "soft") == (v in ("soft", "delayed_soft") and i not in exp.LOCAL[v])
        for k, p in baseline.named_parameters():
            torch.testing.assert_close(p, m.get_parameter(k))


def test_learned_fixation_and_inference():
    m = exp.make_model("fixation", 1)
    x = torch.randn(3, 3, 128, 128)
    m(x).square().mean().backward()
    for p in m.policies:
        assert p.windows.shape == (25, 64)
        for param in [p.query.weight, p.key.weight]:
            assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    m.eval()
    with torch.inference_mode():
        dense, expected = m(x, dense_reference=True, return_choices=True)
        sparse, actual = m(x, return_choices=True)
    torch.testing.assert_close(dense, sparse, atol=2e-5, rtol=2e-5)
    assert torch.equal(actual, expected) and actual.shape == (3, 5)


def test_resume_and_identity_guard(tmp_path):
    path = tmp_path / "latest.pt"
    def make():
        m = nn.Linear(4, 10)
        return m, torch.optim.AdamW(m.parameters()), torch.amp.GradScaler("cuda", enabled=False)

    original = make()
    x, y = torch.randn(5, 4), torch.arange(5)
    exp.update(original, x, y, .001, torch.float32)
    exp.checkpoint({"full": original}, 5, [{"epoch": 5}], {"seed": 1}, path)
    restored = make()
    with pytest.raises(ValueError):
        exp.restore({"full": restored}, {"seed": 2}, path)
    assert exp.restore({"full": restored}, {"seed": 1}, path) == (5, [{"epoch": 5}])
    for arm in (original, restored):
        exp.update(arm, x, y, .001, torch.float32)
    torch.testing.assert_close(original[0].state_dict(), restored[0].state_dict(), rtol=0, atol=0)


def test_degraded_matches_pilot():
    x = torch.randint(256, (2, 3, 128, 128), dtype=torch.uint8)
    for name in exp.LEVELS:
        for level in exp.SEVERITIES:
            torch.testing.assert_close(exp.degraded(x, name, level, torch.device("cpu")),
                                       exp.corrupt(x.float()/255., name, level), atol=1e-5, rtol=1e-4)


def test_summary_and_mismatch_guards():
    scores = {f"{c}_{s}": {v: 50 + s + i for i, v in enumerate(exp.VARIANTS)}
              for c in exp.LEVELS for s in exp.SEVERITIES}
    with pytest.raises(ValueError):
        exp.summarize(scores, exp.SEVERITIES)
    scores["clean"] = {v: 80 - i for i, v in enumerate(exp.VARIANTS)}
    r = dict(seed=1, epoch=100, levels=exp.SEVERITIES, images=3925,
             summary=exp.summarize(scores, exp.SEVERITIES))
    for other in [r, dict(r, seed=2, epoch=10), dict(r, seed=2, levels=(3,))]:
        with pytest.raises(ValueError):
            exp.compare([r, other])
    row = exp.compare([r, dict(r, seed=2)])[-1]
    assert row["clean"] == 75 and row["degraded"] == 58
    assert row["clean_vs_full"] == -5 and row["degraded_vs_full"] == 5


def test_standalone_notebook(tmp_path, monkeypatch):
    raw = (notebook.ROOT / "notebooks" / notebook.NAME).read_text(encoding="utf8")
    assert json.loads(raw) == notebook.build()
    monkeypatch.chdir(tmp_path)
    for path in notebook.SOURCES:
        (tmp_path / path).parent.mkdir(exist_ok=True)
    for cell in json.loads(raw)["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            code = compile(src, cell["metadata"]["id"], "exec")
            if src.startswith("#@title Write"):
                exec(code, {"Path": type(tmp_path)})
    for path in notebook.SOURCES:
        assert (tmp_path / path).read_text(encoding="utf8") == (notebook.ROOT / path).read_text(encoding="utf8")
