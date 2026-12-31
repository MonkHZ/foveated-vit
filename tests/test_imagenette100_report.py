import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.imagenette100 import LEVELS, SPEC, VARIANTS, source_hash, summarize
from scripts.imagenette100_report import load_reports, report


@pytest.mark.parametrize("issue", ["summary", "identity", "count", "extra", "none"])
def test_report_consistency(tmp_path, issue):
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as z:
        for seed in (1, 2):
            manifest = dict(seed=seed, spec=SPEC, code=str(seed) if issue == "identity" else "same",
                            train_id="train", val_id="val", precision="fp16")
            z.writestr(f"seed-{seed}/manifest.json", json.dumps(manifest))
            scores = {f"{c}_3": {v: 100 * (1770 + 5*i + seed) / 3925 for i, v in enumerate(VARIANTS)}
                      for c in LEVELS}
            scores["clean"] = {v: 100 * (2300 - i) / 3925 for i, v in enumerate(VARIANTS)}
            if issue == "count":
                scores["clean"]["full"] = 42.1
            r = dict(seed=seed, epoch=10, images=3925, levels=[3], scores=scores,
                     summary=summarize(scores, (3,)))
            if issue == "summary":
                r["summary"]["soft"]["degraded"] += 1
            if issue == "extra":
                r["scores"]["blur_5"] = scores["blur_3"]
            z.writestr(f"seed-{seed}/eval-010.json", json.dumps(r))
    if issue != "none":
        with pytest.raises(ValueError):
            load_reports(path, 10, (1, 2))
    else:
        md = report(load_reports(path, 10, (1, 2)))
        assert "Interim" in md and "6 conditions" in md
        assert "Trainable fixation vs Early periphery | -0.08 | +0.38" in md


def test_repeated_seed_cannot_count_as_three_runs(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        load_reports(tmp_path, seeds=(1, 1, 1))


def test_published_imagenette_results():
    folder = Path(__file__).resolve().parents[1] / "outputs" / "imagenette" / "full"
    manifest = json.loads((folder / "seed-1" / "manifest.json").read_bytes())
    assert source_hash() == manifest["code"]
    for epoch in (1, 10, 50):
        results = load_reports(folder, epoch, (1,))
        assert "Interim" in report(results)
    scores = results[0]["summary"]
    for key, expected in (("clean", 0.51), ("degraded", 1.15), ("contrast", 5.83),
                          ("blur", 3.16), ("noise", -2.04), ("occlusion", -0.92)):
        assert round(scores["delayed"][key] - scores["full"][key], 2) == expected
    counts = results[0]["window_counts"]
    assert len(counts) == 5
    assert all(len(block) == 25 and sum(block) == 3925 for block in counts)
