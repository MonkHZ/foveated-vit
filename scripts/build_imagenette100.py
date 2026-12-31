"""Build the standalone Colab notebook. Training code is embedded as plain text."""
from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]
NAME = "FoViT-Imagenette-128-100ep.ipynb"
SOURCES = (
    "fovit/__init__.py","fovit/geometry.py","fovit/attention.py","fovit/vit.py",
    "scripts/imagenette_scale.py","scripts/imagenette_fixation.py",
    "fovit/learned_fixation.py","scripts/imagenette100.py",
)


def cell(key, text, code=True, hide=False):
    metadata = dict(id=key)
    if hide:
        metadata["cellView"] = "form"
    r = dict(cell_type="code" if code else "markdown", metadata=metadata,
             source=text.strip().splitlines(True))
    if code:
        r.update(outputs=[], execution_count=None)
    return r


def build():
    cells = [
        cell("title", """
# FoViT • Imagenette at 128 × 128
**100 epochs per model · six variants · three seeds · all 9,469 training photos**

Run all cells on a GPU and approve the Drive prompt for checkpoints.
If Colab stops, reconnect and run all again. Use just one runtime at a time.
Each seed resumes at the latest complete checkpoint in
`MyDrive/FoViT-Imagenette-128-100ep-v1`. The external dataset is public
[Imagenette](https://github.com/fastai/imagenette). Model sources are included.

All six networks use the same crops and labels in each step. Width 192, depth 9,
three heads, a convolutional stem and 8px patches give a 16 × 16 grid.
Full attention is the reference. Delayed enables peripheral keys in blocks 3–8,
early in 0–5, soft learns distance weights, and delayed soft combines both.
Fixation learns five choices on the early backbone. Each choice updates one
8 × 8 window in the next block. The final classification query stays global.
""", False),
        cell("setup", """
import sys, os, torch, json
from pathlib import Path
from google.colab import drive
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU in Runtime > Change runtime type and rerun.")
print("GPU", torch.cuda.get_device_name(), torch.__version__, flush=True)
drive.mount("/content/drive")
out = Path("/content/drive/MyDrive/FoViT-Imagenette-128-100ep-v1")
out.mkdir(exist_ok=True)
base = Path("/content/fovit-imagenette100")
base.mkdir(exist_ok=True)
os.chdir(base)
sys.path.insert(0, str(base))
for pkg in ("fovit", "scripts"):
    Path(pkg).mkdir(exist_ok=True)
    Path(pkg, "__init__.py").touch()
print("Checkpoint folder", out)
""")]
    for path in SOURCES:
        src = (ROOT / path).read_text(encoding="utf8")
        cells.append(cell(Path(path).stem, f"#@title Write {path}\n_ = Path({path!r}).write_text("
                          + repr(src) + ", encoding='utf8')", hide=True))
    cells += [
        cell("training-notes", """
## Training and validation
Checkpoints store all six models, optimizers, gradient scalers and losses.
The first epoch and every fifth epoch are saved. Epochs 1, 10 and 50
include an interim severity-3 check on all 3,925 validation images.
The final evaluation computes all 30 corruption conditions. It averages
top-1 accuracy equally across noise, blur, contrast, JPEG, pixelation and
occlusion at five severities. Interim and final metrics are reported separately.
""", False),
        cell("train", """
from scripts.imagenette100 import run
final = run(out, seeds=(1, 2, 3), root="/content/data-fovit100")
"""),
        cell("results", """
import pandas as pd
import zipfile
from google.colab import files
df = pd.DataFrame(final).set_index("variant")
display(df.round(3))
df.to_csv(out / "comparison.csv")
with zipfile.ZipFile("FoViT-Imagenette-100-metrics.zip","w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob("*.json")) + [out / "comparison.csv"]:
        z.write(p, p.relative_to(out))
files.download("FoViT-Imagenette-100-metrics.zip")
""")]
    return dict(nbformat=4,nbformat_minor=0,cells=cells, metadata=dict(
        accelerator="GPU",colab=dict(gpuType="T4",name=NAME),
        kernelspec=dict(name="python3",display_name="Python 3")))


if __name__ == "__main__":
    target = ROOT / "notebooks" / NAME
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n", encoding="utf8")
