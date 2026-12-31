"""Generate a self-contained Colab notebook from this checkout."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def cell(key, source, code=True):
    obj = dict(cell_type="code" if code else "markdown", metadata={"id": key},
               source=source.strip().splitlines(True))
    if code:
        obj.update(outputs=[], execution_count=None)
        if source.startswith("#@title Write "):
            obj["metadata"]["cellView"] = "form"
    return obj


def build():
    cells = [
        cell("intro", """
# FoViT • Does early peripheral context help more at higher resolution?
Run all cells on a Colab GPU. This notebook includes the project code and downloads
[Imagenette 160px](https://github.com/fastai/imagenette) through torchvision.
No Drive mount or Git credentials are needed. Training is from scratch.

The pilot uses 48 training and 20 validation images per class, five epochs and
three seeds. The same 128px crops are also area-downsampled to 64px. All models have
a convolutional stem, 4px patches, nine blocks and a global CLS query. Prior
uses peripheral keys in blocks 0–5. Delayed uses them in 3–8. Local never uses
them. Hard and soft use them throughout. Full is standard attention.

The final ZIP contains metrics and model weights. Epoch checkpoints live in the current runtime
under /content/fovit-scale/runs. Rerun with identical settings to resume there.
The session's files are temporary. The optional second validation uses another
100 photos per class and evaluates the same degraded inputs at two resolutions.
""", False),
        cell("setup", """
#@title Check GPU and create the project directory
import os, sys, json, torch
from pathlib import Path
assert torch.cuda.is_available(), "Choose Runtime > Change runtime type > T4 GPU and run again."
print(torch.cuda.get_device_name(), torch.__version__)
base = Path("/content/fovit-scale")
base.mkdir(exist_ok=True)
os.chdir(base)
sys.path.insert(0, str(base))
for package in ("fovit", "scripts"):
    Path(package).mkdir(exist_ok=True)
    Path(package, "__init__.py").touch()
""")]
    for path in ("fovit/__init__.py", "fovit/geometry.py", "fovit/attention.py",
                 "fovit/vit.py", "scripts/imagenette_scale.py", "scripts/imagenette_fixation.py",
                 "scripts/imagenette_holdout.py", "scripts/imagenette_report.py"):
        source = (ROOT / path).read_text(encoding="utf8")
        cells.append(cell(Path(path).stem, f"#@title Write {path}\nPath({path!r}).write_text("
                          + repr(source) + ", encoding='utf8')\n"))
    cells += [
        cell("settings", """
from scripts.imagenette_scale import Config, run
cfg = Config(seeds=(1, 2, 3))  # For the short pilot use Config(seeds=(1,))
check_holdout = False  # Adds a second evaluation on 1,000 previously unused photos.
# Example extended study. This will require substantially more GPU time.
# cfg = Config(seeds=(1,2,3), train_per_class=256, val_per_class=100, epochs=30,
#              severities=(1,2,3,4,5))
print(cfg)
"""),
        cell("training", """
result = run(cfg)
"""),
        cell("readout", """
## Validation results
Clean and degraded are top-1 percentages. Degraded is the equal mean over six
synthetic corruptions and the selected severities. A positive interaction means
that prior's advantage over the comparison increased from 64px to 128px.
Read these differences alongside the actual scores. A smaller deficit also gives
a positive interaction. This small screening run does not establish a winner.
""", False),
        cell("results", """
import pandas as pd
payload = json.loads(result.read_text())
scores = pd.DataFrame(payload["rows"]).set_index(["size", "variant", "seed"])
print(scores.drop(columns=["name", "losses"]).round(2).to_string())
print("Change in prior minus control at larger resolution, percentage points")
print(pd.DataFrame(payload["interactions"]).round(2).to_string(index=False))
"""),
        cell("fixation-notes", """
## Inference speed and fixation
Use the same early-periphery weights for all four paths. CLS-only skips patch
outputs of the final block. Fixed and adaptive windows update one quarter of patches
in blocks 3–7 and just CLS in block 8. Every patch remains available as a key and
value. Adaptive follows the strongest previous CLS attention, averaged over heads.
The timing includes input normalization and argmax on GPU, batch size 16.
""", False),
        cell("fixation", """
from scripts.imagenette_fixation import benchmark
fix_result = benchmark(result)
"""),
        cell("holdout", """
from scripts.imagenette_holdout import evaluate
from scripts.imagenette_report import analyze
weight_file = result.parent / 'fovit-imagenette-weights.pt'
weights = {r['name']: torch.load(result.parent / (r['name']+'.pt'), map_location='cpu',
           weights_only=True)['model'] for r in payload['rows']}
torch.save(dict(models=weights, config=payload['config'], source=payload['source']), weight_file)
export = [result, fix_result, weight_file]
if check_holdout:
    for pairs, label in [(False, 'native'), (True, 'pairs')]:
        path = result.parent / f'{label}.json'
        evaluate(weight_file, result, path, pairs=pairs)
        report = analyze([json.loads(path.read_text())], pairs=pairs)
        dest = result.parent / f'{label}-summary.json'
        dest.write_text(json.dumps(report, indent=2))
        export.extend([path, dest])
        print(pd.DataFrame([dict(size=r['size'], model=r['model'], **r['mean'])
                            for r in report['rows']]).round(2).to_string(index=False))
"""),
        cell("export", """
import zipfile
from google.colab import files
with zipfile.ZipFile('fovit-imagenette.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in export:
        z.write(f, f.name)
files.download('fovit-imagenette.zip')
""")]
    return dict(nbformat=4, nbformat_minor=0, cells=cells, metadata={
        "accelerator": "GPU", "colab": {"gpuType": "T4", "name": "FoViT-Imagenette.ipynb"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"}})


if __name__ == "__main__":
    path = ROOT / "notebooks" / "FoViT-Imagenette.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf8")
