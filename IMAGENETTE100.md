# FoViT on full Imagenette at 128 × 128

**Interim results, seed 1.** The latest matched clean and degraded evaluation
is at epoch 50. The [training history](outputs/imagenette/full/seed-1/history.json)
ends at the epoch 55 checkpoint. The 100-epoch comparison across three seeds
and five severities remains open.

## Results

Top-1 accuracy is measured on 3,925 validation images. Each image receives
all six corruptions at severity 3. Degraded accuracy is the arithmetic mean
of those six scores. Differences from full attention and the drop from clean
to degraded accuracy are in percentage points, calculated before rounding.

| Model | Clean | Δ clean | Degraded | Δ degraded | Drop |
|---|---:|---:|---:|---:|---:|
| Full attention | 81.30% | 0.00 | 66.03% | 0.00 | 15.27 |
| **Delayed periphery** | **81.81%** | **+0.51** | **67.18%** | **+1.15** | **14.63** |
| Early periphery | 81.07% | -0.23 | 64.77% | -1.26 | 16.30 |
| Soft falloff | 80.05% | -1.25 | 65.16% | -0.86 | 14.89 |
| Delayed + soft | 80.61% | -0.69 | 64.25% | -1.77 | 16.36 |
| Trainable fixation | 80.87% | -0.43 | 64.79% | -1.24 | 16.08 |

### Which degradations benefit?

Delayed periphery gained **5.83 points on low contrast** and **3.16 on blur**.
It lost 2.04 points on Gaussian noise and 0.92 on occlusion. Its 1.15-point
average advantage includes a 0.51-point advantage on clean images. The
remaining 0.64 points reflect a smaller drop under degradation.

| Top-1 accuracy (%) | Noise | Blur | Low contrast | JPEG | Pixelation | Occlusion |
|---|---:|---:|---:|---:|---:|---:|
| Full attention | 65.91 | 33.68 | 60.66 | 80.56 | 80.97 | 74.37 |
| Delayed periphery | 63.87 | 36.84 | 66.50 | 80.89 | 81.50 | 73.45 |
| Early periphery | 60.56 | 35.29 | 60.18 | 80.23 | 79.41 | 72.94 |
| Soft falloff | 62.06 | 35.29 | 62.60 | 78.75 | 79.64 | 72.64 |
| Delayed + soft | 60.84 | 34.96 | 58.04 | 79.36 | 79.11 | 73.20 |
| Trainable fixation | 57.73 | 35.21 | 60.89 | 79.57 | 81.15 | 74.17 |

The [custom corruptions](scripts/imagenette_scale.py) use Gaussian noise
with standard deviation 0.08 on a 0–1 scale, Gaussian blur with sigma 2.8 pixels,
40% contrast, JPEG quality 58, downsampling to 85% of the image width followed
by nearest-neighbor upsampling, and a gray 48 × 48 square at a random location.
All models see the same corrupted images.

### How the ranking changed

Each pair gives clean / degraded accuracy in percent. Epoch 25 measured only
clean accuracy. The combined model ranked first on degraded images at epoch 10
and last at epoch 50. Comparing the same epoch across models avoids selecting
a different checkpoint for each variant.

| Model | [Epoch 1](outputs/imagenette/full/seed-1/eval-001.json) | [Epoch 10](outputs/imagenette/full/seed-1/eval-010.json) | [Epoch 25 clean](outputs/imagenette/full/seed-1/clean-25.json) | [Epoch 50](outputs/imagenette/full/seed-1/eval-050.json) |
|---|---:|---:|---:|---:|
| Full attention | 37.35 / 29.05 | 69.38 / 55.63 | 75.69 | 81.30 / 66.03 |
| Delayed periphery | 37.07 / 28.48 | 69.07 / 56.64 | 74.29 | 81.81 / 67.18 |
| Early periphery | 37.48 / 29.32 | 68.61 / 55.89 | 76.15 | 81.07 / 64.77 |
| Soft falloff | 37.91 / 29.30 | 70.83 / 56.53 | 74.45 | 80.05 / 65.16 |
| Delayed + soft | 38.57 / 29.49 | 72.41 / 57.77 | 77.27 | 80.61 / 64.25 |
| Trainable fixation | 38.22 / 29.33 | 69.53 / 55.22 | 76.03 | 80.87 / 64.79 |

## Reproduce the comparison

From the repository root, install the [dependencies](requirements.txt) and
run the following command. It reads the [published metrics](outputs/imagenette/full/seed-1/),
checks the conditions and image counts, then recalculates the tables.
No GPU, Drive access or dataset download is needed.

```bash
python -m scripts.imagenette100_report outputs/imagenette/full --seeds 1 --epoch 50
```

Use `--epoch 1` or `--epoch 10` for earlier checks. The command also accepts a
metrics ZIP from Colab. To summarize a complete three-seed study at epoch 100,
run `python -m scripts.imagenette100_report FoViT-Imagenette-100-metrics.zip`.

## Train or resume

**[Open the full study in Colab](https://colab.research.google.com/github/MonkHZ/foveated-vit/blob/main/notebooks/FoViT-Imagenette-128-100ep.ipynb)**

Open [the standalone notebook](notebooks/FoViT-Imagenette-128-100ep.ipynb)
in a GPU Colab runtime, run all cells and authorize the Drive mount.
Only one runtime should write to the experiment directory at a time.
Use the same notebook and Drive account after a disconnect. Run all cells again
to resume. The notebook embeds the source and downloads Imagenette to the runtime.
Rebuild it from the repository root with `python scripts/build_imagenette100.py`.
Use a new experiment directory if you change the training source.

## Study design

For each of seeds 1, 2 and 3, train all six models from scratch for 100 epochs.
Each receives the same shuffled, augmented batches of all 9,469 training images
from Imagenette2-160. The last batch has 125 examples. Validation uses the full
3,925-image split. There is no model selection on validation accuracy.
All models share the same convolutional stem, 8-pixel patch stride, 16 × 16 grid,
192 channels, 3 heads, 9 blocks and a global classification token. Compare within
this experiment because the pilot used smaller networks and a 4-pixel stride.

The [training script](scripts/imagenette100.py) uses a batch size of 128,
AdamW with weight decay 0.05 and a five-epoch warmup to 0.001 followed by
cosine decay. Models share crops, flips, color jitter and mixup. Mixup stops
for the last ten epochs. The [manifest](outputs/imagenette/full/seed-1/manifest.json)
records the code and split digests. The recorded run used FP16 on a Tesla T4.

| Name | Peripheral context for patch queries, counting blocks from 1 |
|---|---|
| full | All tokens at full resolution throughout |
| delayed | Local in blocks 1–3, foveated in 4–9 |
| prior | Foveated in blocks 1–6, local in 7–9 |
| soft | Learned soft distance falloff throughout |
| delayed_soft | Local in blocks 1–3, soft falloff in 4–9 |
| fixation | Prior schedule with learned patch selection in blocks 4–8 |

The classifier uses the final classification token. Since the last block
updates it and the patches in parallel, the final patch updates cannot
affect its prediction. That leaves six effective peripheral blocks for early
periphery and five for delayed. A follow-up should compare blocks 1–5
against 4–8 and include a model that switches from local to full attention.

### Trainable fixation

Each of five fixation policies scores 25 overlapping windows using the previous
classification token and patch features. It selects one 8 × 8 window per image.
Classification gradients pass through a soft approximation to the hard choice.
The first 80 epochs use Gumbel noise. The final 20 and all validation passes
use deterministic choices. Training computes dense residuals and masks them.
Inference computes just the selected patch queries and the global token,
then updates only the global token in the final block. Timing requires its own
benchmark. Fewer patch queries alone do not establish a wall-clock speedup.

On the clean validation set, each [policy](fovit/learned_fixation.py) selected
all 25 windows across images. Each policy's most common window accounted for
9.0% to 12.4% of its choices. Four favored the bottom-right window. The
histograms show variation across images but cannot establish object localization.
Relative to the early-periphery backbone, trainable fixation scored 0.20 points
lower on clean images and 0.02 higher on degraded images. A fixed-window
control with the same update budget is still needed. The [pilot](IMAGENETTE.md)
tested a different, inference-only policy.

## Reading results

The output folder is `MyDrive/FoViT-Imagenette-128-100ep-v1`.
Each `seed-*` directory holds a manifest, latest checkpoint and loss history.
Checkpoints after epoch 1 and every fifth epoch include all six models,
optimizer states and mixed-precision scalers. Interruptions can cost up to
five epochs. Once a checkpoint is saved, an interrupted corruption sweep
can reuse completed conditions. The notebook checks code and split identities
before restoring. GPU kernels can still introduce small numerical differences.

Read clean top-1 and degraded top-1 separately. In `eval-100.json`, degraded
is the unweighted mean of 30 top-1 scores over Gaussian noise, Gaussian blur,
contrast reduction, JPEG compression, pixelation and square occlusion at five
severities each. The clean score is excluded. Epochs 1, 10 and 50 use severity 3
only for interim checks. Epochs 25 and 75 have clean checks only.

`comparison.json` aggregates completed seeds. Check its seed list before
reporting results. Columns ending in `_sd` give sample standard deviations
across seeds. Columns ending in `_vs_full` give percentage-point differences
from full attention, with positive values favoring the variant. The notebook
exports the final CSV and JSON logs in `FoViT-Imagenette-100-metrics.zip`.
The archive excludes model weights.
