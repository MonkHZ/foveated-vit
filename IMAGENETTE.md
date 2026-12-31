# Imagenette pilot at 64 × 64 and 128 × 128

For results on all 9,469 training images and the trainable fixation model, see
the [full Imagenette study](IMAGENETTE100.md).

**Resizing the degraded input produced the largest gain in this pilot.**
These five-epoch runs used 480 training images and three seeds. The main
comparisons use a separate set of 1,000 validation photos. Results from
the initial 200-photo screening appear at the end for comparison.

## What the measurements support

1. **Early context helped more relative to local-only attention at 128px.**
   On degraded images the early-minus-local gap went from −0.52 points at
   64px to +0.32 at 128px. The change was +0.84 points, with a paired 95%
   photo interval of +0.03 to +1.62. All three seed changes were positive
   (+0.52, +1.55, +0.45). Clean accuracy showed little change in that gap.
   The smaller absolute score at 128px means this is a relative benefit.
2. **Delayed periphery had the highest native 128px mean.** It reached
   29.00% clean and 26.64% degraded, versus 28.47% and 26.14% for full
   attention. The degraded difference was +0.51 points [−0.08, +1.10].
   It was concentrated in seed 2. Early periphery gained +0.19 points
   [−0.21, +0.56] over full attention. Neither comparison establishes a
   reliable native-resolution win. Low contrast was the weakest condition.
3. **Soft falloff had the best two-resolution mean among the four methods
   checked.** Starting from the same degraded 128px photo, the 64px soft
   model alone reached 28.51% versus 26.06% with the 128px soft model.
   This +2.44-point difference [+1.54, +3.36] includes both input resizing
   and changing which trained model is used. Full attention also gained
   +2.10 points from the same change. Averaging soft logits gave 31.90%
   clean and 28.75% degraded, +0.41 points [+0.03, +0.79] over two-view
   full attention. Its extra +0.24 over the 64px soft pass alone had an
   interval of −0.35 to +0.83. Start with the cheaper single pass.
4. **A fixed window matched adaptive fixation.** At 128px the T4 processed
   227 images/s with fixed-center updates and 226 with attention-guided updates.
   Both beat the 138 images/s dense early-periphery model and 191 images/s
   full baseline. Adaptive lost 0.30 points clean and 0.09 degraded versus dense
   early periphery. Its degraded difference from a fixed window was −0.02
   [−0.12, +0.07]. The T4 speed advantage disappeared at 64px. On the RTX 5070,
   graph replay helped all methods and full attention remained fastest.

Differences use unrounded scores. The intervals are exploratory and hold training
seeds fixed. A stronger test would train longer on more images, include the
five-effective-block early control, keep pyramid depth fixed in a second comparison
and evaluate learned fixation against the equal-cost fixed square.

## Accuracy on 1,000 additional photos

Top-1 percentages are means across training seeds. These 100 images per class
exclude the pilot's 20 per class. We verified the original file-order digest
and kept all views of a photograph paired. The second evaluation used the
exported weights on an RTX 5070, with the same bfloat16 autocast as on Colab.
It is an exploratory validation check. The training set and schedule stayed fixed.

| Attention | 64 clean | 64 degraded | 128 clean | 128 degraded |
| --- | ---: | ---: | ---: | ---: |
| Full attention | 31.07 | 27.31 | 28.47 | 26.14 |
| Early periphery | 30.97 | 27.32 | 28.83 | 26.33 |
| Delayed periphery | 30.90 | 27.22 | 29.00 | 26.64 |
| Soft falloff | 31.50 | 27.49 | 28.67 | 26.06 |
| Local only | 30.50 | 27.84 | 28.43 | 26.01 |
| Hard rings | 31.50 | 27.34 | 28.70 | 26.34 |
| Early + fixed center | 30.80 | 27.47 | 28.63 | 26.26 |
| Early + adaptive | 30.87 | 27.35 | 28.53 | 26.24 |

### Does early periphery benefit more at higher resolution?

Each cell gives a difference in percentage points and its paired 95% interval.
The change subtracts the 64px difference from the 128px difference. Positive
values mean the relative result improved with resolution. Local only is the
most direct control for the added peripheral keys.

| Early minus | 64 clean | 128 clean | Change, clean | 64 degraded | 128 degraded | Change, degraded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full attention | -0.10 [-0.80, +0.63] | +0.37 [-0.40, +1.13] | +0.47 [-0.67, +1.57] | +0.01 [-0.35, +0.38] | +0.19 [-0.21, +0.56] | +0.18 [-0.39, +0.74] |
| Local only | +0.47 [-0.53, +1.47] | +0.40 [-0.73, +1.53] | -0.07 [-1.53, +1.37] | -0.52 [-1.05, +0.03] | +0.32 [-0.39, +1.04] | +0.84 [+0.03, +1.62] |
| Delayed periphery | +0.07 [-0.80, +0.93] | -0.17 [-1.23, +0.83] | -0.23 [-1.63, +1.13] | +0.10 [-0.34, +0.54] | -0.32 [-0.89, +0.26] | -0.42 [-1.16, +0.31] |
| Soft falloff | -0.53 [-1.27, +0.17] | +0.17 [-0.60, +0.97] | +0.70 [-0.33, +1.77] | -0.18 [-0.51, +0.16] | +0.27 [-0.12, +0.67] | +0.44 [-0.09, +0.98] |
| Hard rings | -0.53 [-1.27, +0.23] | +0.13 [-0.77, +1.00] | +0.67 [-0.47, +1.77] | -0.03 [-0.40, +0.36] | -0.02 [-0.47, +0.43] | +0.01 [-0.56, +0.57] |

### Changes across training seeds

Each entry shows clean / degraded accuracy. These are individual models with
different initializations and training orders. Each seed uses the same photos.

| Attention at 128px | Seed 1 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: |
| Full attention | 30.70 / 28.03 | 27.20 / 25.73 | 27.50 / 24.65 |
| Early periphery | 30.80 / 27.92 | 27.30 / 26.32 | 28.40 / 24.75 |
| Delayed periphery | 29.10 / 27.35 | 30.30 / 28.15 | 27.60 / 24.43 |
| Soft falloff | 30.00 / 27.22 | 28.00 / 26.00 | 28.00 / 24.97 |
| Local only | 29.50 / 27.10 | 28.40 / 26.60 | 27.40 / 24.33 |
| Hard rings | 29.70 / 27.63 | 28.70 / 26.92 | 27.70 / 24.48 |
| Early + fixed center | 30.40 / 27.88 | 27.70 / 26.32 | 27.80 / 24.58 |
| Early + adaptive | 29.90 / 27.87 | 27.70 / 26.30 | 28.00 / 24.55 |

### Degraded images

The degraded score averages six synthetic corruptions at severity 3. Gaussian
noise has standard deviation 0.08 on a 0–1 scale, blur sigma is 0.7 × width / 32,
contrast retains 40% of deviations from the image mean, JPEG uses quality 58,
pixelation downsamples to 85% then upsamples by nearest neighbor, and a gray
occluder covers a square with side 37.5% of the width. Each model sees the same
corrupted photos. The following scores are absolute top-1 percentages.

#### 128×128

| Attention | Noise | Blur | Contrast | JPEG | Pixelation | Occlusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full attention | 26.57 | 24.03 | 21.90 | 28.20 | 27.77 | 28.37 |
| Early periphery | 26.53 | 23.93 | 22.73 | 28.83 | 28.17 | 27.77 |
| Delayed periphery | 26.83 | 24.10 | 22.73 | 28.97 | 28.83 | 28.40 |
| Soft falloff | 25.67 | 24.03 | 21.77 | 28.53 | 28.17 | 28.20 |
| Local only | 25.70 | 23.63 | 22.67 | 28.27 | 28.37 | 27.43 |
| Hard rings | 26.90 | 23.73 | 22.10 | 28.80 | 28.47 | 28.07 |
| Early + fixed center | 26.97 | 23.87 | 22.43 | 28.50 | 28.37 | 27.43 |
| Early + adaptive | 26.87 | 23.87 | 22.40 | 28.47 | 28.43 | 27.40 |

#### 64×64

| Attention | Noise | Blur | Contrast | JPEG | Pixelation | Occlusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full attention | 26.20 | 24.40 | 22.90 | 30.87 | 29.70 | 29.80 |
| Early periphery | 25.97 | 25.23 | 22.97 | 31.13 | 29.50 | 29.10 |
| Delayed periphery | 26.40 | 23.93 | 23.83 | 30.73 | 29.13 | 29.27 |
| Soft falloff | 26.10 | 24.97 | 22.60 | 31.37 | 29.73 | 30.20 |
| Local only | 27.10 | 24.93 | 24.53 | 30.40 | 29.93 | 30.13 |
| Hard rings | 26.47 | 24.20 | 23.40 | 30.90 | 29.57 | 29.53 |
| Early + fixed center | 26.47 | 25.17 | 23.57 | 30.77 | 29.70 | 29.13 |
| Early + adaptive | 26.27 | 25.17 | 23.47 | 30.70 | 29.47 | 29.03 |

## One degraded input, two resolutions

The native table generates each corruption after resizing. This follow-up
instead degrades the 128px input once and downsamples the observation to 64px.
Downsample uses only the 64px model. Average uses equal-weight pre-softmax
logits from both models and costs two forward passes. For all models and seeds,
the 128px correctness bits matched the native table in this repeat.

| Attention | 128 clean | 128 degraded | Downsample clean | Downsample degraded | Average clean | Average degraded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full attention | 28.47 | 26.14 | 31.07 | 28.24 | 30.93 | 28.34 |
| Early periphery | 28.83 | 26.33 | 30.97 | 28.18 | 31.80 | 28.56 |
| Delayed periphery | 29.00 | 26.64 | 30.90 | 28.02 | 30.60 | 28.15 |
| Soft falloff | 28.67 | 26.06 | 31.50 | 28.51 | 31.90 | 28.75 |

### Degrade first, then downsample

| Attention | Noise | Blur | Contrast | JPEG | Pixelation | Occlusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full attention | 30.43 | 24.47 | 22.90 | 31.03 | 30.67 | 29.93 |
| Early periphery | 29.93 | 25.23 | 22.97 | 30.97 | 30.70 | 29.27 |
| Delayed periphery | 29.97 | 24.03 | 23.83 | 30.93 | 30.10 | 29.23 |
| Soft falloff | 30.20 | 24.97 | 22.60 | 31.63 | 31.43 | 30.20 |

## Fixation and speed

All fixation methods reuse the early-periphery weights. The CLS-only control
skips patch outputs in the last block. The other two methods also restrict
query projections, attention outputs and MLP updates to one quarter of the
patches in blocks 3–7. Inactive patches retain their residuals and remain
available as keys and values. The fixed square is centered. The adaptive square
follows the patch with the highest previous CLS attention averaged across heads.
The network never trained with skipped updates.

### Colab Tesla T4

Images per second, batch 16, bfloat16 autocast. Each seed uses the median of
ten synchronized batches after two warmups. The table averages the seed rates
before taking ratios. The early reference is the dense rerun in the fixation
benchmark. The other attention variants use their post-training measurements.
The rates include GPU normalization and argmax and exclude image loading.

| Path | 64 img/s | 128 img/s | 128 vs. early | 128 vs. full |
| --- | ---: | ---: | ---: | ---: |
| Full attention | 1096 | 191 | 1.39× | 1.00× |
| Early periphery | 1137 | 138 | 1.00× | 0.72× |
| Early + final CLS only | 1159 | 149 | 1.08× | 0.78× |
| Early + fixed center | 827 | 227 | 1.65× | 1.19× |
| Early + adaptive | 908 | 226 | 1.64× | 1.18× |
| Delayed periphery | 911 | 138 | 1.00× | 0.72× |
| Soft falloff | 763 | 115 | 0.83× | 0.60× |
| Local only | 1171 | 170 | 1.23× | 0.89× |
| Hard rings | 967 | 126 | 0.91× | 0.66× |

### RTX 5070

Separate benchmark of seed 1 at batch 16, bfloat16 autocast. Each entry is
the median throughput over seven randomized rounds of eight batches. Graph
replay includes the GPU input copy. Capture and transfer from host memory
are excluded. Eager and replayed logits were checked on two input batches.

| Path | 64 eager | 64 graph | 128 eager | 128 graph |
| --- | ---: | ---: | ---: | ---: |
| Full attention | 3349 | 10218 | 2148 | 2590 |
| Early periphery | 2721 | 8786 | 1727 | 2039 |
| Early + final CLS only | 2726 | 9153 | 1808 | 2171 |
| Early + fixed center | 1980 | 8961 | 1716 | 2349 |
| Early + adaptive | 1872 | 8757 | 1687 | 2305 |

## Original 200-photo pilot

These scores were inspected before the additional split. They are shown
separately to make sampling variation visible.

| Attention | 64 clean | 64 degraded | 128 clean | 128 degraded |
| --- | ---: | ---: | ---: | ---: |
| Full attention | 33.17 | 28.69 | 30.50 | 27.50 |
| Early periphery | 32.83 | 28.72 | 31.33 | 27.69 |
| Delayed periphery | 32.17 | 28.03 | 32.17 | 28.33 |
| Soft falloff | 32.67 | 28.44 | 30.00 | 26.22 |
| Local only | 34.00 | 29.83 | 31.50 | 28.17 |
| Hard rings | 32.17 | 28.50 | 30.83 | 26.89 |
| Early + fixed center | 32.33 | 28.64 | 30.33 | 27.69 |
| Early + adaptive | 32.50 | 28.53 | 30.50 | 27.61 |

## Experiment design

All 36 models trained from scratch in Google Colab on one Tesla T4. Each used the
same 480 [Imagenette](https://github.com/fastai/imagenette) training photos, with
48 per class. For each of three initializations, the training order, crop offsets
and flips were paired across resolutions and conditions. Both inputs used the same
128px crop of the 160px dataset. Area downsampling produced the smaller image.

Each network uses a convolutional stem, 4×4 patches, width 64, nine blocks, two heads,
MLP ratio 2, global CLS attention and 2D RoPE. The 16×16 and 32×32 patch grids
have four and five pyramid levels, respectively. Radii are 2, 4, 8 patches at
64px and 2, 4, 8, 16 at 128px. Image detail, token count, relative fovea size and
pyramid depth therefore change together. These conditions cannot isolate the
effect of resolution alone.

| Condition | What patch queries see, with blocks numbered 0–8 |
|---|---|
| Full | All patch tokens, unpooled |
| Early (prior) | Local plus pooled peripheral keys in 0–5, local only in 6–8 |
| Delayed | Local only in 0–2, local plus peripheral keys in 3–8 |
| Soft | Learned continuous distance weighting over all pyramid levels |
| Local | Only the full-resolution region of the quadtree |
| Hard | Full-resolution region and discrete pooled rings throughout |

The schedules refer to patch queries. CLS can read every patch in all conditions.
The final block uses its input patch states to compute CLS, so changes to its patch
outputs cannot change the classifier. This gives early six effective peripheral
blocks and delayed five. The optional `prior5` variant matches that count.

All runs used five epochs, batch size 16, AdamW with weight decay 0.05, peak
learning rate 0.001, a 10% warmup followed by cosine decay, label smoothing 0.1 and
drop path 0.05. The last checkpoint was used throughout. The short schedule and
small training set limit conclusions about trained-to-convergence models.

## How to reproduce

The [pilot logs](outputs/imagenette/) include paired predictions on the
additional photos. To recalculate both comparisons without training, run
these commands at the repository root with NumPy installed.

```bash
python -m scripts.imagenette_report outputs/imagenette/imagenette-holdout-s1.json outputs/imagenette/imagenette-holdout-s2.json outputs/imagenette/imagenette-holdout-s3.json --out native-summary.json
python -m scripts.imagenette_report --pairs outputs/imagenette/imagenette-pairs-s1.json outputs/imagenette/imagenette-pairs-s2.json outputs/imagenette/imagenette-pairs-s3.json --out pairs-summary.json
```

To repeat the pilot from scratch or evaluate saved weights, use the following procedure.

1. Upload `notebooks/FoViT-Imagenette.ipynb` to a Google Colab GPU runtime.
   All model and evaluation sources are included. Select `check_holdout = True`
   to include the 1,000-image checks. Run all cells. A single ZIP contains weights
   and logs. The original three seed runs used separate archives and the local
   RTX 5070 for holdout inference. Numerical and speed results may vary by GPU.
2. To evaluate exported weights without training, extract the notebook ZIP
   into `runs/imagenette/` and run the following from the repository root.
   The commands use CUDA, PyTorch, NumPy and torchvision with Imagenette support.

```bash
python -m scripts.imagenette_holdout --weights runs/imagenette/fovit-imagenette-weights.pt --pilot runs/imagenette/fovit-imagenette.json --out runs/imagenette/native.json
python -m scripts.imagenette_holdout --pairs --weights runs/imagenette/fovit-imagenette-weights.pt --pilot runs/imagenette/fovit-imagenette.json --out runs/imagenette/pairs.json
python -m scripts.imagenette_report runs/imagenette/native.json --out runs/imagenette/native-summary.json
python -m scripts.imagenette_report --pairs runs/imagenette/pairs.json --out runs/imagenette/pairs-summary.json
python -m scripts.bench_imagenette --weights runs/imagenette/fovit-imagenette-weights.pt --out runs/imagenette/speed.json
python scripts/build_imagenette_colab.py
python -m pytest tests -q
```

For per-seed exports, use one directory per seed. The report command accepts
multiple JSON inputs before `--out`. It checks splits, source, precision and
model coverage. The report resamples photos within class 5,000 times, preserving
paired predictions across model, resolution, seed and corruption. The 95% intervals
reflect photo sampling with the trained seeds held fixed. They do not account for
training-set uncertainty or multiple comparisons.
