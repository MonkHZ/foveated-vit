# FoViT · Foveated attention for degraded images

[Research summary](SUMMARY.md) · [One-page PDF](docs/FoViT-research-brief.pdf) · [Imagenette study](IMAGENETTE100.md) · [Open in Colab](https://colab.research.google.com/github/MonkHZ/foveated-vit/blob/main/notebooks/FoViT-Imagenette-128-100ep.ipynb)

**When should a vision transformer use peripheral context?** FoViT gives
each patch a detailed view of its neighborhood and a coarser view of distant
regions. We test whether starting with local detail and adding peripheral
context later helps recognize images under blur, noise and other degradations.
The classification token sees the full image throughout.

## Imagenette at 128 × 128

**Interim results at epoch 50 of 100, seed 1.** All six models trained on
the full 9,469-image training split. Degraded accuracy is mean top-1 accuracy
on the same 3,925 validation images under six corruptions at severity 3 of 5.
Deltas are percentage points relative to full attention. Drop is the loss
from clean to degraded accuracy in points. Differences use unrounded scores.

| Model | Clean | Δ clean | Degraded | Δ degraded | Drop |
|---|---:|---:|---:|---:|---:|
| Full attention | 81.30% | 0.00 | 66.03% | 0.00 | 15.27 |
| **Delayed periphery** | **81.81%** | **+0.51** | **67.18%** | **+1.15** | **14.63** |
| Early periphery | 81.07% | -0.23 | 64.77% | -1.26 | 16.30 |
| Soft falloff | 80.05% | -1.25 | 65.16% | -0.86 | 14.89 |
| Delayed + soft | 80.61% | -0.69 | 64.25% | -1.77 | 16.36 |
| Trainable fixation | 80.87% | -0.43 | 64.79% | -1.24 | 16.08 |

**Delayed periphery** keeps patch attention local for three blocks, then
adds pooled context for the remaining six. Its 1.15-point advantage on
degraded images includes a 0.51-point clean advantage and a 0.64-point
smaller drop. The largest gains came from low contrast (+5.83) and blur
(+3.16). It lost ground on Gaussian noise (−2.04) and occlusion (−0.92).

The [training history](outputs/imagenette/full/seed-1/history.json) ends at
epoch 55. The [last matched evaluation](outputs/imagenette/full/seed-1/eval-050.json)
is at epoch 50. The planned 100-epoch comparison across three seeds and five
severities is incomplete. See the [per-corruption scores and earlier epochs](IMAGENETTE100.md#results)
for how the rankings changed.

### Reproduce the table

With Python 3.10 or newer, run these commands from the repository root.
The report checks the saved scores and recalculates the comparisons on CPU.
It requires no dataset, model weights or Drive access.

```bash
python -m pip install -r requirements.txt
python -m scripts.imagenette100_report outputs/imagenette/full --seeds 1 --epoch 50
```

To train from scratch or resume a Drive checkpoint, use the
[standalone Colab notebook](notebooks/FoViT-Imagenette-128-100ep.ipynb)
and [training instructions](IMAGENETTE100.md#train-or-resume).
The [64 × 64 and 128 × 128 pilot](IMAGENETTE.md) used only 480 training
images for five epochs and a different fixation policy. Its accuracy and
timing results belong to that smaller experiment.

## Project guide

- [How foveated attention works](#how-it-works) and [how the six models differ](IMAGENETTE100.md#study-design)
- [Trainable fixation](IMAGENETTE100.md#trainable-fixation) and [window selection code](fovit/learned_fixation.py)
- [CIFAR-100 comparisons](#results-on-cifar-100) and [robustness across three seeds](#robustness-to-corrupted-images)
- [Next experiments](#next-experiments) and [local setup](#running)

## How it works

1. **Pyramid.** Level l averages 2^l x 2^l blocks of keys and values (ragged
   at borders), after each layer's projection.
2. **Selection.** Quadtree refinement per query: a level-l cell is split into
   its 4 children if it is closer to the query than `radii[l-1]`. The leaves
   are the query's keys, so the image is covered exactly once.
3. **Size bias.** Adding `log(n)` to the logit of a cell containing n
   patches preserves their combined attention mass when the pooled logit
   equals every individual logit in the cell.
4. **Positions.** 2D RoPE, with pooled cells at their centroids. No absolute
   position embedding.
5. **CLS.** `cls_view="full"` (`--cls-view full`) lets the CLS token see
   every token at full resolution; it is one query, so this costs almost
   nothing. The original `cls_view="coarse"` let it see only the 4 coarsest
   cells, which cost 1.6 points of accuracy (see results).

`num_levels=1` is plain full attention through the same code path, which is
the baseline.

**Variants** (each one is a `FoveatedAttention` option and a training flag):

| option | flag | what it does |
|---|---|---|
| `periphery=False` | `--local-layers 0 1 2` | fovea only in those layers: no pooled cells, about 14 keys per query |
| `fovea_heads=f` | `--fovea-heads f` | separate channels: f heads see the fovea, the others the periphery |
| `falloff="soft"` | `--falloff soft` | learned per-head soft falloff: a smooth split of attention over levels by distance from the query |
| `size_bias=False` | `--no-size-bias` | drop the log(n) bias |
| `pool="rope"` | `--pool rope` | pooled cell key = average of the keys after each is rotated at its own position, so q·(cell key) is exactly the mean logit over the cell |
| `pool="moment"` | `--pool moment` | `rope` plus a variance correction: each cell adds gain·qᵀΣq/(2d), the Gaussian estimate of the spread of logits inside it |
| `impl="sparse"` | `--impl sparse` | block-sparse layer: gathers each query tile's keys instead of masking a dense matrix; same outputs and gradients as dense (tested) |
| `FoViT(stem="conv")` | `--stem conv` | a small conv stem (3x3 conv, then a stride-2 3x3 conv) instead of the 2x2 patch embedding |

Training-recipe flags (same for every model): `--mixup`, `--cutmix`,
`--reprob` (random erasing) and `--amp bf16`.

**Keys per query** (mean; full attention uses every token):

| grid | levels | radii | foveated | full | reduction |
|---|---|---|---|---|---|
| 16x16 (CIFAR, 2x2 patches) | 4 | 2, 4, 8 | 38 | 256 | 6.8x |
| 32x32 | 5 | 2, 4, 8, 16 | 57 | 1024 | 18x |
| 64x64 | 6 | 2, 4, 8, 16, 32 | 78 | 4096 | 53x |

These counts describe hard foveated attention. Soft falloff uses every
pyramid cell. Runtime depends on the implementation and hardware.

## Results on CIFAR-100

Setup: 2x2 patches (16x16 tokens), ViT with dim 192, depth 9, 3 heads (4.0M
parameters), AdamW, label smoothing 0.1. Foveated models use 4 levels with
radii 2/4/8 (38 keys per query) and full-resolution CLS unless stated.
Accuracy is final-epoch test accuracy; 95% CIs are paired across seeds.

### Accuracy with a stronger recipe: 68.5% → 80.1% (seed 1)

The ablations below use the original recipe (random crop, flip,
TrivialAugment, 100 epochs), under which the models overfit: training loss
keeps falling while test accuracy levels off. Three changes, applied to
every model alike (`scripts/run_recipe.py`, `scripts/run_long.py`, bf16
autocast for speed):

| | soft falloff | foveated (hard rings) | full attention |
|---|---|---|---|
| original recipe, 100 epochs | 68.52 | 67.05 | 67.66 |
| + Mixup 0.8 / CutMix 1.0, random erasing 0.25 | 71.57 | 70.56 | 70.13 |
| + conv stem | 73.76 | 73.55 | 73.52 |
| + 300 epochs | **80.08** | | **80.17** |

- **Augmentation** adds 2.5 to 3.5 points to every model. It learns more
  slowly at first (39% vs 50% at epoch 15) but keeps improving after the
  original recipe has levelled off. (Training loss is measured against mixed
  labels, so it is not comparable with the other sections.)
- **Conv stem** (a 3x3 conv at full resolution, then a stride-2 3x3 conv to
  the 16x16 grid; 0.17M parameters, after Xiao et al. 2021, "Early
  convolutions help transformers see better") adds 2.2 to 3.4 points and
  brings all three models within 0.25 points of each other. The stem gives
  every token a summary of its neighbourhood, which is the locality the
  fovea added before.
- **300 epochs** adds another 6.3 points. Soft falloff and full attention
  end tied (80.08 vs 80.17; best epochs 80.33 vs 80.41) and were within 0.5
  points at every 50-epoch checkpoint. The learned fovea keeps widening with
  training: after 300 epochs the first boundary sits at 6.3 to 7 cells in
  layers 0-4 (about 4.3 after 100 epochs, 3 hand-set), and only the last
  layers keep a small fovea (3.7 to 5.9). On a 16x16 token grid the model drifts toward full
  attention when given time, so CIFAR cannot show what foveation buys.

What did not help (seed 1, original recipe, `scripts/run_accuracy.py`):

| variant | accuracy |
|---|---|
| foveated (baseline) | 67.05 |
| `--pool rope` | 67.18 |
| `--pool moment` | 66.41 |
| soft falloff (reference) | 68.52 |
| soft falloff + `--pool moment` | 67.30 |
| soft falloff + fovea only in layers 0-2 | 68.30 |

Moment pooling is the Gaussian estimate of the sum a pooled cell stands for:
if the keys in a cell have mean μ and covariance Σ, the mean of
exp(q·k/√d) over the cell is about exp(q·μ/√d + qᵀΣq/(2d)), while plain
pooling keeps only the first term. The model used the term (learned gains
from −0.7 to 2.4) but training loss did not improve. On 32x32 images the
periphery barely matters (fovea only matches the baseline), so better
periphery summaries have little room to help here.

### Effect of a global classification token

| | seed 1 | seed 2 | seed 3 | mean ± sd | train loss |
|---|---|---|---|---|---|
| full attention (256 keys) | 67.66 | 67.47 | 68.76 | **67.96 ± 0.70** | 1.26 |
| foveated, coarse CLS | 65.87 | 66.79 | 65.86 | 66.17 ± 0.53 | 1.38 |
| foveated, full CLS (38 keys) | 67.05 | 68.81 | 67.44 | **67.77 ± 0.92** | 1.26 |

The first foveated runs trailed by 1.8 points, with a training loss stuck at
1.38 at every key budget. The cause was the CLS token, which saw the image
only through 4 coarse cells. With full-resolution CLS the gap is 0.2 points
and changes sign across seeds (95% CI −3.2 to 3.6), and the fix itself gains
1.6 points on average (95% CI 0.6 to 2.6).

### Ablations and learned soft falloff (3 seeds)

| variant | seed 1 | seed 2 | seed 3 | mean ± sd | train loss | vs full attention (95% CI) |
|---|---|---|---|---|---|---|
| fovea only in layers 0-2, periphery after | 67.89 | 69.94 | 70.39 | **69.41 ± 1.33** | 1.281 | +1.44 [−1.4, +4.3] |
| **soft falloff** | 68.52 | 68.93 | 69.61 | **69.02 ± 0.55** | **1.249** | **+1.06 [+0.2, +1.9]** |
| fovea only, all layers | 67.17 | 68.96 | 70.00 | 68.71 ± 1.43 | 1.308 | +0.75 [−1.9, +3.4] |
| no size bias | 68.45 | 68.56 | 68.67 | 68.56 ± 0.11 | 1.269 | +0.60 [−0.9, +2.1] |
| split, 2 fovea heads of 3 | 68.26 | 68.17 | 68.27 | 68.23 ± 0.06 | 1.269 | +0.27 [−1.4, +1.9] |
| full attention | 67.66 | 67.47 | 68.76 | 67.96 ± 0.70 | 1.259 | |
| foveated (baseline) | 67.05 | 68.81 | 67.44 | 67.77 ± 0.92 | 1.264 | −0.20 [−3.6, +3.2] |
| periphery in layers 0-5, fovea only in 6-8 | 67.03 | 67.45 | 67.70 | 67.39 ± 0.34 | 1.270 | −0.57 [−1.9, +0.7] |
| split, 1 fovea head of 3 | 66.58 | 66.62 | 67.86 | 67.02 ± 0.73 | 1.271 | −0.94 [−1.2, −0.6] |

- **Soft falloff** beats full attention on all 3 seeds with this recipe and has the lowest
  training loss. It learns wider foveas than the hand-set radii: the first
  boundary moved from 3 to 3.7-5.1 cells in every seed. (The last layer's
  falloff does not move, since only its CLS output is used.)
- **Coarse to fine** (periphery early, fovea only in the last 3 layers) is
  slightly below the baseline. The reverse order has the highest mean but
  varies a lot by seed, so the order is not settled.
- **Removing the periphery** raises training loss (1.31) without costing
  accuracy on 32x32 images, where 9 layers of a 14-key fovea already reach
  the whole image. The larger-image study tests whether this changes with resolution.
- **One fovea head of 3** is the only clear loss (−0.9 on every seed); two
  fovea heads are fine. The size bias is not needed here.

With 9 variants and 3 seeds, one CI excluding zero can happen by chance.

### Robustness to corrupted images

Each model sees the same 10,000 CIFAR-100 test images at five severities
of six corruptions. The primary metric is mean top-1 accuracy (%) across
those 30 conditions, with equal weight for each. Retained or kept is this
mean divided by clean accuracy. All tests below use a single view. The
corruptions in `scripts/eval_degraded.py` use CIFAR-100-C-style settings
and add a gray occluding square. These are custom tests, so comparisons
with the official benchmark may differ.

#### Learned soft falloff and delayed periphery

**Soft falloff** learns a distance-dependent weight for each pyramid
level in each head. **Delayed periphery** gives patch queries local
attention in blocks 1–3, then local and pooled peripheral keys in blocks
4–9. The CIFAR-100 tables use zero-based layer indices. CLS sees the full grid throughout. The hard-rings control has
peripheral keys from the first layer. All four use the original
100-epoch recipe and are compared across seeds 1–3 in fp32.

| Method | Clean | Degraded | vs full (pp) | Retained | Noise | Blur | Contrast | JPEG | Pixelation | Occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full attention | 67.96 | 50.72 | — | 74.6% | 31.52 | 59.95 | 66.04 | 51.79 | 45.80 | 49.22 |
| Soft falloff | 69.02 | 52.02 | +1.30 | 75.4% | 33.00 | 60.67 | 67.05 | 53.07 | 47.92 | 50.40 |
| Delayed periphery | 69.41 | 52.54 | +1.82 | 75.7% | 32.36 | 60.87 | 67.07 | 53.29 | 49.80 | 51.82 |
| Hard rings | 67.77 | 51.30 | +0.58 | 75.7% | 33.43 | 59.38 | 66.01 | 51.56 | 47.99 | 49.43 |

Both methods beat full attention on mean degraded accuracy in all three
seeds. Delayed periphery led by 4.00 points on pixelation and 2.60 on
occlusion. It also beat hard rings by 1.23 points overall. Among the
four models, hard rings had the best noise accuracy and the smallest
clean-to-degraded drop.

Part of the advantage comes from higher clean accuracy. The 1.82-point
degraded advantage for delayed periphery includes a 1.44-point clean
advantage and a 0.37-point smaller drop. For soft falloff, the corresponding
figures are 1.30, 1.06 and 0.24 points.

Mean degraded accuracy by seed. Intervals are paired across three training
seeds using Student's t with two degrees of freedom. A positive difference
favors the variant. With so few seeds the intervals are exploratory.

| Method | Seed 1 | Seed 2 | Seed 3 | Mean | vs full (pp) | 95% paired interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Full attention | 50.18 | 50.36 | 51.61 | 50.72 | — | — |
| Soft falloff | 52.19 | 51.94 | 51.92 | 52.02 | +1.30 | [-0.90, +3.49] |
| Delayed periphery | 50.88 | 53.05 | 53.68 | 52.54 | +1.82 | [-0.72, +4.35] |
| Hard rings | 50.77 | 52.15 | 50.99 | 51.30 | +0.58 | [-2.42, +3.58] |

The original coarse-CLS control averaged 48.44% degraded accuracy
(66.17% clean, 73.2% retained). See the [per-condition counts](outputs/cifar100-robustness.json) for the three-seed comparison.

**Seed 1 ablations.** The combined model starts locally and then uses
learned soft falloff. It scored 51.33% on degraded images, above delayed
periphery alone (50.88%) but below soft falloff alone (52.19%). Its
strongest result relative to soft falloff was on occlusion, up 1.63
points, while noise accuracy fell 3.75 points.

| variant | clean | noise | blur | contrast | JPEG | pixelate | occlusion | mean | kept |
|---|---|---|---|---|---|---|---|---|---|
| soft falloff | 68.52 | 35.21 | 60.70 | 66.55 | 52.92 | 48.17 | 49.59 | **52.19** | **76.2%** |
| delayed periphery + soft falloff | 68.30 | 31.46 | 59.98 | 65.89 | 51.99 | 47.45 | 51.22 | 51.33 | 75.2% |
| no size bias | 68.45 | 34.79 | 60.35 | 66.23 | 52.96 | 46.57 | 49.92 | 51.80 | 75.7% |
| split, 2 fovea heads | 68.26 | 32.60 | 59.85 | 66.01 | 52.30 | 47.57 | 49.71 | 51.34 | 75.2% |
| fovea only in 0-2 | 67.89 | 31.40 | 59.40 | 65.43 | 51.89 | 46.87 | 50.27 | 50.88 | 74.9% |
| foveated (baseline) | 67.05 | 33.10 | 59.09 | 65.43 | 51.19 | 47.31 | 48.49 | 50.77 | 75.7% |
| fovea only in 6-8 | 67.03 | 32.55 | 58.40 | 65.14 | 50.76 | 47.45 | 49.13 | 50.57 | 75.4% |
| fovea only, all layers | 67.17 | 30.70 | 57.73 | 64.44 | 50.39 | 46.56 | 51.55 | 50.23 | 74.8% |
| full attention | 67.66 | 32.11 | 59.70 | 65.92 | 51.44 | 43.32 | 48.60 | 50.18 | 74.2% |
| split, 1 fovea head | 66.58 | 30.52 | 57.94 | 65.10 | 50.38 | 43.99 | 49.03 | 49.49 | 74.3% |

#### Stronger recipe and fine-tuning

| Training | Model | Clean | Degraded | Retained | Noise | Blur | Contrast | JPEG | Pixelation | Occlusion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 epochs | Full attention | 80.17 | 64.87 | 80.9% | 46.81 | 72.03 | 78.47 | 60.73 | 57.69 | 73.47 |
| 300 epochs | Soft falloff | 80.08 | 64.31 | 80.3% | 46.62 | 71.35 | 78.60 | 59.88 | 56.37 | 73.06 |
| 300 epochs | Ensemble | 81.85 | 66.77 | 81.6% | 48.87 | 74.03 | 80.49 | 62.84 | 59.14 | 75.24 |
| Fine-tuned | Full attention | 80.36 | 64.68 | 80.5% | 46.58 | 71.62 | 76.99 | 60.70 | 58.52 | 73.65 |
| Fine-tuned | Soft falloff | 80.21 | 64.61 | 80.6% | 47.71 | 71.38 | 77.35 | 60.17 | 57.70 | 73.38 |
| Fine-tuned | Ensemble | 82.02 | 66.82 | 81.5% | 49.59 | 73.68 | 79.28 | 62.98 | 60.08 | 75.33 |
| Weight average | Full attention | 80.41 | 65.32 | 81.2% | 47.15 | 72.32 | 78.67 | 61.18 | 58.72 | 73.84 |
| Weight average | Soft falloff | 80.44 | 64.88 | 80.7% | 47.48 | 71.76 | 78.75 | 60.43 | 57.43 | 73.44 |
| Weight average | Ensemble | 82.15 | 67.21 | 81.8% | 49.54 | 74.14 | 80.76 | 63.30 | 59.97 | 75.55 |

These single-seed comparisons use bf16, the conv stem and the same fixed
corruptions. Weight averaging improves degraded accuracy for soft falloff
by 0.57 points over epoch 300. With averaged weights soft falloff leads
full attention by 0.33 points on noise and 0.08 on contrast, but trails by
1.28 on pixelation and 0.75 on JPEG. Its mean is 0.43 points lower despite
nearly identical clean scores. The ensemble uses two passes per image.
There is no 300-epoch delayed-periphery result yet.

See the [individual severity scores](outputs/cifar100-robustness.json).
All differences above are computed before rounding.

### Key budget (seed 1)

| keys/query | radii | coarse CLS | full CLS |
|---|---|---|---|
| 38 | 2, 4, 8 | 65.87 | 67.05 |
| 61 | 3, 6, 12 | 66.92 | 67.32 |
| 81 | 4, 8, 16 | 67.73 | 67.30 |
| 127 | 6, 12, 24 | 66.98 | 68.27 |
| 256 | full attention | 67.66 | 67.66 |

With full CLS the curve is flat within seed noise: 38 keys (15%) already
match full attention on CIFAR-100. Plot: `runs/sweep_1_clsfull.png`.

### Speed (one layer, forward + backward)

`scripts/bench_attention.py`: 32768 tokens per batch, PyTorch SDPA for full
attention, one more pyramid level per doubling of the grid.

| grid | full | foveated dense | foveated sparse (tile 8) | memory, sparse vs full |
|---|---|---|---|---|
| fp32 16x16 | 10.0 ms | 12.8 ms | 14.6 ms | 684 vs 308 MB |
| fp32 32x32 | 18.9 ms | 26.9 ms | 19.6 ms | 901 vs 319 MB |
| fp32 64x64 | 56.5 ms | 85.0 ms | **24.5 ms** | 1742 vs 500 MB |
| bf16 64x64 | 19.6 ms | 29.7 ms | **14.8 ms** | 890 vs 260 MB |

The dense prototype (used for all training above) is slower than full
attention. The sparse layer's cost grows slowly with image size: at 64x64
it is 2.3x faster than full attention in fp32 and 1.3x in bf16, but uses
about 3.5x the memory, because each 8x8 tile of queries gathers the union of
its queries' keys (296 per tile against 78 per query).

## Next experiments

1. Finish all three Imagenette seeds at epoch 100 and evaluate each corruption
   at all five severities. Report paired differences in accuracy and in the
   drop from clean performance.
2. Match the number of peripheral blocks that can affect the classifier.
   Compare blocks 1–5 with 4–8, and include a local-then-full control.
3. Compare learned fixation with a fixed window at the same patch budget.
   Measure end-to-end latency, throughput and memory on the same GPU.

## Running

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torchvision                         # pick the build for your CUDA version
pip install -r requirements.txt
python -m pytest tests                                # CPU tests
```

The CIFAR-100 training queues resume from their latest checkpoints.

```bash
python scripts/train_cifar.py --attn foveated --cls-view full --epochs 100   # one run
python scripts/run_baseline.py --rep 1        # full + foveated, seed 1
python scripts/run_clsfull.py                 # foveated with full CLS, seeds 1-3
python scripts/run_sweep.py --rep 1           # key budget sweep
python scripts/run_ablations.py --rep 1       # ablations + soft falloff, seed 1
python scripts/run_accuracy.py                # pooling variants (seed 1)
python scripts/run_recipe.py                  # stronger recipe, +/- conv stem, 100 epochs
python scripts/run_long.py                    # 300 epochs: soft falloff vs full attention
python scripts/eval_degraded.py --ckpts runs/ablate_1/*.ckpt.pt   # robustness
python scripts/bench_attention.py             # speed of one layer
python scripts/visualize_fovea.py             # what each query sees -> outputs/
```

Results go to `runs/`. Keep checkpoints local.

## Layout

| Path | Contents |
|---|---|
| [fovit/](fovit/) | Attention, geometry, classifier and learned fixation |
| [scripts/](scripts/) | Training, evaluation, reporting and notebook builders |
| [notebooks/](notebooks/) | Standalone Colab notebooks for full Imagenette and the pilot |
| [outputs/imagenette/](outputs/imagenette/) | Pilot results and full-study metrics by seed |
| [outputs/cifar100-robustness.json](outputs/cifar100-robustness.json) | CIFAR-100 counts by model, corruption and severity |
| [runs/](runs/) | CIFAR-100 training logs and layer benchmarks |
| [tests/](tests/) | CPU tests of attention, data, fixation, notebooks and reporting |
