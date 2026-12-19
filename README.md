# Foveated ViT: per-token peripheral vision for transformers

Every patch is its own fovea. A query token attends to nearby tokens at full
resolution and to farther regions through progressively coarser pooled cells,
so the whole image is covered exactly once per query: fine near, blurry far.

**One-page version of the project and its results: [SUMMARY.md](SUMMARY.md).**

| | What falls off with distance | Fovea centred on | Saves compute |
|---|---|---|---|
| Focal Transformer (2021) | resolution (pooling) | window of ~49 queries | yes |
| PerViT (2022) | attention weight | each query | no |
| **this project** | resolution (pooling) | each query | yes |

## Contents

- [How it works](#how-it-works)
- [Results on CIFAR-100](#results-on-cifar-100)
- [Done and next steps](#done-and-next-steps)
- [Running](#running)
- [Layout](#layout)

## How it works

1. **Pyramid.** Level l averages 2^l x 2^l blocks of keys and values (ragged
   at borders), after each layer's projection.
2. **Selection.** Quadtree refinement per query: a level-l cell is split into
   its 4 children if it is closer to the query than `radii[l-1]`. The leaves
   are the query's keys, so the image is covered exactly once.
3. **Size bias.** A cell of n tokens gets +log(n) on its logit, so it carries
   the attention mass of n tokens. Foveated attention then equals full
   attention whenever keys and values are constant inside cells (tested).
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

Keys grow roughly logarithmically with image size, so the savings grow with
resolution.

## Results on CIFAR-100

Setup: 2x2 patches (16x16 tokens), ViT with dim 192, depth 9, 3 heads (4.0M
parameters), AdamW, label smoothing 0.1. Foveated models use 4 levels with
radii 2/4/8 (38 keys per query) and full-resolution CLS unless stated.
Accuracy is final-epoch test accuracy; 95% CIs are paired across seeds.

### Accuracy with a stronger recipe: 68.5% → 80.1% (seed 1)

All sections after this one use the original recipe (random crop, flip,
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

### Foveated attention matches full attention

| | seed 1 | seed 2 | seed 3 | mean ± sd | train loss |
|---|---|---|---|---|---|
| full attention (256 keys) | 67.66 | 67.47 | 68.76 | **67.96 ± 0.70** | 1.26 |
| foveated, coarse CLS | 65.87 | 66.79 | 65.86 | 66.17 ± 0.53 | 1.38 |
| foveated, full CLS (38 keys) | 67.05 | 68.81 | 67.44 | **67.77 ± 0.92** | 1.26 |

The first foveated runs trailed by 1.8 points, with a training loss stuck at
1.38 at every key budget. The cause was the CLS token, which saw the image
only through 4 coarse cells. With full-resolution CLS the gap is 0.2 points
and changes sign across seeds (95% CI −3.2 to 3.6), and the fix itself gains
1.6 points on every seed (95% CI 0.6 to 2.6).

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

- **Soft falloff** beats full attention on all 3 seeds and has the lowest
  training loss. It learns wider foveas than the hand-set radii: the first
  boundary moved from 3 to 3.7-5.1 cells in every seed. (The last layer's
  falloff does not move, since only its CLS output is used.)
- **Coarse to fine** (periphery early, fovea only in the last 3 layers) is
  slightly below the baseline. The reverse order has the highest mean but
  varies a lot by seed, so the order is not settled.
- **Removing the periphery** raises training loss (1.31) without costing
  accuracy on 32x32 images, where 9 layers of a 14-key fovea already reach
  the whole image. The periphery should matter more on larger images.
- **One fovea head of 3** is the only clear loss (−0.9 on every seed); two
  fovea heads are fine. The size bias is not needed here.

With 9 variants and 3 seeds, one CI excluding zero can happen by chance.

### Robustness to corrupted images

`scripts/eval_degraded.py` applies 6 corruptions at 5 severities
(CIFAR-100-C-style parameters, re-implemented, plus a gray occluding square).
"Kept" is mean corrupted accuracy as a share of clean accuracy.

Main models, mean of 3 seeds (`runs/robustness_clsfull.json`):

| | clean | noise | blur | contrast | JPEG | pixelate | occlusion | mean | kept |
|---|---|---|---|---|---|---|---|---|---|
| full attention | 67.96 | 31.52 | 59.95 | 66.04 | 51.79 | 45.80 | 49.22 | 50.72 | 74.6% |
| foveated, coarse CLS | 66.17 | 29.65 | 57.78 | 64.16 | 49.53 | 41.47 | 48.07 | 48.44 | 73.2% |
| foveated, full CLS | 67.77 | 33.43 | 59.38 | 66.01 | 51.56 | 47.99 | 49.43 | 51.30 | 75.7% |

Ablations, seed 1 only (`runs/robustness_ablate_1.json`):

| variant | clean | noise | blur | contrast | JPEG | pixelate | occlusion | mean | kept |
|---|---|---|---|---|---|---|---|---|---|
| soft falloff | 68.52 | 35.21 | 60.70 | 66.55 | 52.92 | 48.17 | 49.59 | **52.19** | **76.2%** |
| no size bias | 68.45 | 34.79 | 60.35 | 66.23 | 52.96 | 46.57 | 49.92 | 51.80 | 75.7% |
| split, 2 fovea heads | 68.26 | 32.60 | 59.85 | 66.01 | 52.30 | 47.57 | 49.71 | 51.34 | 75.2% |
| fovea only in 0-2 | 67.89 | 31.40 | 59.40 | 65.43 | 51.89 | 46.87 | 50.27 | 50.88 | 74.9% |
| foveated (baseline) | 67.05 | 33.10 | 59.09 | 65.43 | 51.19 | 47.31 | 48.49 | 50.77 | 75.7% |
| fovea only in 6-8 | 67.03 | 32.55 | 58.40 | 65.14 | 50.76 | 47.45 | 49.13 | 50.57 | 75.4% |
| fovea only, all layers | 67.17 | 30.70 | 57.73 | 64.44 | 50.39 | 46.56 | 51.55 | 50.23 | 74.8% |
| full attention | 67.66 | 32.11 | 59.70 | 65.92 | 51.44 | 43.32 | 48.60 | 50.18 | 74.2% |
| split, 1 fovea head | 66.58 | 30.52 | 57.94 | 65.10 | 50.38 | 43.99 | 49.03 | 49.49 | 74.3% |

Foveated models with full CLS are at least as robust as full attention,
mostly from noise and pixelation, where the pooled periphery averages
corruption out. Soft falloff is the most robust model. Fovea only is best
on occlusion and worst on noise.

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

## Done and next steps

**Done**

- [x] Geometry, attention layer and ViT, with 50 tests (exact coverage,
      equality with full attention in the limiting cases, sparse = dense,
      pooling modes)
- [x] CIFAR-100, 3 seeds: foveated (38 keys) matches full attention (256)
      after fixing the CLS view
- [x] Robustness: foveated is at least as robust as full attention
- [x] Key budget sweep (1 seed): flat from 38 to 256 keys
- [x] Ablations, 3 seeds: fovea only (all, early, late layers), separate
      fovea/periphery heads, no size bias
- [x] Learned soft falloff: best accuracy (69.02%, +1.1 over full attention
      on every seed) and most robust (1 seed)
- [x] Block-sparse layer: exact, 2.3x faster than full attention at 64x64
      tokens (fp32)
- [x] Better pooled-cell summaries (`rope`, `moment`): no gain on CIFAR
- [x] Stronger recipe (Mixup/CutMix, random erasing, conv stem, 300
      epochs): 68.5% → 80.1%; soft falloff and full attention tied

**Next**

- [ ] Robustness of the stronger-recipe models
- [ ] Larger images, where foveation saves the most and the periphery
      matters: ImageNet-1K (DeiT-S) or high-resolution classification and
      segmentation, compared at matched compute with Swin and NAT
- [ ] Query-driven fovea: the queries of one block choose where the next
      block's fovea goes, and only that fovea is updated per step; test on
      images as sequences of glimpses, then on video
- [ ] Soft falloff with the sparse layer (it is dense-only now), or a
      sparse version that keeps a few levels per query
- [ ] Fused per-query kernel to remove the tile-union keys and the memory
      overhead (FlexAttention needs Triton)
- [ ] Centre the fovea on the query: the quadtree is aligned to a fixed 2^l
      grid, so the full-resolution block is off centre for most queries

## Running

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torchvision                         # pick the build for your CUDA version
pip install -r requirements.txt
python -m pytest tests                                # 50 tests, CPU only
```

Experiments (each runner is resumable: rerun the same command after a crash
and it continues from the last epoch checkpoint):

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

Results go to `runs/` (ignored by git). The JSON logs are committed with
`git add -f runs/*/*.json`; checkpoints (about 48 MB each) stay local.

## Layout

```
fovit/
  geometry.py      pyramid + per-query cell selection (NumPy, cached per grid size)
  attention.py     FoveatedAttention: pooled keys/values, size bias, 2D RoPE,
                   fovea-only / split heads / soft falloff / pooling / sparse options
  vit.py           small pre-norm ViT; choose which layers are foveated; patch or conv stem
  reference.py     NumPy reference attention used by the tests
tests/             geometry and attention tests
scripts/           training, run queues, robustness eval, benchmark, plots
runs/              JSON logs and results
outputs/           fovea_queries.png
```
