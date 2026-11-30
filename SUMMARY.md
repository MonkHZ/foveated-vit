# Project summary: Foveated ViT

Status as of 2026-11-29. Details, commands and full logs are in
[README.md](README.md).

## Idea

Every patch token gets its own fovea. A query attends to nearby tokens at
full resolution and to farther regions through progressively coarser pooled
cells (a quadtree pyramid), so the whole image is covered exactly once per
query: fine near, blurry far. Compared with related work, falloff is in
resolution (like Focal Transformer) but centred on each query (like PerViT),
which is what should eventually save compute.

Mechanics: pooled keys/values per layer, a log(cell size) logit bias so a
pooled cell carries the attention mass of its tokens, and 2D RoPE at cell
centroids instead of absolute position embeddings. With 4 levels and radii
2/4/8 on a 16x16 grid, each query sees about 38 of 256 keys (6.8x fewer).
`num_levels=1` is plain full attention through the same code, which serves
as the baseline.

## What was done

1. **Prototype and tests.** Geometry, attention module and a small ViT, with
   42 tests: exact-once coverage, equality with full attention when values
   are constant inside cells, a NumPy reference, and (new) equality with
   full attention when the fovea covers the whole image.
2. **Training setup on an RTX 5070.** CIFAR-100, 2x2 patches (16x16
   tokens), 4M-parameter ViT (dim 192, depth 9), 100 epochs, about 2.5 h per
   run. Added seeding, per-epoch checkpoints with `--resume`, and a run queue
   that retries and keeps the PC awake, after the first run was lost at
   epoch 94 when the terminal hosting it closed. A later run then survived a
   Windows Update restart by resuming from its checkpoint.
3. **Baseline, 3 seeds.** Foveated trailed full attention by 1.8 points
   (66.17% vs 67.96%) and had a clearly higher training loss (1.38 vs 1.25).
4. **Diagnosis and fix.** A key-budget sweep showed the loss stuck at ~1.38
   even at 127 keys, pointing at something structural. The cause: the CLS
   token saw only the 4 coarsest cells, so the classifier read each image
   through a 2x2 summary. A new `cls_view="full"` option lets CLS see all
   tokens at full resolution (one extra query, negligible cost); patch
   queries are unchanged.
5. **Re-evaluation** of accuracy, robustness and the key budget with the fix.
6. **Ablations (seed 1; seeds 2-3 running).** Fovea only (no periphery) in
   all layers, in early layers, or in the last 3 (coarse-to-fine, like human
   viewing); separate fovea and periphery heads; no size bias.
7. **Phase 2:** a learned soft falloff per head, a smooth split of attention
   over pyramid levels by distance from the query.
8. **Phase 3, first version:** an exact block-sparse layer that gathers each
   query tile's keys instead of masking a dense matrix.

## Results (CIFAR-100, final-epoch test accuracy)

| | keys/query | accuracy (3 seeds) | train loss |
|---|---|---|---|
| Full attention | 256 | **67.96 ± 0.70** | 1.25 |
| Foveated, original CLS | 38 | 66.17 ± 0.53 | 1.38 |
| Foveated, full-res CLS | 38 | **67.77 ± 0.92** | 1.26 |

- **Accuracy:** with the fix, foveated attention matches full attention
  (gap 0.2 points, sign varies by seed) while each patch sees 15% of the
  keys. The fix itself is a clear gain: +1.6 points on every seed (95% CI
  0.6 to 2.6).
- **Robustness** (6 corruptions x 5 severities: noise, blur, contrast, JPEG,
  pixelate, occlusion): fixed foveated keeps 75.7% of its clean accuracy vs
  74.6% for full attention, ahead on all 3 seeds but not yet significant.
  It is ahead on noise (+1.9) and pixelate (+2.2) and level elsewhere.
- **Key budget** (seed 1): 67.05 / 67.32 / 67.30 / 68.27 / 67.66% at
  38 / 61 / 81 / 127 / 256 keys. Flat within seed noise; 38 keys is enough
  on CIFAR-100.
- **Speed:** unchanged (~93 s/epoch for every variant). The prototype uses a
  dense mask, so the compute saving is not realised yet.

- **Ablations** (seed 1, final acc): soft falloff 68.52, no size bias
  68.45, 2 fovea heads 68.26, fovea only early 67.89, fovea only everywhere
  67.17, baseline 67.05, fovea only late 67.03, 1 fovea head 66.58. All
  within the seed spread, so no ranking yet. Without a periphery the
  training loss rises (1.31 vs 1.26) but accuracy holds on 32x32 images.
- **Soft falloff** was the most robust model (76.2% of clean accuracy kept
  vs 74.2% for full attention) and learned wider foveas than the hand-set
  radii (first boundary 3 -> 3.7 to 5.1 cells).
- **Sparse speed** (one layer, forward + backward): at 64x64 tokens the
  sparse layer takes 24.5 ms vs 56.5 ms for full attention in fp32 (2.3x
  faster) and 14.8 vs 19.6 ms in bf16, but uses 3.5x the memory. At 16x16
  (CIFAR) it is slower than full attention.

![Key budget sweep](runs/sweep_1_clsfull.png)

## Takeaways

- Foveated patch attention costs no measurable accuracy on CIFAR-100, and
  may help robustness slightly.
- The global readout matters: a summary token that only sees a coarse view
  bottlenecks the whole model. Any foveated or pooled attention design should
  give CLS (or the pooling head) full-resolution access.
- Small-sample caveats: 3 seeds for the main comparison, 1 seed for the
  sweep. CIFAR's 16x16 grid is where foveation saves the least, so the
  interesting regime (large images) is still untested.

## Next steps

1. Finish ablation seeds 2 and 3 (due about 2026-12-01), then 3-seed
   means, paired CIs and robustness for every variant.
2. More seeds for the key budget sweep.
3. Phase 3: a fused per-query gather kernel, to remove the tile-union keys
   and the memory overhead of the current sparse layer.
4. Larger images and tasks, where foveation saves the most: ImageNet-1K
   (DeiT-S), dense prediction, video.

## Where things are

- `fovit/`: geometry, `FoveatedAttention`, `FoViT`
- `tests/`: 34 tests (`python -m pytest tests`)
- `scripts/train_cifar.py`: one training run; `run_baseline.py`,
  `run_clsfull.py`, `run_sweep.py`, `run_ablations.py`: resumable queues;
  `eval_degraded.py`: robustness eval; `bench_attention.py`: speed
- `runs/`: JSON logs, robustness results and plots (checkpoints are local
  only)
