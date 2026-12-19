# Project summary: Foveated ViT

Status as of 2026-12-19. Details, tables and commands are in
[README.md](README.md).

## Idea

Every patch token gets its own fovea. A query attends to nearby tokens at
full resolution and to farther regions through progressively coarser pooled
cells (a quadtree pyramid), so the whole image is covered exactly once per
query: fine near, blurry far. Falloff is in resolution (like Focal
Transformer) but centred on each query (like PerViT), which is what lets it
save compute. On a 16x16 token grid each query sees 38 of 256 keys (6.8x
fewer); at 64x64 it sees 78 of 4096 (53x fewer).

## What was done

1. **Prototype and tests.** Geometry, attention layer and a small ViT, with
   50 tests: exact coverage, equality with full attention in the limiting
   cases, and equal outputs and gradients for the dense and sparse layers.
2. **Baseline on CIFAR-100** (4M-parameter ViT, 100 epochs, 3 seeds).
   Foveated first trailed full attention by 1.8 points.
3. **Diagnosis and fix.** The CLS token saw the image only through 4 coarse
   cells. Giving it full-resolution access (one extra query, negligible
   cost) closed the gap.
4. **Robustness and key budget** re-evaluated with the fix.
5. **Ablations, 3 seeds:** fovea only (no periphery) in all, early or late
   layers; separate fovea and periphery heads; no size bias.
6. **Learned soft falloff:** each head learns how attention is split over
   pyramid levels as a function of distance from the query.
7. **Block-sparse layer:** gathers each query tile's keys instead of masking
   a dense matrix; exact.
8. **Better pooled-cell summaries** (per-token RoPE before pooling, and a
   Gaussian variance correction): no gain on CIFAR.
9. **Stronger training recipe** for every model: Mixup/CutMix, random
   erasing, a small conv stem, and 300 epochs.

## Results (CIFAR-100, final-epoch test accuracy)

Stronger recipe (seed 1):

| | soft falloff | foveated | full attention |
|---|---|---|---|
| original recipe, 100 epochs | 68.52 | 67.05 | 67.66 |
| + Mixup/CutMix, random erasing | 71.57 | 70.56 | 70.13 |
| + conv stem | 73.76 | 73.55 | 73.52 |
| + 300 epochs | **80.08** | | **80.17** |

The recipe lifts soft falloff by 11.6 points and full attention by 12.5, and
foveated attention stays level with full attention throughout. With the conv
stem and long training the soft falloff's fovea widens to 6 to 7 cells in
the early layers, i.e. the model moves toward full attention on 32x32
images.

Original recipe, 3 seeds:

| | keys/query | accuracy | train loss |
|---|---|---|---|
| Full attention | 256 | 67.96 ± 0.70 | 1.26 |
| Foveated, original CLS | 38 | 66.17 ± 0.53 | 1.38 |
| Foveated, full-res CLS | 38 | 67.77 ± 0.92 | 1.26 |
| **Foveated, learned soft falloff** | all cells, weighted | **69.02 ± 0.55** | **1.25** |

- **Accuracy:** with the CLS fix, foveated attention matches full attention
  (gap 0.2 points, sign varies by seed). The learned soft falloff is ahead
  of full attention on every seed (+1.06, 95% CI 0.2 to 1.9) and learns
  wider foveas than the hand-set radii.
- **Ablations:** everything else is within seed noise of full attention
  except giving the fovea to only 1 of 3 heads (−0.9). Removing the
  periphery raises training loss but not test error on 32x32 images. The
  coarse-to-fine order (periphery early, fovea only late) is slightly below
  the baseline; the reverse order scored highest on average (69.41) but
  varies a lot by seed.
- **Robustness** (6 corruptions x 5 severities): foveated keeps 75.7% of its
  clean accuracy vs 74.6% for full attention, mostly from noise and
  pixelation. Soft falloff keeps the most, 76.2% (1 seed so far).
- **Key budget** (1 seed): flat from 38 to 256 keys; 38 is enough here.
- **Pooled-cell summaries:** RoPE-before-pooling 67.18, variance
  correction 66.41 vs baseline 67.05 (1 seed): no gain.
- **Speed** (one layer): the sparse layer is 2.3x faster than full
  attention at 64x64 tokens in fp32 (1.3x in bf16), with 3.5x the memory.
  At CIFAR's 16x16 it is slower; all training here used the dense layer.

![Key budget sweep](runs/sweep_1_clsfull.png)

## Takeaways

- Foveated patch attention costs no measurable accuracy on CIFAR-100, and a
  learned soft falloff improves on full attention slightly.
- The global readout matters: a summary token that only sees a coarse view
  bottlenecks the whole model.
- Training recipe matters far more than the attention variant on CIFAR:
  augmentation, a conv stem and longer training add about 12 points; attention
  variants move accuracy by about 1.
- CIFAR's 16x16 grid is where foveation saves the least and the periphery
  matters least: with enough training the learned fovea covers most of the
  image. Larger images are the real test.

## Next steps

1. Larger images, where foveation saves the most: ImageNet-1K (DeiT-S) or
   high-resolution classification and segmentation, at matched compute
   against Swin and NAT.
2. Query-driven fovea: one block's queries choose the next block's fovea,
   and only that fovea is updated per step (images as glimpse sequences,
   then video).
3. Soft falloff in the sparse layer, and a fused per-query kernel to remove
   the sparse layer's memory overhead.
4. Centre the fovea on the query instead of the fixed quadtree grid.

## Where things are

- `fovit/`: geometry, `FoveatedAttention`, `FoViT`
- `tests/`: 50 tests (`python -m pytest tests`)
- `scripts/`: training, resumable run queues, robustness eval, benchmark
- `runs/`: JSON logs, robustness results and plots (checkpoints are local
  only)
