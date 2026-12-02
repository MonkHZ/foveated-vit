# Project summary: Foveated ViT

Status as of 2026-12-02. Details, tables and commands are in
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
   42 tests: exact coverage, equality with full attention in the limiting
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

## Results (CIFAR-100, final-epoch test accuracy, 3 seeds)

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
- **Speed** (one layer): the sparse layer is 2.3x faster than full
  attention at 64x64 tokens in fp32 (1.3x in bf16), with 3.5x the memory.
  At CIFAR's 16x16 it is slower; all training here used the dense layer.

![Key budget sweep](runs/sweep_1_clsfull.png)

## Takeaways

- Foveated patch attention costs no measurable accuracy on CIFAR-100, and a
  learned soft falloff improves on full attention slightly.
- The global readout matters: a summary token that only sees a coarse view
  bottlenecks the whole model.
- CIFAR's 16x16 grid is where foveation saves the least and the periphery
  matters least; larger images are the real test.

## Next steps

1. Robustness of the ablations on seeds 2 and 3; more seeds for the sweep.
2. Soft falloff in the sparse layer, and a fused per-query kernel to remove
   the sparse layer's memory overhead.
3. Centre the fovea on the query instead of the fixed quadtree grid.
4. Larger images: ImageNet-1K (DeiT-S), then dense prediction and video.

## Where things are

- `fovit/`: geometry, `FoveatedAttention`, `FoViT`
- `tests/`: 42 tests (`python -m pytest tests`)
- `scripts/`: training, resumable run queues, robustness eval, benchmark
- `runs/`: JSON logs, robustness results and plots (checkpoints are local
  only)
