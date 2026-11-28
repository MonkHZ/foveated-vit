# Foveated ViT: per-token peripheral vision for transformers

Every patch is its own fovea. A query token attends to nearby tokens at full
resolution and to farther regions through progressively coarser pooled cells,
so the whole image is covered exactly once per query, fine near and blurry far.

**Short version of the project and its results: [SUMMARY.md](SUMMARY.md).**

Related work and how this differs:

| | What falls off with distance | Fovea centred on | Saves compute |
|---|---|---|---|
| Focal Transformer (2021) | resolution (pooling) | window of ~49 queries | yes |
| PerViT (2022) | attention weight | each query | no |
| **this project** | resolution (pooling) | each query | yes |

## Layout

```
fovit/
  geometry.py      pyramid + per-query cell selection (NumPy, cached per grid size)
  attention.py     FoveatedAttention (PyTorch): pooled keys/values, ring mask,
                   log(count) size bias, 2D RoPE at cell centroids
  vit.py           small pre-norm ViT; choose which layers are foveated
  reference.py     NumPy reference attention used by the tests
tests/
  test_geometry.py   NumPy only   (24 checks, all passing)
  test_attention.py  needs torch  (10 checks, all passing)
scripts/
  visualize_fovea.py   draws what queries see + cost table -> outputs/
  train_cifar.py       first experiment: foveated vs full on CIFAR-100
                       (--seed, per-epoch checkpoint, --resume)
  run_baseline.py      step-1 baseline: full then foveated, resumable
  run_sweep.py         step-3 key budget sweep, resumable (--cls-view)
  run_clsfull.py       step-1 foveated runs again with --cls-view full
  eval_degraded.py     accuracy on corrupted test images (noise, blur, ...)
outputs/fovea_queries.png
```

## How it works (Phase 1)

1. Pyramid: level l averages 2^l x 2^l blocks of key/value tokens (ragged at
   borders). Pooling happens on each layer's k and v, after projection.
2. Selection: quadtree refinement per query. A level-l cell is split into its
   4 children if its distance to the query is below `radii[l-1]`. The leaves
   are the query's keys, so coverage is exact by construction.
3. Size bias: a cell of n tokens gets +log(n) on its logit, so it carries the
   attention mass of n tokens instead of one. With this, foveated attention is
   exactly equal to full attention whenever keys/values are constant inside
   cells (tested).
4. Positions: 2D RoPE; pooled cells sit at their centroids. No absolute
   position embedding.
5. CLS: `cls_view="coarse"` (the original default) lets CLS see only the
   coarsest level, which is 4 cells of 8x8 tokens on the 16x16 CIFAR grid.
   `cls_view="full"` (`--cls-view full`) lets it see every token at full
   resolution; this costs almost nothing since CLS is one query, and it is
   what removed the accuracy gap (see log). With radii covering the whole
   image, `cls_view="full"` is exactly full attention (tested).
   `num_levels=1` is plain full attention through the same code path, which
   is the baseline.

The prototype uses a dense (N, K) mask with K about 1.33 N, so it is not yet
faster than full attention. It is for checking accuracy first.

## Cost: keys per query

| grid | levels | radii | keys/query (mean) | full | reduction |
|---|---|---|---|---|---|
| 14x14 | 3 | 2, 5 | 41 | 196 | 4.8x |
| 16x16 | 4 | 2, 4, 8 | 38 | 256 | 6.8x |
| 28x28 | 4 | 2, 4, 8 | 55 | 784 | 14x |
| 56x56 | 5 | 2, 4, 8, 16 | 76 | 3136 | 42x |

Keys grow roughly logarithmically with image size, which is the point of Phase 3.

## Running

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_geometry.py          # or: python -m pytest tests
python tests/test_attention.py
python scripts/visualize_fovea.py
python scripts/train_cifar.py --attn full     --epochs 100
python scripts/train_cifar.py --attn foveated --epochs 100
```

### Desktop setup (RTX 5070)

The RTX 5070 is a Blackwell GPU (sm_120) and needs a PyTorch build for CUDA
12.8 or newer. `pip install -r requirements.txt` on its own may install a
build that can't use the card, so install PyTorch first from the CUDA index:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest tests               # 34 tests should pass
```

The check should print `True NVIDIA GeForce RTX 5070`. If it prints `False`
or warns about `sm_120`, reinstall from the cu128 index (or the newest CUDA
index on pytorch.org). The tests run on the CPU, so the check is what confirms
the GPU works.

On the M4 Mac with Python 3.9 / NumPy 2.0.2, NumPy prints `divide by zero`,
`overflow` and `invalid value` warnings from matmul. The results are correct: over
2000 random products `@` matched `einsum` to within 7e-15, with no non-finite
values. The cause looks like NumPy's Accelerate build, but that isn't confirmed.

## Status

- [x] Geometry, exact-once coverage, size-bias equivalence (tested)
- [x] FoveatedAttention + FoViT written
- [x] `tests/test_attention.py` passes on the M4 Mac (torch 2.8.0)
- [x] One-epoch CIFAR-100 smoke test of both modes on MPS (see log)
- [x] All 31 tests pass on the RTX 5070 desktop (torch 2.11.0+cu128)
- [x] CIFAR-100: full vs foveated baseline, 100 epochs, 3 seeds: full 67.96%,
      foveated 66.17% (gap 1.8 points, see log)
- [x] Found and fixed the cause: CLS only saw 4 coarse cells. With
      `--cls-view full`, foveated reaches 67.77% (gap 0.2 points, within noise)
- [x] Robustness to corrupted images: full-CLS foveated is at least as robust
      as full attention
- [x] Key budget sweep (seed 1): flat from 38 to 256 keys with full CLS
- [ ] Phase 2: learned soft falloff per head
- [ ] Phase 3: gather / block-sparse kernel for real speedups
- [ ] ImageNet-1K (DeiT-S), dense tasks, video (foveate in time too)

## Next steps

Everything below runs on the desktop (RTX 5070). The Mac measured 11 to 15
min per epoch, which is far too slow for 100-epoch runs.

### 0. Measure speed first

```bash
python scripts/train_cifar.py --attn full     --epochs 1 --out runs/speed
python scripts/train_cifar.py --attn foveated --epochs 1 --out runs/speed
```

Measured on the RTX 5070: about 85 s (full) and 94 s (foveated) per epoch,
so about 2.5 to 3 hours per 100-epoch run. If an epoch is much slower and
the GPU is mostly idle, the
data loader is the bottleneck, so try `--workers 8`. Expect foveated to be
somewhat slower than full: the prototype still computes all 341 pooled keys
with a dense mask, so it does not save compute yet (that is Phase 3).

### 1. Main baseline: does foveation keep accuracy? (runnable now)

Full vs foveated (4 levels, radii 2/4/8, about 38 of 256 keys per query),
100 epochs, ideally 3 runs each since the gap may be under 1 point.
`run_baseline.py` runs both with seed N into `runs/full_N` and `runs/fov_N`:

```bash
python scripts/run_baseline.py --rep 1
python scripts/run_baseline.py --rep 2
python scripts/run_baseline.py --rep 3
```

Each epoch writes a checkpoint, and the runner always passes `--resume`, so
rerunning the same command after a crash or reboot continues where it
stopped. On Windows it keeps the PC from idle-sleeping. Start it in its own
terminal window, not one inside another app, so closing that app can't kill it.

### 2. Size-bias ablation (runnable now)

Tests whether the log(n) bias on pooled cells matters.

```bash
python scripts/train_cifar.py --attn foveated --no-size-bias --epochs 100 --out runs/fov_nobias_1
```

### 3. Key budget sweep: accuracy vs keys per query (runnable now)

This gives the main plot. Keys per query on the 16x16 CIFAR grid:

| levels | radii | keys/query (mean) |
|---|---|---|
| 4 | 2, 4, 8 | 38 (baseline from step 1) |
| 4 | 3, 6, 12 | 61 |
| 4 | 4, 8, 16 | 81 |
| 4 | 6, 12, 24 | 127 |
| 1 | none (full) | 256 (from step 1) |

```bash
python scripts/run_sweep.py --rep 1                       # full CLS -> runs/sweep_1/*_clsfull.*
python scripts/run_sweep.py --rep 1 --cls-view coarse     # original CLS view
```

### 4. Local-only control (needs code)

Same full-resolution fovea, with the coarse periphery removed. If foveated
beats it, the periphery helps; without it, a reviewer can argue that local
attention alone explains the result. Needs a local-only mode in
`FoveatedAttention` plus a test.

### 5. Hybrid layers (needs a flag)

Foveated early layers, full attention in the last 2 to 3. The model already
supports `foveated_layers`; `train_cifar.py` needs a `--foveated-layers`
option.

### Script improvements before the long runs (recommended)

- [x] `--seed`, so runs are repeatable and can be averaged over seeds
- [x] checkpoint and `--resume`, so a crash doesn't restart a run (tested:
      killed after epoch 1 and resumed, epoch 2 matched an uninterrupted run)
- [x] a queue (`run_queue` in `run_baseline.py`) that retries a crashed run
      and skips finished ones via `--resume`
- a summary script that reads `runs/**/*.json` and prints a table and plots

### Reporting results

`runs/` is in `.gitignore`. To share results, push the JSON logs, not the
checkpoints (`*.ckpt.pt`, about 48 MB each):

```bash
git add -f runs/*/*.json
git commit -m "Add CIFAR-100 results"
git push
```

### What CIFAR can't show

- Speed: foveated stays slower until the Phase 3 sparse kernel.
- Scale: CIFAR has only 16x16 tokens, where foveation saves the least. If
  accuracy holds here, move on to larger images and to Phase 2, which also
  fixes the off-centre fovea below.

## Known issue to fix in Phase 2

The quadtree is aligned to a fixed 2^l grid, so the fovea snaps to block
boundaries and is not centred on the query (see the (7,7) query in
`outputs/fovea_queries.png`: the full-res block is 4x4 with the query off
centre). Options: per-query shifted pools (exact but costlier), averaging two
pyramids offset by half a cell, or the soft learned falloff, which does not
need aligned rings at all.

## Experiment log

| date | run | result |
|---|---|---|
| 2026-11-05 | smoke, full, 1 epoch, MPS | test acc 10.45%, loss 4.398, 675 s |
| 2026-11-05 | smoke, foveated L4 r2-4-8, 1 epoch, MPS | test acc 7.12%, loss 4.429, 911 s |
| 2026-11-13 | speed, full, 1 epoch, RTX 5070 | test acc 9.87%, 85 s/epoch |
| 2026-11-13 | speed, foveated L4 r2-4-8, 1 epoch, RTX 5070 | test acc 7.34%, 94 s/epoch |
| 2026-11-14 | baseline seed 1, full, 100 epochs | **test acc 67.66%** (best 67.68%), loss 1.250 |
| 2026-11-14 | baseline seed 1, foveated L4 r2-4-8, 100 epochs | **test acc 65.87%** (best 66.00%), loss 1.384 |
| 2026-11-15 | baseline seed 2, full, 100 epochs | **test acc 67.47%** (best 67.57%), loss 1.261 |
| 2026-11-15 | baseline seed 2, foveated L4 r2-4-8, 100 epochs | **test acc 66.79%** (best 66.96%), loss 1.380 |
| 2026-11-16 | baseline seed 3, full, 100 epochs | **test acc 68.76%** (best 68.81%), loss 1.265 |
| 2026-11-16 | baseline seed 3, foveated L4 r2-4-8, 100 epochs | **test acc 65.86%** (best 65.91%), loss 1.419 |

The smoke runs only show that training works. They are unseeded, stop during
LR warmup, and ran with swap nearly full, so neither the accuracy gap nor the
timings are a real comparison.

Baseline, 3 seeds (final-epoch test accuracy):

| | full (256 keys/query) | foveated L4 r2-4-8 (38 keys/query) | gap |
|---|---|---|---|
| seed 1 | 67.66 | 65.87 | 1.79 |
| seed 2 | 67.47 | 66.79 | 0.68 |
| seed 3 | 68.76 | 65.86 | 2.90 |
| mean ± sd | **67.96 ± 0.70** | **66.17 ± 0.53** | **1.79 ± 1.11** |

Foveated loses about 1.8 points while using 6.8x fewer keys per query, more
than the "under 1 point" hoped for. Every foveated run finished below every
full run, but with 3 seeds the paired 95% CI on the gap is wide (-1.0 to
4.6). Foveated also has higher training loss in every seed (1.38 to 1.42 vs
1.25 to 1.27), so it fits the data less well rather than overfitting. The
gap peaks at about 5 points around epochs 20 to 30 and narrows after. Speed
is about the same (82 to 95 s/epoch), as expected while the prototype uses a
dense mask. Next: the key budget sweep (step 3) shows how much of the gap a
bigger fovea recovers, and the local-only control (step 4) whether the
periphery helps at all; the off-centre fovea (Known issue) is a likely
contributor. Curves: `runs/baseline_seeds1-3.png` (seed 1 alone:
`runs/baseline_1.png`). An earlier unseeded full run reached 68.06% at
epoch 94 before it was interrupted. Update: the gap came from the CLS
token's view, not from foveated patch attention; see the fix below.

### Fix: the CLS token only saw the coarsest level

All foveated runs, at every key budget, plateaued at a training loss of
about 1.38, against 1.25 for full attention, even at 127 keys. The common
factor was CLS: in foveated layers it saw only the 4 coarsest cells (8x8
token averages), so the classifier read the image through a 2x2 summary.
`--cls-view full` lets CLS attend to all 256 tokens; patch queries still see
38 keys. Run with `python scripts/run_clsfull.py` (seeds 1 to 3).

| date | run | result |
|---|---|---|
| 2026-11-17 | seed 1, foveated L4 r2-4-8, full CLS, 100 epochs | **test acc 67.05%** (best 67.21%), loss 1.259 |
| 2026-11-17 | seed 2, foveated L4 r2-4-8, full CLS, 100 epochs | **test acc 68.81%** (best 68.86%), loss 1.255 |
| 2026-11-17 | seed 3, foveated L4 r2-4-8, full CLS, 100 epochs | **test acc 67.44%** (best 67.57%), loss 1.279 |

| | full (256 keys) | foveated, coarse CLS | foveated, full CLS (38 keys) |
|---|---|---|---|
| seed 1 | 67.66 | 65.87 | 67.05 |
| seed 2 | 67.47 | 66.79 | 68.81 |
| seed 3 | 68.76 | 65.86 | 67.44 |
| mean ± sd | **67.96 ± 0.70** | 66.17 ± 0.53 | **67.77 ± 0.92** |

Full CLS beats coarse CLS on every seed, by 1.59 points (paired 95% CI 0.55
to 2.64). Against full attention the gap is 0.20 points and changes sign
across seeds (95% CI -3.2 to 3.6): no measurable gap with 3 seeds. Training
loss drops to full attention's level. Epoch time is unchanged (about 93 s).

### Robustness to corrupted test images

`scripts/eval_degraded.py` applies 6 corruptions at 5 severities, with
CIFAR-100-C-style parameters (re-implemented, so close to but not equal to
the official set) plus a gray occluding square. Mean over severities and 3
seeds; "kept" is mean corrupted accuracy as a share of clean accuracy.
Results: `runs/robustness_clsfull.json`.

| | clean | noise | blur | contrast | JPEG | pixelate | occlusion | mean | kept |
|---|---|---|---|---|---|---|---|---|---|
| full attention | 67.96 | 31.52 | 59.95 | 66.04 | 51.79 | 45.80 | 49.22 | 50.72 | 74.6% |
| foveated, coarse CLS | 66.17 | 29.65 | 57.78 | 64.16 | 49.53 | 41.47 | 48.07 | 48.44 | 73.2% |
| foveated, full CLS | 67.77 | 33.43 | 59.38 | 66.01 | 51.56 | 47.99 | 49.43 | 51.30 | 75.7% |

Full-CLS foveated is ahead of full attention on noise on all seeds (+1.9)
and on pixelate (+2.2, 2 of 3 seeds), level on the rest, and keeps a larger
share of its clean accuracy on all 3 seeds (+1.1 points, 95% CI -0.2 to
2.4, so not significant yet). The coarse-CLS model's weakness on pixelate
(-4.3 vs full) was the CLS bottleneck: the fix gains 6.5 points there.

### Key budget sweep (seed 1)

Final test accuracy, `runs/sweep_1/` (plot: `runs/sweep_1_clsfull.png`):

| keys/query | radii | coarse CLS | full CLS | full CLS loss |
|---|---|---|---|---|
| 38 | 2, 4, 8 | 65.87 | 67.05 | 1.259 |
| 61 | 3, 6, 12 | 66.92 | 67.32 | 1.259 |
| 81 | 4, 8, 16 | 67.73 | 67.30 | 1.262 |
| 127 | 6, 12, 24 | 66.98 | 68.27 | 1.246 |
| 256 | full attention | 67.66 | 67.66 | 1.250 |

With full CLS the curve is flat: all points are within 1.2 points, about
the seed-to-seed spread, and training loss is about 1.25 everywhere. On
CIFAR-100, 38 keys per query (15% of 256) already matches full attention,
and a bigger fovea buys nothing measurable. The 127-key point is one seed,
so it is not evidence of a real gain. The coarse-CLS curve's rise was
noise on top of the bottleneck (loss stayed about 1.38 at every budget).
All foveated runs take 91 to 93 s/epoch: no speedup until Phase 3.
