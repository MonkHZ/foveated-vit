# Foveated ViT: per-token peripheral vision for transformers

Every patch is its own fovea. A query token attends to nearby tokens at full
resolution and to farther regions through progressively coarser pooled cells,
so the whole image is covered exactly once per query, fine near and blurry far.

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
  test_attention.py  needs torch  (7 checks, all passing)
scripts/
  visualize_fovea.py   draws what queries see + cost table -> outputs/
  train_cifar.py       first experiment: foveated vs full on CIFAR-100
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
5. CLS sees all of the coarsest level. `num_levels=1` is plain full attention
   through the same code path, which is the baseline.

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

On the M4 Mac with Python 3.9 / NumPy 2.0.2, NumPy prints `divide by zero`,
`overflow` and `invalid value` warnings from matmul. The results are correct: over
2000 random products `@` matched `einsum` to within 7e-15, with no non-finite
values. The cause looks like NumPy's Accelerate build, but that isn't confirmed.

## Status

- [x] Geometry, exact-once coverage, size-bias equivalence (tested)
- [x] FoveatedAttention + FoViT written
- [x] `tests/test_attention.py` passes on the M4 Mac (torch 2.8.0)
- [x] One-epoch CIFAR-100 smoke test of both modes on MPS (see log)
- [ ] CIFAR-100: full vs foveated baseline (100 epochs; not started)
- [ ] Phase 2: learned soft falloff per head
- [ ] Phase 3: gather / block-sparse kernel for real speedups
- [ ] ImageNet-1K (DeiT-S), dense tasks, video (foveate in time too)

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

The smoke runs only show that training works. They are unseeded, stop during
LR warmup, and ran with swap nearly full, so neither the accuracy gap nor the
timings are a real comparison.
