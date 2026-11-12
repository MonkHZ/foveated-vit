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
  test_attention.py  needs torch  (10 checks, all passing)
scripts/
  visualize_fovea.py   draws what queries see + cost table -> outputs/
  train_cifar.py       CIFAR-100: full / foveated / local-only, seeded, resumable
  run_queue.py         runs a list of configs, skips finished ones, resumes the rest
  queue_cifar.txt      the CIFAR experiment plan (Next steps 1-5) as a queue
  summarize.py         table + plots from runs/**/*.json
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
python scripts/run_queue.py scripts/queue_cifar.txt   # every planned CIFAR run
python scripts/summarize.py runs --plots outputs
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
- [x] Local-only control mode (`--attn local`) + tests
- [x] `--foveated-layers`, `--seed`, checkpoint/`--resume`, queue and summary scripts
- [ ] CIFAR-100: full vs foveated baseline (100 epochs; not started, see Next steps)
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

Rough estimate, not measured: under a minute per epoch, so about 1 to 2 hours
per 100-epoch run. If an epoch is much slower and the GPU is mostly idle, the
data loader is the bottleneck, so try `--workers 8`. To test the GPU and
the training loop without downloading CIFAR, add `--fake-data 5000`. Expect foveated to be
somewhat slower than full: the prototype still computes all 341 pooled keys
with a dense mask, so it does not save compute yet (that is Phase 3).

### 1. Main baseline: does foveation keep accuracy? (runnable now)

Full vs foveated (4 levels, radii 2/4/8, about 38 of 256 keys per query),
100 epochs, 3 seeds each since the gap may be under 1 point. Runs are seeded
(`--seed`, default 0) and the seed is part of the file name, so seeds don't
overwrite each other:

```bash
python scripts/train_cifar.py --attn full     --epochs 100 --seed 0 --out runs/main
python scripts/train_cifar.py --attn foveated --epochs 100 --seed 0 --out runs/main
```

On CPU, same seed gives bit-identical runs. On CUDA, expect tiny
differences between runs with the same seed (GPU kernels are not fully
deterministic), much smaller than the gap between seeds.

Each run saves a checkpoint (`<tag>.pt`) every epoch. If a run crashes or the
machine sleeps, rerun the same command with `--resume` and it continues from
the last finished epoch, with the same result as an uninterrupted run.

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
python scripts/train_cifar.py --attn foveated --levels 4 --radii 3 6 12  --epochs 100 --out runs/sweep
python scripts/train_cifar.py --attn foveated --levels 4 --radii 4 8 16  --epochs 100 --out runs/sweep
python scripts/train_cifar.py --attn foveated --levels 4 --radii 6 12 24 --epochs 100 --out runs/sweep
```

### 4. Local-only control (runnable now)

Same full-resolution fovea, with the coarse periphery removed (about 14 keys
per query instead of 38). If foveated beats it, the periphery helps; without
it, a reviewer can argue that local attention alone explains the result. The
CLS token still sees every patch at full resolution, so the model keeps one
global path.

```bash
python scripts/train_cifar.py --attn local --levels 4 --radii 2 4 8 --epochs 100 --out runs/control
```

### 5. Hybrid layers (runnable now)

Foveated early blocks, full attention in the last 2 to 3 (the CIFAR model
has 9 blocks, numbered 0 to 8):

```bash
python scripts/train_cifar.py --attn foveated --foveated-layers 0 1 2 3 4 5   --epochs 100 --out runs/hybrid
python scripts/train_cifar.py --attn foveated --foveated-layers 0 1 2 3 4 5 6 --epochs 100 --out runs/hybrid
```

### Running everything: queue and summary

`scripts/queue_cifar.txt` lists every run from steps 1 to 5 (13 runs). The
queue runner works through it, skips finished runs and resumes interrupted
ones, so after a crash or reboot just start it again:

```bash
python scripts/run_queue.py scripts/queue_cifar.txt --dry-run   # what would run
python scripts/run_queue.py scripts/queue_cifar.txt
```

Edit the file to reorder or comment out runs. To get the table (mean +- std
over seeds) and the accuracy-vs-keys and learning-curve plots:

```bash
python scripts/summarize.py runs --plots outputs
```

### Reporting results

`runs/` is in `.gitignore`. To share results, push the JSON logs. Leave out
the `.pt` checkpoints, which are about 50 MB each:

```bash
git add -f runs/**/*.json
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

The smoke runs only show that training works. They are unseeded, stop during
LR warmup, and ran with swap nearly full, so neither the accuracy gap nor the
timings are a real comparison.
