# When should a vision transformer use peripheral context?

[One-page PDF](docs/FoViT-research-brief.pdf) · [Experiment and results](IMAGENETTE100.md) · [Implementation](scripts/imagenette100.py)

**Preliminary finding.** On Imagenette, a vision transformer that first
processed local detail and then added peripheral context scored **67.18%**
on degraded images, compared with **66.03%** for full attention. The largest
gains came from low contrast and blur. Accuracy fell on noisy and occluded
images. This is one training seed at epoch 50 of 100.

## The question

Does the order in which a model combines local detail and distant context
change how well it recognizes degraded images? In FoViT, each patch sees
nearby patches in detail and distant regions as progressively coarser
averages. The classification token can read the entire image in every block.
The delayed model restricts patch attention to local detail in blocks 1–3
and adds peripheral context in blocks 4–9. The early model uses peripheral
context in blocks 1–6 and finishes locally.

## Full Imagenette at 128 × 128

All six models trained from scratch on the same augmented batches of 9,469
images. Each evaluation used the same 3,925 validation images. Degraded
top-1 accuracy averages six synthetic corruptions at severity 3 of 5.
Deltas compare each model with full attention. Drop is clean minus degraded
accuracy. Both are in percentage points, computed before rounding.

| Model | Clean | Δ clean | Degraded | Δ degraded | Drop |
|---|---:|---:|---:|---:|---:|
| Full attention | 81.30% | 0.00 | 66.03% | 0.00 | 15.27 |
| **Delayed periphery** | **81.81%** | **+0.51** | **67.18%** | **+1.15** | **14.63** |
| Early periphery | 81.07% | -0.23 | 64.77% | -1.26 | 16.30 |
| Soft falloff | 80.05% | -1.25 | 65.16% | -0.86 | 14.89 |
| Delayed + soft | 80.61% | -0.69 | 64.25% | -1.77 | 16.36 |
| Trainable fixation | 80.87% | -0.43 | 64.79% | -1.24 | 16.08 |

**How much of the gain is specific to degradation?** Delayed periphery
started 0.51 points ahead on clean images and lost 0.64 fewer points
under degradation. Together these account for its 1.15-point advantage.
The [individual results](IMAGENETTE100.md#which-degradations-benefit) range
from +5.83 on low contrast and +3.16 on blur to −0.92 on occlusion and
−2.04 on Gaussian noise.

**What about the alternatives?** Soft falloff learns how strongly to weight
each resolution as distance increases. Combining it with delayed periphery
ranked first on degraded images at epoch 10 and last at epoch 50.
[Trainable fixation](IMAGENETTE100.md#trainable-fixation) selects one of
25 overlapping windows per image in each of five blocks. Its degraded
accuracy was within 0.02 points of its early-periphery backbone. The speed
of this learned policy remains unmeasured.

## Evidence from CIFAR-100

In the [100-epoch comparison](README.md#robustness-to-corrupted-images),
delayed periphery beat full attention on degraded images in each of three
paired seeds. Mean accuracy rose from 50.72% to 52.54% across 30 conditions.
The paired 95% t interval for the gain spans zero (−0.72 to +4.35 points).
Clean accuracy rose from 67.96% to 69.41%, and the clean-to-degraded drop
shrank by 0.37 points. The two datasets use different corruption settings.

## What would establish a timing effect?

The final block updates patches and the classification token in parallel.
Its patch outputs cannot affect the prediction, leaving six effective
peripheral blocks in the early schedule and five in the delayed schedule.
Comparing blocks 1–5 with 4–8 would equalize that count. A local-then-full
control would test whether pooling adds a benefit beyond starting locally.

The next step is to finish all three Imagenette seeds at 100 epochs, test
five severities, and quantify uncertainty across seeds and paired images.
The [saved evaluations](outputs/imagenette/full/seed-1/) include the last
matched evaluation at epoch 50 and training history through epoch 55.

**Question for discussion.** Which control would best distinguish a
robustness effect from better clean accuracy?

[Related work on peripheral vision (PerViT)](https://arxiv.org/abs/2206.06801) · [Foveal perception in TransNeXt](https://openaccess.thecvf.com/content/CVPR2024/papers/Shi_TransNeXt_Robust_Foveal_Visual_Perception_for_Vision_Transformers_CVPR_2024_paper.pdf)
