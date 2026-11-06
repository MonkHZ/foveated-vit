"""Draw what individual query tokens "see": the pyramid cells selected for them,
shaded by resolution level, and print a keys-per-query cost table.

    python scripts/visualize_fovea.py            # -> outputs/fovea_queries.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from fovit.geometry import build_geometry

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
LEVEL_COLORS = ["#c2410c", "#f59e0b", "#93c5fd", "#1e3a8a", "#0f172a"]   # fine -> coarse


def draw_query(ax, g, qi):
    qy, qx = divmod(qi, g.W)
    for k in np.where(g.mask[qi])[0]:
        rows, cols = np.where(g.member[k].reshape(g.H, g.W))
        y0, x0 = rows.min(), cols.min()
        h, w = rows.max() - y0 + 1, cols.max() - x0 + 1
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor=LEVEL_COLORS[g.key_level[k]],
                               edgecolor="white", linewidth=0.8))
    ax.plot(qx + 0.5, qy + 0.5, marker="*", color="white", markersize=10,
            markeredgecolor="black", markeredgewidth=0.6)
    ax.set_xlim(0, g.W); ax.set_ylim(g.H, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"query ({qy},{qx}): {g.mask[qi].sum()} keys of {g.N}", fontsize=9)


def main():
    os.makedirs(OUT, exist_ok=True)
    configs = [((14, 14), 3, (2.0, 5.0)), ((28, 28), 4, (2.0, 4.0, 8.0))]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.8))
    for row, ((H, W), L, radii) in zip(axes, configs):
        g = build_geometry(H, W, L, radii)
        queries = [(H // 2) * W + W // 2, 1 * W + 1, (H // 2) * W + W - 3]
        for ax, qi in zip(row, queries):
            draw_query(ax, g, qi)
        row[0].set_ylabel(f"{H}x{W} grid, {L} levels\nradii {radii}", fontsize=9)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in LEVEL_COLORS[:4]]
    fig.legend(handles, ["level 0 (1x1, full res)", "level 1 (2x2 pooled)",
                         "level 2 (4x4 pooled)", "level 3 (8x8 pooled)"],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Per-token foveation: each query covers the image exactly once", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    path = os.path.join(OUT, "fovea_queries.png")
    fig.savefig(path, dpi=150)
    print("saved", path)

    print("\nkeys per query (mean / max) vs full attention")
    print(f"{'grid':>8} {'levels':>6} {'radii':>22} {'mean':>7} {'max':>5} {'full':>6} {'ratio':>6}")
    for (H, L, radii) in [(14, 3, (2.0, 5.0)), (14, 4, (2.0, 4.0, 8.0)),
                          (16, 4, (2.0, 4.0, 8.0)), (28, 4, (2.0, 4.0, 8.0)),
                          (28, 5, (2.0, 4.0, 8.0, 16.0)), (56, 5, (2.0, 4.0, 8.0, 16.0)),
                          (56, 6, (2.0, 4.0, 8.0, 16.0, 32.0))]:
        g = build_geometry(H, H, L, radii)
        kpq = g.keys_per_query()
        print(f"{H}x{H:<5} {L:>6} {str(radii):>22} {kpq.mean():7.1f} {kpq.max():5d} "
              f"{g.N:6d} {g.N / kpq.mean():5.1f}x")


if __name__ == "__main__":
    main()
