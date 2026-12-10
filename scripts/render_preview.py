"""Quick matplotlib preview of sqpipe outputs (no OpenGL needed).

    python scripts/render_preview.py out/table_final_segmentation.ply out/table_superquadrics.ply preview.png
"""
import sys

import matplotlib
import numpy as np
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def draw(ax, m, title, elev=25, azim=-60):
    tri = m.vertices[m.faces]
    fc = m.visual.face_colors[:, :3] / 255.0
    L = np.array([0.3, -0.5, 0.8]); L /= np.linalg.norm(L)
    shade = np.clip(m.face_normals @ L, 0, 1) * 0.6 + 0.4
    ax.add_collection3d(Poly3DCollection(tri, facecolors=fc * shade[:, None], edgecolors="none"))
    lo, hi = m.bounds
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(elev, azim); ax.set_axis_off(); ax.set_title(title)


if __name__ == "__main__":
    a, b, out = sys.argv[1:4]
    fig = plt.figure(figsize=(12, 6))
    draw(fig.add_subplot(121, projection="3d"), trimesh.load(a, process=False), "segmentation")
    draw(fig.add_subplot(122, projection="3d"), trimesh.load(b, process=False), "superquadrics")
    plt.tight_layout(); plt.savefig(out, dpi=80)
