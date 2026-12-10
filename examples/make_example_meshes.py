"""Build small watertight test meshes (boolean unions of simple solids).

    python examples/make_example_meshes.py examples/
"""
import os
import sys

import numpy as np
import trimesh


def table() -> trimesh.Trimesh:
    top = trimesh.creation.box((2.0, 1.2, 0.1), trimesh.transformations.translation_matrix((0, 0, 0.825)))
    legs = [trimesh.creation.cylinder(0.06, 0.8, sections=32,
                                      transform=trimesh.transformations.translation_matrix((x, y, 0.4)))
            for x in (-0.85, 0.85) for y in (-0.45, 0.45)]
    return trimesh.boolean.union([top, *legs], engine="manifold")


def lamp() -> trimesh.Trimesh:
    base = trimesh.creation.cylinder(0.5, 0.1, sections=48,
                                     transform=trimesh.transformations.translation_matrix((0, 0, 0.05)))
    pole = trimesh.creation.cylinder(0.05, 1.4, sections=24,
                                     transform=trimesh.transformations.translation_matrix((0, 0, 0.75)))
    arm_T = trimesh.transformations.translation_matrix((0.3, 0, 1.4)) @ \
        trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0))
    arm = trimesh.creation.cylinder(0.04, 0.7, sections=24, transform=arm_T)
    shade = trimesh.creation.icosphere(3, 0.22)
    shade.apply_scale((1.0, 1.0, 0.7))
    shade.apply_translation((0.62, 0, 1.3))
    return trimesh.boolean.union([base, pole, arm, shade], engine="manifold")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    for name, fn in (("table", table), ("lamp", lamp)):
        m = fn()
        m.export(os.path.join(out, f"{name}.obj"))
        print(name, len(m.faces), "faces, watertight:", m.is_watertight)
