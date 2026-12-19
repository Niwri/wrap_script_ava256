"""Extra skin landmarks around the eyes (opt-in, AVA256_EXTRA_SKIN=1): FLAME vertices that are tracked like the shared skin
rows (CoTracker/RAFT propagation from the neutral frame, run_neutral_skin_propagation.py), but are Ava-256-only rows.

Supplied by the user for the subject-left eye side (x > 0 in neutral.obj, image-right in a front view):
    2135, 18, 1430, 3847, 1427, 1432, 1458, 1404, 1446, 3880, 2119
and mirrored to the other side (x-flipped neutral.obj, nearest vertex, 0.0006-0.0015 away). 22 distinct vertices, none of
them pinned by any other correspondence row.

Rows are appended AFTER every other row of the live correspondence file (standard + shared skin + forehead extra +
inner-lip/lash extras), so no existing row index moves: row index = 74 + <skin rows> + <forehead extras> +
<inner-lip extras, when AVA256_INNER_LIP=1> + k. Propagated points are stored in the landmark pack under the group
"skin_extra" (the shared "skin" group of a frame is left as it is); run_pipeline.py reads every group of the frame.
The live correspondence cache for this switch is its own file (..._xskin.json), so the default files are never touched.
"""
from __future__ import annotations

import functools
import os

import numpy as np

ENV = "AVA256_EXTRA_SKIN"
GROUP = "skin_extra"
USER_VERTICES: tuple[int, ...] = (2135, 18, 1430, 3847, 1427, 1432, 1458, 1404, 1446, 3880, 2119)
# x-flipped nearest-vertex partners of USER_VERTICES in neutral.obj (computed once; checked by mirror_of() below)
MIRROR_VERTICES: tuple[int, ...] = (3154, 337, 2567, 3674, 2564, 2569, 2596, 2545, 2583, 3741, 3146)
# chin-area skin rows added for the AllTracker experiment (this copy only): 3395/3598 = left/right of the chin, 3426 = above-left, 3487 = above-centre,
# 3654 = x-flip partner of 3426 (nearest vertex, 0.0005 away)
CHIN_VERTICES: tuple[int, ...] = (3395, 3598, 3426, 3487, 3654)
VERTICES: tuple[int, ...] = USER_VERTICES + MIRROR_VERTICES + CHIN_VERTICES
assert len(set(VERTICES)) == len(VERTICES) == 27


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def live_pot_name(name: str) -> str:
    """Live correspondence cache name with this switch's suffix added when enabled."""
    return name.replace(".json", "_xskin.json") if enabled() else name


def mirror_of(neutral_vertices: np.ndarray) -> tuple[int, ...]:
    """Recomputes MIRROR_VERTICES from neutral.obj's vertices (x-flip, nearest vertex)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(neutral_vertices)
    return tuple(int(tree.query(neutral_vertices[v] * np.array([-1.0, 1.0, 1.0]))[1]) for v in USER_VERTICES)


@functools.lru_cache(maxsize=1)
def _first_index() -> int:
    import inner_lip_landmarks
    return inner_lip_landmarks._first_index() + inner_lip_landmarks.extra_count()


def extra_count() -> int:
    return len(VERTICES) if enabled() else 0


def indices() -> list[int]:
    """Correspondence row indices of the extra skin rows ([] unless enabled)."""
    if not enabled():
        return []
    first = _first_index()
    return [first + k for k in range(len(VERTICES))]


def extra_pot_rows(faces) -> list[list[float]]:
    """Corner-exact POT rows [face, u, w] for VERTICES (same encoding as forehead_shift.extra_pot_rows)."""
    faces = np.asarray(faces)
    rows = []
    for v in VERTICES:
        f = int(np.nonzero((faces == v).any(1))[0][0])
        c = int(np.nonzero(faces[f] == v)[0][0])
        rows.append([float(f), *((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))[c]])
    return rows
