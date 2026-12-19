"""Extra keypoints_3d-direct landmarks for the Ava-256 wrap (inner lip + upper lash line), on top of the 74 standard + skin +
forehead-extra rows. (Module name kept from when it only held the four inner-lip points.)

Each is a FLAME vertex (the wrapped-mesh / neutral.obj topology, 3931 vertices) whose per-frame wrap target comes
straight from keypoints_3d, like the eyelid/lip points -- never from propagation:

    sapiens2 keypoints308 id -> keypoints_3d id -> FLAME vertex
    208 -> 138 -> 2784      (upper inner lip, subject right of the mouth centre / image-left in a front view)
    209 -> 139 -> 1667      (upper inner lip, subject left)
    210 -> 140 -> 2928      (lower inner lip, subject right)
    211 -> 141 -> 1826      (lower inner lip, subject left)
    212 -> 142 -> 2855      (upper inner lip, corner side, subject right)
    215 -> 145 -> 1740      (upper inner lip, corner side, subject left)
    216 -> 146 -> 2892      (lower inner lip, corner side, subject right)
    219 -> 149 -> 1789      (lower inner lip, corner side, subject left)
    + 18 upper-lash-line points (UPPER_LASH below) + 14 lower-lash-line points (LOWER_LASH below)

keypoints_3d_id = sapiens2_id - 70 (landmark_map's offset for sapiens2 ids in [70, 220)); checked on YYA788/131943,
cam 401459: keypoints_3d 138-141 reproject within 2-6 px of the sapiens2 detections 208-211 (median over all
sapiens2 70-219 points: 2.9 px), and the pairs mirror each other in neutral.obj. The sapiens2/keypoints_3d correspondence is re-checked for every mapped id by\ncheck_extra_landmark_correspondence.py.

Opt-in: nothing changes unless AVA256_INNER_LIP=1 (which also makes the nosebridge standard rows 54/57/60 keypoints_3d-direct, see
NOSEBRIDGE_DIRECT_STANDARD). When set, the rows are appended after the forehead extra row of
the live correspondence file (a separate cache, ..._POT_all_live_innerlip.json, so the default file is never touched),
i.e. at index 74 + <skin rows> + <forehead extras> + k, and a wrap target is only used on frames where keypoints_3d
has the keypoint. Propagation does not track them (keypoints_3d is per-frame ground truth).
"""
from __future__ import annotations

import contextlib
import functools
import io
import os

import numpy as np

ENV = "AVA256_INNER_LIP"
# (sapiens2 keypoints308 id, keypoints_3d id, FLAME vertex)
INNER_LIP: tuple[tuple[int, int, int], ...] = (
    (208, 138, 2784), (209, 139, 1667), (210, 140, 2928), (211, 141, 1826),   # inner lip, centre pairs (upper, lower)
    (212, 142, 2855), (215, 145, 1740), (216, 146, 2892), (219, 149, 1789),   # inner lip, corner-side pairs (upper, lower)
)
# Upper lash line, supplied by the user for the subject-left eye (image-right; sapiens2 'l_' ids 97-104, keypoints_3d 27-34) and mirrored
# to the subject-right eye (image-left; 'r_' ids 121-128). The inner ends (sapiens2 96 / 120 -> vertices 3833 / 3632) are already standard
# landmarks 71 / 65 (same vertex + keypoint) and are listed here as extras, with std 71 / 65 excluded. The user's list had "3833 to 95"; sapiens2 95
# is an eyebrow point and 3833 is std 71's vertex (sapiens2 96), so 95 was read as 96 (the user's vertices run outer->inner in the keypoints' order).
# Mirror: vertex = nearest neutral.obj vertex to the x-mirrored position; sapiens2 partner = l id + 24, i.e. the same physical position
# along the lash line (the 'r_' midpoint names are NOT the mirror of the 'l_' names: l_midpoint_1 <-> r_midpoint_2 ...; checked on all 202 neutral
# wraps' keypoints, 202/202 agree). The mirrored vertices fit their keypoints as well as the user's (mean gap 1.1-1.5 units vs 1.1-2.5).
# Several of these vertices were also pinned by a standard eyelid-line row (1175: std 16, 1343: std 17, 2383: std 34, 2494: std 36); those std rows are now excluded.
UPPER_LASH: tuple[tuple[int, int, int], ...] = (
    (96, 26, 3833), (120, 50, 3632),   # inner ends of the upper lash line (used to be std rows 71 / 65, same vertex + keypoint)
    (97, 27, 1175), (98, 28, 1344), (99, 29, 1216), (100, 30, 1340), (101, 31, 1201), (102, 32, 1218), (103, 33, 1343), (104, 34, 1331),   # user (l_)
    (121, 51, 2447), (122, 52, 2496), (123, 53, 2381), (124, 54, 2491), (125, 55, 2446), (126, 56, 2383), (127, 57, 2494), (128, 58, 2486),  # mirror (r_)
)
# Lower lash line, supplied by the user for the subject-left eye (image-right; sapiens2 'l_' ids 146-152, keypoints_3d 76-82) and mirrored to the
# subject-right eye ('r_' ids 163-169, keypoints_3d 93-99): mirrored vertex = nearest x-flipped neutral.obj vertex (0.001-0.0013 away); sapiens2 partner =
# same physical rank along the lid (outer->inner), 202/202 neutral wraps agree (l id + 17). Inner/outer ends (144/145, 161/162) get no row.
LOWER_LASH: tuple[tuple[int, int, int], ...] = (
    (146, 76, 994), (147, 77, 814), (148, 78, 827), (149, 79, 1093), (150, 80, 995), (151, 81, 991), (152, 82, 824),     # user (l_)
    (163, 93, 2358), (164, 94, 2267), (165, 95, 2276), (166, 96, 2271), (167, 97, 2359), (168, 98, 2355), (169, 99, 2277),  # mirror (r_)
)
# Left out on purpose: 97 -> 1175 (user's outer end of the upper lash line). Vertex 1175 is already pinned by standard row 16 (sapiens2 105, kp3d 35,
# 2-4 px away from kp3d 27); with both, standard landmark 16 was dropped (5.6-6.8 px) on 10/10 random YYA788 frames and on none of the 2 frames re-run without 97.
UPPER_LASH_SKIPPED: tuple[tuple[int, int, int], ...] = ()  # (97, 27, 1175) used to live here: it conflicted with std 16 until the old eyelid rows were replaced
# Not active (the user supplies the eyelid mapping): the earlier estimated outer-eyelid-line "tier A" (eyelid_mapping/outer_eyelid_mapping_v2.csv).
OUTER_EYELID_TIER_A_UNUSED: tuple[tuple[int, int, int], ...] = (
    (106, 36, 1060), (107, 37, 1217), (111, 41, 1289), (153, 83, 1151), (157, 87, 992), (159, 89, 825), (160, 90, 841),
    (130, 60, 2389), (131, 61, 2452), (135, 65, 2470), (136, 66, 2461), (170, 100, 2447), (174, 104, 2356), (176, 106, 2369), (177, 107, 2282),
)
_SKIP = {int(t) for t in os.environ.get("AVA256_INNER_LIP_SKIP", "").replace(",", " ").split()}
if os.environ.get("AVA256_LASH_REPLACES_EYELID", "1") == "0":
    _SKIP.update((96, 120))  # same vertices as the kept std rows 71 / 65
    _SKIP.add(97)  # 1175 is also std 16's vertex: with the old eyelid rows kept, row 97 made landmark 16 drop  # debug: sapiens2 ids left out of the extras
LANDMARKS: tuple[tuple[int, int, int], ...] = tuple(x for x in INNER_LIP + UPPER_LASH + LOWER_LASH if x[0] not in _SKIP)
SAPIENS2_IDS = tuple(s for s, _, _ in LANDMARKS)
KEYPOINT3D_IDS = tuple(k for _, k, _ in LANDMARKS)
VERTICES = tuple(v for _, _, v in LANDMARKS)
assert all(k == s - 70 for s, k, _ in LANDMARKS)


# Standard landmarks (landmark_map "nosebridge" group: 54, 57, 60 -> keypoints_3d 5, 2, 1) whose per-frame wrap target comes straight from
# keypoints_3d instead of from propagation, under the same opt-in switch (neutral frames already use keypoints_3d for every standard row).
NOSEBRIDGE_DIRECT_STANDARD: tuple[int, ...] = (54, 57, 60)


def direct_standard_indices() -> frozenset[int]:
    """Extra standard rows taken from keypoints_3d on every frame (empty unless enabled)."""
    return frozenset(NOSEBRIDGE_DIRECT_STANDARD) if enabled() and os.environ.get("AVA256_NOSEBRIDGE_DIRECT", "1") != "0" else frozenset()  # AVA256_NOSEBRIDGE_DIRECT=0: extras only


# The old standard eyelid-LINE rows (sapiens2 upper/lower eyelid_line points): the new lash-line extras replace them when enabled
# (AVA256_LASH_REPLACES_EYELID=0 keeps them). Rows 65 / 71 (inner ends of the upper lash line, sapiens2 120 / 96) are replaced by the identical extra rows.
EYELID_LINE_STANDARD: tuple[int, ...] = (11, 13, 15, 16, 17, 32, 33, 34, 36, 65, 71)  # row 35 (r outer end of the upper eyelid line, vertex 2437) is kept on purpose


def replaced_standard_indices() -> frozenset[int]:
    return frozenset(EYELID_LINE_STANDARD) if enabled() and os.environ.get("AVA256_LASH_REPLACES_EYELID", "1") != "0" else frozenset()


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def live_pot_name(default_name: str) -> str:
    """Live correspondence file name: the default one, or the inner-lip variant when enabled."""
    return default_name.replace(".json", "_innerlip.json") if enabled() else default_name


@functools.lru_cache(maxsize=1)
def _first_index() -> int:
    import forehead_shift
    import skin_landmarks
    with contextlib.redirect_stdout(io.StringIO()):  # assign_global_indices prints a NOTE per duplicated skin vertex
        n_skin = len(skin_landmarks.assign_global_indices())
    return skin_landmarks.NUM_STANDARD_LANDMARKS + n_skin + len(forehead_shift.EXTRA_SKIN_VERTICES)


def extra_count() -> int:
    return len(LANDMARKS) if enabled() else 0


def extra_pot_rows(faces) -> list[list[float]]:
    """Corner-exact POT rows [face, u, w] for VERTICES (same encoding as forehead_shift.extra_pot_rows)."""
    faces = np.asarray(faces)
    rows = []
    for v in VERTICES:
        f = int(np.nonzero((faces == v).any(1))[0][0])
        c = int(np.nonzero(faces[f] == v)[0][0])
        rows.append([float(f), *((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))[c]])
    return rows


def index_to_keypoint3d_id() -> dict[int, int]:
    """{correspondence row index: keypoints_3d id} of the extra rows ({} unless enabled)."""
    if not enabled():
        return {}
    first = _first_index()
    return {first + k: kp for k, kp in enumerate(KEYPOINT3D_IDS)}
