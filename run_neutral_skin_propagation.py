#!/usr/bin/env python3
"""Ava-256 counterpart to wrap_script_facescape/run_neutral_skin_propagation.py
-- propagates every landmark (0-106, minus 2/9) from a capture's neutral
frame to every other frame in that capture, via RAFT/CoTracker, using
per-landmark automatic camera selection (camera_selection.py) instead of
FaceScape's hardcoded per-group camera lists.

decoder/frame_list.csv groups a capture's frames into temporally-disjoint
segments (different sentences/expressions). Division of labor: within the
neutral frame's own segment, genuine CoTracker multi-frame video tracking
(query at the neutral frame's actual position in that segment's clip, not
forced to t=0). For every other segment (no continuous motion path from the
neutral frame), one RAFT dense-flow hop from the neutral image to that
segment's first frame seeds a pixel position, then CoTracker chains the rest
of that segment from there.

On success, writes the capture's own label_tracker status unlabeled ->
"unreviewed" directly (no prior explicit "unlabeled" write -- the implicit
default already satisfies that transition's guard).

Usage:
    python3 run_neutral_skin_propagation.py <CAPTURE_ID> [--ava256-data-root ...]
        [--min-cameras-per-landmark 5] [--angle-threshold-deg 80.0]
        [--segments SEG_ID ...] [--frame-stride N] [--max-frames-per-segment N] [--dry-run]
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import landmark_map
import landmark_store
import mesh_utils
import camera_utils
import camera_selection
import dynamic_transform
import forehead_shift
from label_tracker_ava256 import Ava256LabelTracker, ensure_label_tracker_file
from run_pipeline import run_pipeline as wrap_pipeline, DEFAULTS as PIPELINE_DEFAULTS, _load_wrap_script


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


from torchvision.models.optical_flow import raft_large, Raft_Large_Weights  # noqa: E402
# ^ a normally-installed package import, not FaceView/co-tracker-path-dependent
# -- unlike triangulate.py/cotracker.predictor below, safe at module scope.

RAFT_WEIGHTS = Raft_Large_Weights.DEFAULT
RAFT_DOWNSCALE = 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NEUTRAL_SEG_ID = "EXP_neutral_peak"

DEFAULTS = dict(PIPELINE_DEFAULTS)  # ava256_data_root/landmark_root/output_root/label_tracker_path/
                                     # ava256_mesh_topology_path/wrap_script_path/template_pot_path
# Local, self-contained copy (stripped of the get_settings/backend.app.core.config
# dependency the original wrap_script/triangulate.py only needed for its own
# unused keypoint_to_3d()/main() -- see triangulate.py's own module docstring).
# No longer needs FaceView/ on sys.path at all as a result -- that was the
# only reason a faceview_root/FACEVIEW_ROOT dependency existed here.
DEFAULTS["triangulate_script_path"] = SCRIPT_DIR / "triangulate.py"
# Local git clone (see HANDOFF.md) rather than reaching into FaceView/co-tracker/
# -- self-containment, same as every other consolidated dependency in this
# directory. Checkpoint lives under the shared models/ root instead of inside
# the clone itself (matches SAM/U2Net/RAFT's own convention: code goes in the
# repo, weights get handed off separately via scp -- see HANDOFF.md).
DEFAULTS["cotracker_root"] = SCRIPT_DIR / "co-tracker"
DEFAULTS["cotracker_checkpoint_path"] = Path("/scratch/ondemand32/irwinngo/models/scaled_offline.pth")
DEFAULTS["raft_checkpoint_path"] = Path("/scratch/ondemand32/irwinngo/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth")


# --- lazy, path-configurable imports -----------------------------------------
#
# cotracker.predictor needs cotracker_root on sys.path BEFORE it's importable,
# for its own internal `from cotracker.models... import ...`. Since it's a
# CLI flag (not a fixed module-level constant), this can't be a plain
# top-of-file import (which would run before argparse parses that flag) --
# loaded lazily instead, the first time it's actually needed. triangulate.py
# no longer needs this treatment at all (see its own DEFAULTS comment above).

def load_triangulate_point(triangulate_script_path: Path):
    module = _load_module("wrap_script_triangulate", Path(triangulate_script_path))
    return module.triangulate_point


def load_cotracker_model(cotracker_root: Path, checkpoint_path: Path):
    cotracker_root = str(cotracker_root)
    if cotracker_root not in sys.path:
        sys.path.append(cotracker_root)
    from cotracker.predictor import CoTrackerPredictor
    model = CoTrackerPredictor(checkpoint=str(checkpoint_path))
    return model.to(DEVICE)


def load_raft_model(checkpoint_path: Path):
    model = raft_large(weights=None)
    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE).eval()
    return model


# --- frame_list.csv / segments -----------------------------------------------

def read_segments(actor_dir: Path) -> dict[str, list[str]]:
    """seg_id -> ordered list of zero-padded 6-digit frame_ids, in
    frame_list.csv's own row order (already ascending within a segment)."""
    path = actor_dir / "decoder" / "frame_list.csv"
    segments: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seg_id = row["seg_id"]
            frame_id = row["frame_id"].strip().zfill(6)
            segments.setdefault(seg_id, []).append(frame_id)
    return segments


# --- RAFT / CoTracker tracking (adapted from wrap_script_facescape's own) ---

def _raft_flow(model, img0: np.ndarray, img1: np.ndarray) -> np.ndarray:
    h, w = img0.shape[:2]
    t0 = torch.from_numpy(img0).permute(2, 0, 1)[None].to(DEVICE)
    t1 = torch.from_numpy(img1).permute(2, 0, 1)[None].to(DEVICE)
    t0, t1 = RAFT_WEIGHTS.transforms()(t0, t1)
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        t0 = torch.nn.functional.pad(t0, (0, pad_w, 0, pad_h), mode="replicate")
        t1 = torch.nn.functional.pad(t1, (0, pad_w, 0, pad_h), mode="replicate")
    with torch.no_grad():
        flow_predictions = model(t0, t1)
    flow = flow_predictions[-1][0, :, :h, :w]
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return flow.detach().cpu().numpy()


def _sample_flow_bilinear(flow: np.ndarray, x: float, y: float) -> tuple[float, float]:
    h, w = flow.shape[1], flow.shape[2]
    x = min(max(x, 0.0), w - 1.0)
    y = min(max(y, 0.0), h - 1.0)
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    wx, wy = x - x0, y - y0
    top = flow[:, y0, x0] * (1 - wx) + flow[:, y0, x1] * wx
    bot = flow[:, y1, x0] * (1 - wx) + flow[:, y1, x1] * wx
    dx, dy = top * (1 - wy) + bot * wy
    return float(dx), float(dy)


def raft_hop(model, img0: np.ndarray, img1: np.ndarray, seeds: dict[int, tuple[float, float]]) -> dict[int, tuple[np.ndarray, float]]:
    """Single dense-flow hop from img0 to img1, sampled at each seed's img0
    position. Visibility always 1.0 (RAFT has no occlusion signal)."""
    if not seeds:
        return {}
    orig_h, orig_w = img0.shape[:2]
    small_w = max(8, round(orig_w * RAFT_DOWNSCALE))
    small_h = max(8, round(orig_h * RAFT_DOWNSCALE))
    scale_x, scale_y = small_w / orig_w, small_h / orig_h
    img0_small = np.array(Image.fromarray(img0).resize((small_w, small_h), Image.BILINEAR))
    img1_small = np.array(Image.fromarray(img1).resize((small_w, small_h), Image.BILINEAR))
    flow = _raft_flow(model, img0_small, img1_small)
    result: dict[int, tuple[np.ndarray, float]] = {}
    for idx, (x, y) in seeds.items():
        dx_small, dy_small = _sample_flow_bilinear(flow, x * scale_x, y * scale_y)
        dx, dy = dx_small / scale_x, dy_small / scale_y
        result[idx] = (np.array([x + dx, y + dy], dtype=np.float64), 1.0)
    return result


def cotracker_track_clip(
    model: CoTrackerPredictor,
    frames: list[np.ndarray],
    query_t: int,
    seeds: dict[int, tuple[float, float]],
) -> dict[int, dict[int, tuple[np.ndarray, float]]]:
    """Tracks every seeded point (at frame index query_t) across the WHOLE
    clip (bidirectional -- CoTracker's scaled_offline checkpoint supports an
    arbitrary query frame, not just t=0). Returns
    {frame_index: {landmark_idx: (xy, visibility)}} for every frame in the
    clip (including query_t itself, trivially ~equal to the seed)."""
    if not seeds or not frames:
        return {}
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    frames = [f[:h, :w] for f in frames]
    video = np.stack(frames, axis=0)
    video_tensor = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(DEVICE)
    global_indices = list(seeds.keys())
    query_tensor = torch.tensor(
        [[float(query_t), seeds[idx][0], seeds[idx][1]] for idx in global_indices],
        dtype=torch.float32, device=DEVICE,
    )[None]
    with torch.no_grad():
        # backward_tracking=True: the neutral frame's own segment query_t can
        # sit anywhere in that segment's clip (wherever the neutral frame
        # falls in frame_list.csv order), so frames BEFORE query_t need
        # backward tracking too -- CoTrackerPredictor.forward() defaults to
        # forward-only (False), which would silently drop every frame before
        # query_t otherwise. A no-op cost for the query_t=0 (RAFT-seeded
        # other-segment) case, so left on unconditionally rather than
        # threading a second parameter through every caller.
        pred_tracks, pred_visibility = model(video_tensor, queries=query_tensor, backward_tracking=True)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    tracks = pred_tracks[0].detach().cpu().numpy()  # (T, N, 2)
    visibility = pred_visibility[0].detach().cpu().numpy()  # (T, N)

    result: dict[int, dict[int, tuple[np.ndarray, float]]] = {}
    for t in range(tracks.shape[0]):
        result[t] = {
            global_idx: (tracks[t, i], float(visibility[t, i]))
            for i, global_idx in enumerate(global_indices)
        }
    return result


# --- locking -----------------------------------------------------------------

@contextlib.contextmanager
def _capture_propagation_lock(landmark_root: Path, capture_id: str):
    lock_dir = landmark_root / capture_id
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_dir / ".propagation.lock", "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        yield False
        return
    try:
        yield True
    finally:
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


# --- output --------------------------------------------------------------------

def group_for_index(index: int) -> str:
    import extra_skin_landmarks  # opt-in extra skin rows (AVA256_EXTRA_SKIN=1) get their own group: the shared "skin" one is untouched
    if index in extra_skin_landmarks.indices():
        return extra_skin_landmarks.GROUP
    if index >= landmark_map.NUM_STANDARD_LANDMARKS:
        return "skin"
    return landmark_map.group_for_standard_index(index) or "other"


def is_in_bounds_px(x: float, y: float, width: int, height: int) -> bool:
    return 0.0 < x < width and 0.0 < y < height


def write_frame_outputs(
    landmark_root: Path,
    capture_id: str,
    frame_id: str,
    neutral_frame_id: str,
    segment_id: str,
    points_by_group: dict[str, list[dict]],
    dry_run: bool,
) -> None:
    """Records every landmark group of the frame in the capture's single landmarks.jsonl (landmark_store.py),
    in one locked append, instead of one <group>_<frame>.json file per group."""
    payloads = {
        group: {
            "capture_id": capture_id,
            "frame_id": frame_id,
            "neutral_frame_id": neutral_frame_id,
            "segment_id": segment_id,
            "group": group,
            "points": points,
        }
        for group, points in points_by_group.items() if points
    }
    if dry_run or not payloads:
        return
    landmark_store.LandmarkStore(landmark_root, capture_id).put_frame(frame_id, payloads)


# --- main propagation ----------------------------------------------------------

# Face masks written before this time (epoch seconds, 2026-09-30 05:12) were made
# by older code (forced ear/nose regions, no scan mask, every camera voting
# with a fixed >= 8 votes threshold, or the front cameras' strict majority
# without the >= 3 agreeing cameras alternative) and are regenerated.
MASK_CODE_CUTOFF = 1790759566
MASK_FILES = ("face_ray_mask.json", "face_ray_mask_included.json", "scan_face_mask_included.json",
              "landmark_filter.json")


def face_masks_current(output_dir: Path) -> bool:
    """All three mask files exist and none predates MASK_CODE_CUTOFF."""
    return all((output_dir / name).exists() and (output_dir / name).stat().st_mtime >= MASK_CODE_CUTOFF
               for name in MASK_FILES)


def ensure_capture_face_mask(capture_id: str, *, force: bool = False, dry_run: bool = False, **wrap_kwargs) -> bool:
    """The capture's face mask, computed once here so run_pipeline.py (the
    wrap side) never needs a GPU:
      1. wrap the neutral frame again WITH its skin landmarks (static
         facescape_mask.txt, no label change) for a tighter fit, then
      2. run SAM once per camera (nosebridge prompt) and, from those masks,
         vote faces on that wrap -> <out>/<capture>/<neutral>/face_ray_mask.json
         (excluded faces, what Wrap's FaceMask node reads) +
         face_ray_mask_included.json, and on the neutral frame's scan
         (kinematic_tracking) -> scan_face_mask_included.json, and the
         SAM landmark filter (landmark_sam_filter.py, same rule as
         Nersemble's) -> landmark_filter.json, whose dropped indices
         run_pipeline.py leaves out of every frame's correspondence map.
    Skips when all mask files exist and are newer than MASK_CODE_CUTOFF,
    unless force; older masks (made by the previous code) are regenerated.
    wrap_kwargs are run_pipeline()'s keyword arguments (roots,
    template/checkpoint paths)."""
    import neutral_frame as neutral_frame_module
    import face_ray_masking_ava256
    import face_ray_masking_ava256_mesh

    ava256_data_root = Path(wrap_kwargs["ava256_data_root"])
    ava256_output_root = Path(wrap_kwargs["ava256_output_root"])
    ava256_landmark_root = Path(wrap_kwargs["ava256_landmark_root"])
    actor_dir = mesh_utils.resolve_capture_dir(ava256_data_root, capture_id)
    neutral_frame_id = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, ava256_landmark_root)["frame_id"]
    output_dir = ava256_output_root / capture_id / neutral_frame_id
    mask_path = output_dir / "face_ray_mask.json"

    if face_masks_current(output_dir) and not force:
        print(f"NOTE: {capture_id} already has current face masks ({output_dir}) -- skipping (use --force to recompute)")
        return True
    if mask_path.exists():
        print(f"{capture_id}: face masks missing or older than the current mask code -- regenerating")
    if dry_run:
        print(f"[dry-run] {capture_id}: would re-wrap neutral {neutral_frame_id} with its skin landmarks, "
              f"then run face ray masking -> {mask_path}")
        return True

    # 1) Second neutral wrap: skin landmarks on, static mask, label untouched.
    print(f"{capture_id}: mask step 1/2 -- re-wrapping neutral {neutral_frame_id} with its skin landmarks")
    wrap_pipeline(capture_id, **wrap_kwargs, include_skin=True, use_face_ray_masking=False,
                  mark_unconfirmed=False, force=True)
    wrapped_mesh_path = output_dir / "wrapped_mesh.obj"

    # 2) Face ray masking on that wrap, in real-world scale.
    print(f"{capture_id}: mask step 2/2 -- face ray masking on {wrapped_mesh_path}")
    face_ray_masking_ava256.WRAP_SCRIPT_DIR = Path(wrap_kwargs["wrap_script_dir"])
    face_ray_masking_ava256.FACESCAPE_MASK_PATH = Path(wrap_kwargs["facescape_mask_path"])
    face_ray_masking_ava256.SAM_CHECKPOINT_PATH = Path(wrap_kwargs["sam_checkpoint_path"]) if wrap_kwargs.get("sam_checkpoint_path") else None
    face_ray_masking_ava256.U2NET_CHECKPOINT_PATH = Path(wrap_kwargs["u2net_checkpoint_path"]) if wrap_kwargs.get("u2net_checkpoint_path") else None

    mesh = trimesh.load(str(wrapped_mesh_path), process=False)
    transform_params = dynamic_transform.load_params(dynamic_transform.params_path(ava256_output_root, capture_id))
    verts_world = dynamic_transform.untransform(np.asarray(mesh.vertices, dtype=np.float64), transform_params)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    _wrap_mesh_fn, default_neutral_mesh_path, _wrap_script_module = _load_wrap_script(Path(wrap_kwargs["wrap_script_path"]))
    extended_pot_path = mesh_utils.build_live_extended_pot(Path(wrap_kwargs["template_pot_path"]), default_neutral_mesh_path)
    with Path(extended_pot_path).open("r", encoding="utf-8") as f:
        pot_rows_by_index = dict(enumerate(json.load(f)))
    camera_ids = camera_utils.load_all_camera_ids(actor_dir)
    camera_params = {cid: camera_utils.load_camera(actor_dir, cid) for cid in camera_ids}

    front_cams, right_cams, left_cams = face_ray_masking_ava256.classify_front_right_left(
        verts_world, faces, pot_rows_by_index, camera_ids, camera_params,
    )
    # One SAM pass (nosebridge prompt, standard index 57 on this wrap) on the
    # FRONT cameras only -- the only ones that vote -- shared by the wrap mask
    # and the scan mask.
    front_ids = [c for c in camera_ids if c in front_cams]
    print(f"{capture_id}: {len(front_ids)} front camera(s) vote: {front_ids}")
    # SAM prompt: nosebridge + lip corners + eyebrow ends + ears on this wrap
    # (face_ray_masking_ava256_mesh.SAM_PROMPT_INDICES); eyebrows / ears only
    # where the neutral frame's keypoints_3d has them.
    prompt_kp_ids = set(mesh_utils.keypoints_3d_by_id(actor_dir, neutral_frame_id))
    print(f"{capture_id}: SAM prompt landmarks {face_ray_masking_ava256_mesh.sam_prompt_indices(prompt_kp_ids)}")
    sam_masks = face_ray_masking_ava256_mesh.compute_sam_masks(
        actor_dir, neutral_frame_id, front_ids, camera_params,
        face_ray_masking_ava256_mesh.sam_prompt_xyz(verts_world, faces, pot_rows_by_index, prompt_kp_ids),
    )
    included = face_ray_masking_ava256.compute_face_ray_mask(
        verts_world, faces, actor_dir, neutral_frame_id, camera_ids, camera_params,
        front_cams, right_cams, left_cams, pot_rows_by_index=pot_rows_by_index,
        precomputed_masks=sam_masks,
    )
    # Forehead slope filter (forehead_filter.py): forehead-band faces that bulge forward onto the hair on this
    # wrap leave the mask; the skin targets on their vertices are dropped with the landmark filter below.
    import forehead_filter
    forehead = forehead_filter.flag_faces(verts_world, faces, included)
    included = sorted(set(int(f) for f in included) - set(forehead["removed"]))
    scan_verts_world, scan_faces = mesh_utils.build_world_mesh(
        actor_dir, neutral_frame_id, Path(wrap_kwargs["ava256_mesh_topology_path"]),
    )
    scan_included = face_ray_masking_ava256_mesh.vote_faces(scan_verts_world, scan_faces, sam_masks, camera_params)

    # SAM landmark filter on this neutral frame (landmark_sam_filter.py), over
    # every used landmark: standard ones at their keypoints_3d position when
    # the neutral frame has it, otherwise -- and for skin rows -- at their
    # position on this (skin-augmented) wrap, which is exactly where
    # propagation seeds them (e.g. ears 1/4/14 have no keypoints_3d on most
    # frames, but every expression frame uses their propagated positions).
    import landmark_sam_filter
    kp_by_id = mesh_utils.keypoints_3d_by_id(actor_dir, neutral_frame_id)
    targets = {}
    for i in landmark_map.used_landmark_indices(len(pot_rows_by_index)):
        kp_id = landmark_map.keypoints_3d_id_for_index(i)
        if kp_id is not None and kp_id in kp_by_id:
            targets[i] = np.asarray(kp_by_id[kp_id], dtype=np.float64)
        else:
            targets[i] = mesh_utils.pot_row_world_xyz(verts_world, faces, pot_rows_by_index[i])
    landmark_filter = landmark_sam_filter.compute_landmark_filter(
        targets, sam_masks, camera_params, scan_verts_world, scan_faces)
    forehead_rows = forehead_filter.targets_on_removed(
        [pot_rows_by_index[i] for i in range(len(pot_rows_by_index))], faces, forehead["removed"])
    landmark_filter = forehead_filter.merge_into_landmark_filter(landmark_filter, forehead, forehead_rows)
    print(f"{capture_id}: {forehead_filter.summary(forehead, forehead_rows)}")
    print(f"{capture_id}: landmark filter kept {len(landmark_filter['kept'])}, dropped "
          f"{len(landmark_filter['dropped'])}: {landmark_filter['dropped']}")
    # Free SAM/U2Net before anything else wants the GPU.
    face_ray_masking_ava256._bg_segmenter = None
    face_ray_masking_ava256._face_segmenter = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Wrap's FaceMask (SelectPolygons) node reads the EXCLUDED set.
    excluded = sorted(set(range(faces.shape[0])) - set(included))
    meta = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "mask_code_cutoff": MASK_CODE_CUTOFF,
            "neutral_frame": neutral_frame_id, "cameras": sorted(sam_masks),
            # Front/right/left split on this neutral wrap -- shared by every
            # expression's mask + filter (ensure_segment_masks).
            "front_cameras": sorted(front_cams), "right_cameras": sorted(right_cams), "left_cameras": sorted(left_cams),
            "vote_rule": f"front cameras, > {face_ray_masking_ava256.AGREEMENT_FRACTION:.0%} or >= "
                         f"{face_ray_masking_ava256.MIN_AGREEING_CAMERAS} of those seeing a face",
            "wrap_faces_included": len(included), "scan_faces_included": len(scan_included), "scan_faces_total": int(scan_faces.shape[0]),
            "forehead_faces_removed": len(forehead["removed"]), "forehead_targets_dropped": forehead_rows}
    for name, data in (("face_ray_mask.json", excluded), ("face_ray_mask_included.json", sorted(included)),
                       ("scan_face_mask_included.json", scan_included),
                       (landmark_sam_filter.LANDMARK_FILTER_NAME, landmark_filter), ("face_masks_meta.json", meta)):
        tmp_path = output_dir / f"{name}.tmp"
        tmp_path.write_text(json.dumps(data), encoding="utf-8")
        tmp_path.replace(output_dir / name)
    print(f"DONE {capture_id}: face mask {mask_path} ({len(included)} included, {len(excluded)} excluded faces); "
          f"scan face mask {len(scan_included)}/{scan_faces.shape[0]} scan faces")
    return True


_raft_for_segment_masks = None  # loaded on first use (process_capture frees its own RAFT before the masks)
# The checkpoint it loads: process_capture() sets this from its raft_checkpoint_path (--raft-checkpoint-path,
# passed by run_neutral_propagation*.sh), so the segment-mask frame choice uses the same model file as propagation.
_raft_checkpoint_for_segment_masks = DEFAULTS["raft_checkpoint_path"]


def closest_segment_frame_to_neutral(actor_dir: Path, neutral_frame_id: str, candidates: list[str],
                                     front_ids: list[str], camera_params: dict) -> tuple[str, str]:
    """(frame_id, how): the candidate frame closest to the neutral frame, by the
    same test as Nersemble's expression masks (wrap_script/run_neutral_cotracker_
    propagation.py: closest_scan_frame_to_neutral / _find_anchor_frame): RAFT
    flow neutral -> frame and back, sampled at the neutral frame's standard
    landmarks (keypoints_3d, projected), on the neutral frame's most frontal
    front camera; the frame whose worst point has the smallest round-trip
    error wins. Falls back to the first candidate ("first") when there is only
    one, or no camera / image / landmark to test with."""
    global _raft_for_segment_masks
    if len(candidates) <= 1:
        return candidates[0], "first"
    kp = mesh_utils.keypoints_3d_by_id(actor_dir, neutral_frame_id)
    pts = {i: np.asarray(kp[k], dtype=np.float64) for i, k in landmark_map.STANDARD_INDEX_TO_KEYPOINT3D_ID.items() if k in kp}
    if not all(i in pts for i in (*dynamic_transform.BROW_INDICES, dynamic_transform.CHIN_INDEX, *dynamic_transform.OUTER_EYE_CORNERS)):
        return candidates[0], "first (neutral keypoints_3d incomplete)"
    R, _, _ = dynamic_transform._face_frame(pts)
    brow = np.mean([pts[i] for i in dynamic_transform.BROW_INDICES], axis=0)

    def frontalness(cam_id: str) -> float:
        v = camera_utils.camera_center_world(camera_params[cam_id][1]) - brow
        return float(v @ R[2] / np.linalg.norm(v))

    neutral_img, cam = None, None
    for cam_id in sorted(front_ids, key=frontalness, reverse=True):
        try:
            neutral_img = camera_utils.load_image(actor_dir, cam_id, neutral_frame_id)
            cam = cam_id
            break
        except (KeyError, FileNotFoundError):
            continue
    if cam is None:
        return candidates[0], "first (no neutral image)"
    K, Rt = camera_params[cam]
    h, w = neutral_img.shape[:2]
    small_w, small_h = max(8, round(w * RAFT_DOWNSCALE)), max(8, round(h * RAFT_DOWNSCALE))
    sx, sy = small_w / w, small_h / h
    query = camera_utils.project_points(np.stack(list(pts.values())), K, Rt) * [sx, sy]
    query = query[(query[:, 0] >= 0) & (query[:, 0] < small_w) & (query[:, 1] >= 0) & (query[:, 1] < small_h)]
    if not len(query):
        return candidates[0], "first (no landmark in view)"
    if _raft_for_segment_masks is None:
        _raft_for_segment_masks = load_raft_model(_raft_checkpoint_for_segment_masks)
    small = lambda img: np.array(Image.fromarray(img).resize((small_w, small_h), Image.BILINEAR))  # noqa: E731
    n_small = small(neutral_img)
    errors: dict[str, float] = {}
    for frame_id in candidates:
        try:
            f_small = small(camera_utils.load_image(actor_dir, cam, frame_id))
        except (KeyError, FileNotFoundError):
            continue
        fwd = _raft_flow(_raft_for_segment_masks, n_small, f_small)
        bwd = _raft_flow(_raft_for_segment_masks, f_small, n_small)
        worst = 0.0
        for x, y in query:
            dx, dy = _sample_flow_bilinear(fwd, x, y)
            bx, by = _sample_flow_bilinear(bwd, x + dx, y + dy)
            worst = max(worst, float(np.hypot(dx + bx, dy + by)))
        errors[frame_id] = worst
    if not errors:
        return candidates[0], "first (no candidate image)"
    best = min(errors, key=errors.get)
    return best, f"raft_closest (cam {cam}, round-trip {errors[best] / RAFT_DOWNSCALE:.1f} px)"


def ensure_segment_masks(capture_id: str, *, segments_filter: list[str] | None = None, force: bool = False,
                         dry_run: bool = False, **wrap_kwargs) -> dict[str, list[int]]:
    """Per-expression face mask + SAM landmark filter, built the same way as
    the neutral frame's (ensure_capture_face_mask), on each segment's mask frame
    (the segment's propagated frame closest to the neutral frame, see
    closest_segment_frame_to_neutral; the neutral frame is excluded; --segments restricts):
      1. wrap that frame with its skin landmarks and the static
         facescape_mask.txt (no landmark filter, no label change) -- the
         bootstrap wrap the mask is voted on, like the neutral's second wrap;
      2. run ONE SAM pass (prompted at that frame's own nosebridge, 57) on
         the capture's NEUTRAL-frame front cameras (face_masks_meta.json) --
         the same cameras for every expression, not re-classified per frame;
      3. vote FLAME faces on that wrap (face_ray_masking_ava256.
         compute_face_ray_mask) -> face_ray_mask_<seg_id>.json (excluded
         faces, Wrap's FaceMask input) + face_ray_mask_<seg_id>_included.json;
      4. from the same SAM masks, the landmark filter on that frame's targets
         (run_pipeline._build_propagated_target_correspondence, incl. its
         per-frame keypoints_3d gate) and its kinematic_tracking mesh ->
         landmark_filter_<seg_id>.json;
      5. the frame is wrapped again with that mask and filter (it is a real frame of the
         segment, not just an input to them).
    All stored with the neutral frame's outputs; run_pipeline.py uses them for
    every non-neutral frame of the segment. Existing segment outputs are kept
    unless force. Needs the capture's neutral face masks first (the dynamic
    transform, neutral wrap and its camera classification). Returns {seg_id: dropped landmark indices}."""
    import forehead_filter
    import face_ray_masking_ava256
    import face_ray_masking_ava256_mesh
    import landmark_sam_filter
    import neutral_frame as neutral_frame_module
    from run_pipeline import _build_propagated_target_correspondence

    ava256_data_root = Path(wrap_kwargs["ava256_data_root"])
    ava256_output_root = Path(wrap_kwargs["ava256_output_root"])
    ava256_landmark_root = Path(wrap_kwargs["ava256_landmark_root"])
    actor_dir = mesh_utils.resolve_capture_dir(ava256_data_root, capture_id)
    neutral_frame_id = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, ava256_landmark_root)["frame_id"]
    output_dir = ava256_output_root / capture_id / neutral_frame_id

    segments = read_segments(actor_dir)
    if segments_filter:
        segments = {seg: frames for seg, frames in segments.items() if seg in segments_filter}
    landmark_frames = landmark_store.LandmarkStore(ava256_landmark_root, capture_id)
    todo = {}
    for seg_id, frames in segments.items():
        outputs = (landmark_sam_filter.segment_filter_path(output_dir, seg_id),
                   landmark_sam_filter.segment_face_mask_path(output_dir, seg_id))
        if all(p.exists() for p in outputs) and not force:
            continue
        # Candidates: the segment's frames with propagated landmarks; the one
        # closest to the neutral frame is picked below (closest_segment_frame_to_neutral).
        candidates = [f for f in frames
                      if f != neutral_frame_id and landmark_frames.has_frame(f)]
        if candidates:
            todo[seg_id] = candidates
    if not todo:
        print(f"NOTE: {capture_id}: per-segment face masks / landmark filters up to date (or no propagated frames)")
        return {}
    if dry_run:
        print(f"[dry-run] {capture_id}: would build face masks + landmark filters for {len(todo)} segment(s) "
              "on their first frame")
        return {}

    face_ray_masking_ava256.WRAP_SCRIPT_DIR = Path(wrap_kwargs["wrap_script_dir"])
    face_ray_masking_ava256.FACESCAPE_MASK_PATH = Path(wrap_kwargs["facescape_mask_path"])
    face_ray_masking_ava256.SAM_CHECKPOINT_PATH = Path(wrap_kwargs["sam_checkpoint_path"]) if wrap_kwargs.get("sam_checkpoint_path") else None
    face_ray_masking_ava256.U2NET_CHECKPOINT_PATH = Path(wrap_kwargs["u2net_checkpoint_path"]) if wrap_kwargs.get("u2net_checkpoint_path") else None
    camera_ids = camera_utils.load_all_camera_ids(actor_dir)
    camera_params = {cid: camera_utils.load_camera(actor_dir, cid) for cid in camera_ids}
    transform_params = dynamic_transform.load_params(dynamic_transform.params_path(ava256_output_root, capture_id))
    _wrap_mesh_fn, default_neutral_mesh_path, _mod = _load_wrap_script(Path(wrap_kwargs["wrap_script_path"]))
    extended_pot_path = mesh_utils.build_live_extended_pot(Path(wrap_kwargs["template_pot_path"]), default_neutral_mesh_path)
    with Path(extended_pot_path).open("r", encoding="utf-8") as f:
        pot_rows = json.load(f)
    pot_rows_by_index = dict(enumerate(pot_rows))

    # The neutral frame's camera classification, shared by every expression.
    meta_path = output_dir / "face_masks_meta.json"
    if not meta_path.exists():
        raise RuntimeError(f"no neutral face masks for {capture_id} ({meta_path}) -- ensure_capture_face_mask first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Masks made before the classification was stored: their SAM cameras ARE
    # the neutral front cameras (minus any without an image).
    front_cams = set(meta.get("front_cameras") or meta["cameras"])
    right_cams, left_cams = set(meta.get("right_cameras", [])), set(meta.get("left_cameras", []))
    front_ids = [c for c in camera_ids if c in front_cams]
    print(f"{capture_id}: expressions use the neutral frame's {len(front_ids)} front camera(s): {front_ids}")

    # Each segment's mask frame: the candidate closest to the neutral frame
    # (RAFT forward-backward round trip, like Nersemble's expression masks).
    selection: dict[str, tuple[str, str, int]] = {}
    for seg_id, candidates in list(todo.items()):
        frame_id, how = closest_segment_frame_to_neutral(actor_dir, neutral_frame_id, candidates, front_ids, camera_params)
        selection[seg_id] = (frame_id, how, len(candidates))
        todo[seg_id] = frame_id
        print(f"{capture_id}/{seg_id}: mask frame {frame_id} ({how}, {len(candidates)} candidate(s))")

    def write_json(name: str, data) -> None:
        tmp_path = output_dir / f"{name}.tmp"
        tmp_path.write_text(json.dumps(data), encoding="utf-8")
        tmp_path.replace(output_dir / name)

    written: dict[str, list[int]] = {}
    for seg_id, frame_id in todo.items():
        tag = f"{capture_id}/{seg_id} (first frame {frame_id})"
        # 1) Bootstrap wrap of the segment's first frame: skin on, static mask.
        print(f"{tag}: wrapping with the static mask for its face mask")
        wrap_pipeline(capture_id, **wrap_kwargs, frame_id_override=frame_id, include_skin=True,
                      use_face_ray_masking=False, mark_unconfirmed=False, force=True)
        wrapped_mesh_path = ava256_output_root / capture_id / frame_id / "wrapped_mesh.obj"
        if not wrapped_mesh_path.exists():
            print(f"FAIL {tag}: bootstrap wrap missing ({wrapped_mesh_path}) -- no face mask / filter")
            continue
        mesh = trimesh.load(str(wrapped_mesh_path), process=False)
        verts_world = dynamic_transform.untransform(np.asarray(mesh.vertices, dtype=np.float64), transform_params)
        faces = np.asarray(mesh.faces, dtype=np.int64)

        # 2) One SAM pass on the neutral frame's front cameras, prompted at this
        #    frame's own nosebridge, lip corners, eyebrow ends and ears
        #    (face_ray_masking_ava256_mesh.SAM_PROMPT_INDICES; eyebrows / ears
        #    only where this frame's keypoints_3d has them).
        prompt_kp_ids = set(mesh_utils.keypoints_3d_by_id(actor_dir, frame_id))
        print(f"{tag}: SAM prompt landmarks {face_ray_masking_ava256_mesh.sam_prompt_indices(prompt_kp_ids)}")
        try:
            sam_masks = face_ray_masking_ava256_mesh.compute_sam_masks(
                actor_dir, frame_id, front_ids, camera_params,
                face_ray_masking_ava256_mesh.sam_prompt_xyz(verts_world, faces, pot_rows_by_index, prompt_kp_ids))
        except RuntimeError as exc:
            print(f"FAIL {tag}: {exc} -- no face mask / filter")
            continue

        # 3) FLAME face mask on that wrap.
        included = face_ray_masking_ava256.compute_face_ray_mask(
            verts_world, faces, actor_dir, frame_id, camera_ids, camera_params,
            front_cams, right_cams, left_cams, pot_rows_by_index=pot_rows_by_index, precomputed_masks=sam_masks)
        # Forehead slope filter on this frame's wrap, as for the neutral mask (forehead_filter.py).
        forehead = forehead_filter.flag_faces(verts_world, faces, included)
        included = sorted(set(int(f) for f in included) - set(forehead["removed"]))
        excluded = sorted(set(range(faces.shape[0])) - set(included))

        # 4) Landmark filter on this frame's own targets, same SAM masks.
        target_points, missing = _build_propagated_target_correspondence(
            actor_dir, ava256_landmark_root, capture_id, frame_id, pot_rows, transform_params)
        used = set(landmark_map.used_landmark_indices(len(pot_rows))) - set(missing)
        idx = sorted(i for i in used if i < len(target_points))
        world = dynamic_transform.untransform(
            np.array([[target_points[i]["x"], target_points[i]["y"], target_points[i]["z"]] for i in idx]), transform_params)
        scan_verts, scan_faces = mesh_utils.build_world_mesh(actor_dir, frame_id, Path(wrap_kwargs["ava256_mesh_topology_path"]))
        payload = landmark_sam_filter.compute_landmark_filter(dict(zip(idx, world)), sam_masks, camera_params, scan_verts, scan_faces)
        forehead_rows = forehead_filter.targets_on_removed(pot_rows, faces, forehead["removed"])
        payload = forehead_filter.merge_into_landmark_filter(payload, forehead, forehead_rows)
        print(f"{tag}: {forehead_filter.summary(forehead, forehead_rows)}")
        payload.update({"segment": seg_id, "frame_id": frame_id, "neutral_frame": neutral_frame_id,
                        "selection": selection[seg_id][1], "n_candidates": selection[seg_id][2]})

        mask_path = landmark_sam_filter.segment_face_mask_path(output_dir, seg_id)
        write_json(mask_path.name, excluded)
        write_json(mask_path.name.replace(".json", "_included.json"), sorted(included))
        write_json(landmark_sam_filter.segment_filter_path(output_dir, seg_id).name, payload)
        written[seg_id] = payload["dropped"]
        print(f"{tag}: face mask {len(included)} included / {len(excluded)} excluded faces ({len(sam_masks)} front "
              f"cameras); landmark filter kept {len(payload['kept'])}, dropped {len(payload['dropped'])}: {payload['dropped']}")

        # 5) Re-wrap this frame for real. Step 1's wrap used the static mask and no landmark filter (it is
        #    only the input the mask and filter were built from), and run_pipeline skips frames that already
        #    have a wrapped_mesh.obj -- left as is, this frame would stay a static-mask wrap for good, whose
        #    ears / head sides follow the scan out into the hair.
        print(f"{tag}: re-wrapping with its own face mask and landmark filter")
        wrap_pipeline(capture_id, **wrap_kwargs, frame_id_override=frame_id, include_skin=True,
                      use_face_ray_masking=True, mark_unconfirmed=False, force=True)

    global _raft_for_segment_masks
    face_ray_masking_ava256._bg_segmenter = None
    face_ray_masking_ava256._face_segmenter = None
    _raft_for_segment_masks = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return written


def ensure_forehead_shift(capture_id: str, neutral_frame_id: str, wrapped_verts: np.ndarray, wrapped_faces: np.ndarray,
                          pot_rows: list, transform_params: dict, wrap_kwargs: dict, force: bool = False) -> dict:
    """The capture's forehead shift (forehead_shift.py), searched once per capture and kept in
    <output>/<capture>/<neutral>/forehead_shift.json: forehead skin points of the bootstrap wrap moved down over
    it by d, d found by secant search on trial neutral wraps (skin on, static mask; forehead targets from the
    trial file, every other skin target from the bootstrap wrap) until the forehead ratio is within
    forehead_shift.TOLERANCE of forehead_shift.TARGET_RATIO (at most MAX_STEPS wraps; the closest is kept).
    The bootstrap wrap is restored after every trial. Reused unless `force` or its target differs."""
    out_dir = Path(wrap_kwargs["ava256_output_root"]) / capture_id / neutral_frame_id
    existing = forehead_shift.load(out_dir)
    if (existing and existing.get("status") == "done" and not force
            and abs(existing.get("target_ratio", -1) - forehead_shift.TARGET_RATIO) < 1e-9):
        print(f"{capture_id}: forehead shift d={existing['d']:.3f} (ratio {existing['ratio']:.3f}) from {forehead_shift.SHIFT_NAME}")
        return existing
    target = forehead_shift.TARGET_RATIO
    rows = forehead_shift.forehead_rows(pot_rows, wrapped_faces)
    base_pts = np.stack([mesh_utils.pot_row_world_xyz(wrapped_verts, wrapped_faces, pot_rows[i]) for i in rows])
    length = forehead_shift.brow_chin_length(wrapped_verts)
    r0 = forehead_shift.forehead_ratio(wrapped_verts)[0]
    if r0 <= target:  # down only: a forehead already at or below the target is left as is
        payload = forehead_shift.no_shift_payload(r0, target); forehead_shift.save(out_dir, payload)
        print(f"{capture_id}: forehead ratio {r0:.3f} <= target {target:.3f} -- no forehead shift (down only)")
        return payload
    bootstrap = out_dir / "wrapped_mesh.obj"; keep = out_dir / "bootstrap_wrapped_mesh.obj"
    shutil.copy2(bootstrap, keep)
    history = [(0.0, r0)]; best = None
    d = forehead_shift.next_distance(history, target, length)
    print(f"{capture_id}: forehead shift search -- bootstrap ratio {r0:.3f}, target {target:.3f}, rows {rows}")
    try:
        for step in range(1, forehead_shift.MAX_STEPS + 1):
            pts = forehead_shift.shift_down(base_pts, wrapped_verts, wrapped_faces, d)
            forehead_shift.save(out_dir, {"status": "trial", "d": d, "rows": rows,
                                          "points_world": {str(i): p.tolist() for i, p in zip(rows, pts)}})
            wrap_pipeline(capture_id, **wrap_kwargs, include_skin=True, use_face_ray_masking=False,
                          mark_unconfirmed=False, force=True)
            mesh = trimesh.load(str(bootstrap), process=False)
            r = forehead_shift.forehead_ratio(dynamic_transform.untransform(np.asarray(mesh.vertices, dtype=np.float64),
                                                                            transform_params))[0]
            shutil.copy2(keep, bootstrap)  # every other skin target comes from the bootstrap wrap
            history.append((d, r))
            print(f"{capture_id}: forehead shift step {step}: d={d:.3f} ({d / length:.3f} brow-chin) -> ratio {r:.3f}")
            if best is None or abs(r - target) < abs(best[1] - target):
                best = (d, r, pts)
            if abs(r - target) < forehead_shift.TOLERANCE:
                break
            d = forehead_shift.next_distance(history, target, length)
    finally:
        shutil.copy2(keep, bootstrap)
    payload = {"status": "done", "target_ratio": target, "d": best[0], "ratio": best[1], "d_over_brow_chin": best[0] / length,
               "rows": rows, "points_world": {str(i): p.tolist() for i, p in zip(rows, best[2])},
               "bootstrap_ratio": r0, "history": history, "computed": time.strftime("%Y-%m-%d %H:%M:%S")}
    forehead_shift.save(out_dir, payload)
    print(f"{capture_id}: forehead shift d={best[0]:.3f} -> ratio {best[1]:.3f} (target {target:.3f})")
    return payload


def process_capture(
    capture_id: str,
    *,
    ava256_data_root: Path,
    ava256_landmark_root: Path,
    ava256_output_root: Path,
    label_tracker_path: Path,
    ava256_mesh_topology_path: Path,
    min_cameras_per_landmark: int,
    angle_threshold_deg: float,
    segments_filter: list[str] | None,
    max_frames_per_segment: int | None,
    frame_stride: int = 10,
    wrap_script_path: Path = DEFAULTS["wrap_script_path"],
    template_pot_path: Path = DEFAULTS["template_pot_path"],
    template_wrap_path: Path = DEFAULTS["template_wrap_path"],
    faceform_wrap_cmd_path: Path = DEFAULTS["faceform_wrap_cmd_path"],
    faceform_wrap_license_path: Path = DEFAULTS["faceform_wrap_license_path"],
    sam_checkpoint_path: Path = DEFAULTS["sam_checkpoint_path"],
    u2net_checkpoint_path: Path = DEFAULTS["u2net_checkpoint_path"],
    wrap_script_dir: Path = DEFAULTS["wrap_script_dir"],
    facescape_mask_path: Path = DEFAULTS["facescape_mask_path"],
    blendshape_root: Path = DEFAULTS["blendshape_root"],
    facescape_run_pipeline_path: Path = DEFAULTS["facescape_run_pipeline_path"],
    triangulate_script_path: Path = DEFAULTS["triangulate_script_path"],
    cotracker_root: Path = DEFAULTS["cotracker_root"],
    raft_checkpoint_path: Path = DEFAULTS["raft_checkpoint_path"],
    cotracker_checkpoint_path: Path = DEFAULTS["cotracker_checkpoint_path"],
    dry_run: bool = False,
    force: bool = False,
    mask_only: bool = False,
    recompute_scale: bool = False,
    only_extra_skin: bool = False,
) -> None:
    global _raft_checkpoint_for_segment_masks
    _raft_checkpoint_for_segment_masks = raft_checkpoint_path
    wrap_kwargs = dict(
        ava256_data_root=ava256_data_root, ava256_landmark_root=ava256_landmark_root,
        ava256_output_root=ava256_output_root, label_tracker_path=label_tracker_path,
        ava256_mesh_topology_path=ava256_mesh_topology_path, wrap_script_path=wrap_script_path,
        template_pot_path=template_pot_path, template_wrap_path=template_wrap_path,
        faceform_wrap_cmd_path=faceform_wrap_cmd_path, faceform_wrap_license_path=faceform_wrap_license_path,
        sam_checkpoint_path=sam_checkpoint_path, u2net_checkpoint_path=u2net_checkpoint_path,
        wrap_script_dir=wrap_script_dir, facescape_mask_path=facescape_mask_path,
        blendshape_root=blendshape_root, facescape_run_pipeline_path=facescape_run_pipeline_path,
    )
    if mask_only:
        # Only the second neutral wrap + face mask (e.g. captures propagated
        # before masking moved here), then the per-segment face masks and
        # landmark filters for segments already propagated -- no label change,
        # no propagation.
        if ensure_capture_face_mask(capture_id, force=force, dry_run=dry_run, **wrap_kwargs):
            ensure_segment_masks(capture_id, segments_filter=segments_filter, force=force,
                                            dry_run=dry_run, **wrap_kwargs)
        return

    ensure_label_tracker_file(label_tracker_path)
    ava256_landmark_root.mkdir(parents=True, exist_ok=True)
    ava256_output_root.mkdir(parents=True, exist_ok=True)

    actor_dir = mesh_utils.resolve_capture_dir(ava256_data_root, capture_id)
    mesh_utils.ensure_capture_extracted(actor_dir)
    mesh_utils.FACESCAPE_RUN_PIPELINE_PATH = Path(facescape_run_pipeline_path)

    with _capture_propagation_lock(ava256_landmark_root, capture_id) as acquired:
        if not acquired:
            print(f"NOTE: {capture_id} already being propagated by another run -- skipping")
            return

        # Idempotency: confirm_labeled() below only ever fires once (its own
        # guard is "unlabeled -> unreviewed"), so a capture already past
        # "unlabeled" has already been fully propagated by a prior run --
        # skip the entire (expensive: camera selection + RAFT/CoTracker
        # across every frame) recompute, mirroring run_pipeline.py's own
        # idempotency check. Matters because discover_unlabeled_captures()'s
        # own status filter only applies to the automatic sweep -- an
        # explicit --captures list (batch OR single-capture CLI) bypasses it
        # entirely and would otherwise redo this every time.
        if not force and not only_extra_skin:
            existing_status = Ava256LabelTracker(label_tracker_path).get_status(capture_id)
            if existing_status != "unlabeled":
                print(
                    f"NOTE: {capture_id} already propagated (status={existing_status!r}) "
                    f"-- skipping (use force=True/--force to re-propagate)"
                )
                return

        import neutral_frame as neutral_frame_module
        neutral = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, ava256_landmark_root)
        neutral_frame_id = neutral["frame_id"]

        wrapped_mesh_path = ava256_output_root / capture_id / neutral_frame_id / "wrapped_mesh.obj"
        if recompute_scale or not wrapped_mesh_path.exists():
            # recompute_scale: the bootstrap is redone with a freshly computed
            # (face-based) scale, since the skin seeds below come from it.
            print(f"Wrapping {capture_id}/{neutral_frame_id} first (bootstrap, "
                  + ("recomputing the scale" if recompute_scale else f"missing {wrapped_mesh_path}") + ")...")
            wrap_pipeline(
                capture_id,
                ava256_data_root=ava256_data_root,
                ava256_landmark_root=ava256_landmark_root,
                ava256_output_root=ava256_output_root,
                label_tracker_path=label_tracker_path,
                ava256_mesh_topology_path=ava256_mesh_topology_path,
                wrap_script_path=wrap_script_path,
                template_pot_path=template_pot_path,
                template_wrap_path=template_wrap_path,
                faceform_wrap_cmd_path=faceform_wrap_cmd_path,
                faceform_wrap_license_path=faceform_wrap_license_path,
                sam_checkpoint_path=sam_checkpoint_path,
                u2net_checkpoint_path=u2net_checkpoint_path,
                wrap_script_dir=wrap_script_dir,
                facescape_mask_path=facescape_mask_path,
                blendshape_root=blendshape_root,
                facescape_run_pipeline_path=facescape_run_pipeline_path,
                include_skin=False,
                dry_run=dry_run,
                force=recompute_scale,
                recompute_scale=recompute_scale,
            )
            if not dry_run and not wrapped_mesh_path.exists():
                print(f"FAIL {capture_id}: {wrapped_mesh_path} still missing after bootstrap wrap")
                return

        if dry_run and not wrapped_mesh_path.exists():
            print(f"[dry-run] {capture_id}: would bootstrap-wrap {neutral_frame_id}, then select cameras + propagate")
            return

        mesh = trimesh.load(str(wrapped_mesh_path), process=False)
        # wrapped_mesh.obj is in the small FLAME-template-comparable frame
        # run_pipeline.py's dynamic_transform step wraps into (~0.2-unit
        # bbox), but camera_selection.py's occlusion/scoring and the neutral-
        # frame seed projection below both need REAL-world-scale vertices to
        # be geometrically meaningful against real camera K/Rt -- undo it.
        transform_params = dynamic_transform.load_params(dynamic_transform.params_path(ava256_output_root, capture_id))
        wrapped_verts = dynamic_transform.untransform(np.asarray(mesh.vertices, dtype=np.float64), transform_params)
        wrapped_faces = np.asarray(mesh.faces, dtype=np.int64)

        # template_pot_path is the base 74-row file; live-extend with
        # today's actual skin vertex set, same as run_pipeline.py -- both
        # scripts must agree on the SAME live-extended row indices/order.
        _wrap_mesh_fn, default_neutral_mesh_path, _wrap_script_module = _load_wrap_script(wrap_script_path)
        extended_pot_path = mesh_utils.build_live_extended_pot(template_pot_path, default_neutral_mesh_path)
        with Path(extended_pot_path).open("r", encoding="utf-8") as f:
            pot_rows = json.load(f)
        # Only propagate indices with a REAL source: standard indices with a
        # keypoints_3d id (45 of them -- STANDARD_INDEX_TO_KEYPOINT3D_ID's
        # own keys already exclude 2/9 and everything else with no sapiens2
        # source) plus every skin index (74+, FLAME-vertex-anchored, same as
        # FaceScape). The other ~27 standard indices (0-73) have NO
        # automatic source at all -- not even in FaceScape -- so their
        # neutral-frame position is just wherever generic ICP/blend-wrap
        # interpolation happened to put that mesh vertex, not a real
        # landmark; propagating/tracking that is meaningless and was
        # inflating the non-skin point count well past FaceScape's own 45.
        # Ear tops (2/9) labeled in FaceView are tracked too, when the capture has them.
        ear_tops = landmark_map.load_ear_tops(ava256_landmark_root, capture_id, neutral_frame_id)
        if ear_tops:
            print(f"{capture_id}: propagating labeled ear tops {sorted(ear_tops)}")
        landmark_indices = sorted(
            set(landmark_map.STANDARD_INDEX_TO_KEYPOINT3D_ID.keys())
            | set(range(landmark_map.NUM_STANDARD_LANDMARKS, len(pot_rows)))
            | set(ear_tops)
        ) 
        # opt-in inner-lip extras (inner_lip_landmarks) come straight from keypoints_3d every frame: not tracked
        import inner_lip_landmarks
        landmark_indices = [i for i in landmark_indices if i not in inner_lip_landmarks.index_to_keypoint3d_id()]
        if only_extra_skin:
            # Track just the opt-in extra skin rows (extra_skin_landmarks) on an already-propagated capture: its other landmarks,
            # masks and label are left alone, the points go to the "skin_extra" group of each propagated frame.
            import extra_skin_landmarks
            if not extra_skin_landmarks.enabled():
                raise SystemExit("--only-extra-skin needs AVA256_EXTRA_SKIN=1")
            landmark_indices = extra_skin_landmarks.indices()
            ear_tops = {}
        pot_rows_by_index = {i: pot_rows[i] for i in landmark_indices}

        camera_ids = camera_utils.load_all_camera_ids(actor_dir)
        camera_params = {cid: camera_utils.load_camera(actor_dir, cid) for cid in camera_ids}

        print(f"Selecting cameras for {len(landmark_indices)} landmarks across {len(camera_ids)} cameras...")
        assignment = camera_selection.select_cameras_for_landmarks(
            landmark_indices, pot_rows_by_index, wrapped_verts, wrapped_faces,
            camera_ids, camera_params,
            min_cameras=min_cameras_per_landmark, angle_threshold_deg=angle_threshold_deg,
        )
        # Ear tops are tracked in the cameras they were clicked in (FaceView), not the geometric pick.
        if ear_tops:
            for idx, clicked in landmark_map.load_ear_top_cameras(ava256_landmark_root, capture_id, neutral_frame_id).items():
                clicked = [c for c in clicked if c in camera_params]
                if idx in ear_tops and len(clicked) >= 2:
                    assignment[idx] = clicked
                    print(f"{capture_id}: ear top {idx} tracked in its clicked cameras {clicked}")
        # A landmark the occlusion test leaves without cameras (thin ear geometry blocks every ray
        # from e.g. index 4) would never be tracked: borrow the cameras of the nearest landmark
        # that has some, on the neutral wrap.
        landmark_xyz = {i: mesh_utils.pot_row_world_xyz(wrapped_verts, wrapped_faces, pot_rows_by_index[i])
                        for i in landmark_indices}
        with_cameras = [i for i in landmark_indices if len(assignment.get(i, [])) >= 2]
        for idx in landmark_indices:
            if len(assignment.get(idx, [])) >= 2 or not with_cameras:
                continue
            nearest = min(with_cameras, key=lambda j: float(np.linalg.norm(landmark_xyz[j] - landmark_xyz[idx])))
            assignment[idx] = list(assignment[nearest])
            print(f"{capture_id}: landmark {idx} has no unoccluded camera -- tracking it in landmark {nearest}'s "
                  f"cameras {assignment[idx]} ({np.linalg.norm(landmark_xyz[nearest] - landmark_xyz[idx]):.1f} away)")
        cameras_used = sorted({c for cams in assignment.values() for c in cams})
        print(f"Camera selection done: {len(cameras_used)} distinct cameras across {len(landmark_indices)} landmarks: {cameras_used}")
        # Tracking reads every frame of these cameras: fetch their image zips up front, in
        # parallel (anything else is downloaded on first read, see ava256_remote.py).
        if not dry_run:
            import ava256_remote
            ava256_remote.prefetch_cameras(actor_dir, cameras_used)

        # camera -> landmark_indices it's responsible for
        landmarks_by_camera: dict[str, list[int]] = {}
        for idx, cams in assignment.items():
            for cam_id in cams:
                landmarks_by_camera.setdefault(cam_id, []).append(idx)

        # Forehead shift (forehead_shift.py): forehead skin points moved down over this bootstrap wrap until a
        # neutral wrap's forehead ratio reaches forehead_shift.TARGET_RATIO; they seed the tracking below (so
        # every expression frame starts from them) and run_pipeline.py uses them on the neutral frame.
        forehead = (forehead_shift.load(ava256_output_root / capture_id / neutral_frame_id) if dry_run else
                    ensure_forehead_shift(capture_id, neutral_frame_id, wrapped_verts, wrapped_faces, pot_rows,
                                          transform_params, wrap_kwargs, force=recompute_scale))
        forehead_pts = forehead_shift.shifted_points(forehead)

        # Neutral-frame 2D seed per (camera, landmark): projection of the
        # already-known 3D position, not detection -- exact by construction.
        neutral_seed_px: dict[str, dict[int, tuple[float, float]]] = {}
        for cam_id, indices in landmarks_by_camera.items():
            K, Rt = camera_params[cam_id]
            xyzs = np.array([forehead_pts[i] if i in forehead_pts else
                             ear_tops[i] if i in ear_tops else  # the labeled position itself
                             mesh_utils.pot_row_world_xyz(wrapped_verts, wrapped_faces, pot_rows_by_index[i]) for i in indices])
            px = camera_utils.project_points(xyzs, K, Rt)
            neutral_seed_px[cam_id] = {idx: (float(px[j, 0]), float(px[j, 1])) for j, idx in enumerate(indices)}

        segments = read_segments(actor_dir)
        neutral_segment_id = next((seg for seg, frames in segments.items() if neutral_frame_id in frames), NEUTRAL_SEG_ID)

        if segments_filter:
            segments = {seg: frames for seg, frames in segments.items() if seg in segments_filter}
        if frame_stride > 1:
            # Every frame_stride-th listed frame of each segment -- the same
            # frames run_pipeline_batch.py wraps with its own --frame-stride --
            # plus the neutral frame in its own segment (tracking starts there).
            segments = {seg: [f for i, f in enumerate(frames) if i % frame_stride == 0 or f == neutral_frame_id]
                        for seg, frames in segments.items()}
        if max_frames_per_segment:
            segments = {seg: frames[:max_frames_per_segment] for seg, frames in segments.items()}

        if dry_run:
            print(f"[dry-run] {capture_id}: would propagate to {sum(len(f) for f in segments.values())} frame(s) "
                  f"across {len(segments)} segment(s), using {len(cameras_used)} camera(s)")
            return

        cotracker_model = load_cotracker_model(cotracker_root, cotracker_checkpoint_path)
        raft_model = load_raft_model(raft_checkpoint_path)
        triangulate_point = load_triangulate_point(triangulate_script_path)

        # frame_id -> group -> list of point payloads, accumulated across
        # every camera's own per-frame tracked result, then triangulated
        # once all cameras for that frame are in.
        tracked_by_frame_and_landmark: dict[str, dict[int, list[tuple[str, tuple[float, float]]]]] = {}

        def _try_load_image(cam_id: str, frame_id: str) -> np.ndarray | None:
            """Not every camera's zip contains every frame_id (confirmed on
            disk) -- returns None instead of raising so one missing frame
            skips gracefully rather than crashing the whole capture."""
            try:
                return camera_utils.load_image(actor_dir, cam_id, frame_id)
            except (KeyError, FileNotFoundError) as exc:
                print(f"NOTE: missing image cam={cam_id} frame={frame_id} ({exc}) -- skipping this (camera, frame)")
                return None

        for cam_id, indices in landmarks_by_camera.items():
            seeds = neutral_seed_px[cam_id]

            for seg_id, frame_ids in segments.items():
                if not frame_ids:
                    continue
                if seg_id == neutral_segment_id and neutral_frame_id in frame_ids:
                    loaded = [(fid, _try_load_image(cam_id, fid)) for fid in frame_ids]
                    usable_frame_ids = [fid for fid, img in loaded if img is not None]
                    if neutral_frame_id not in usable_frame_ids:
                        print(f"NOTE: cam={cam_id} missing its own neutral frame image -- skipping this camera's neutral segment")
                        continue
                    images = [img for _fid, img in loaded if img is not None]
                    query_t = usable_frame_ids.index(neutral_frame_id)
                    per_frame = cotracker_track_clip(cotracker_model, images, query_t, seeds)
                    for t, frame_id in enumerate(usable_frame_ids):
                        for idx, (xy, vis) in per_frame.get(t, {}).items():
                            tracked_by_frame_and_landmark.setdefault(frame_id, {}).setdefault(idx, []).append(
                                (cam_id, (float(xy[0]), float(xy[1])))
                            )
                else:
                    neutral_img = _try_load_image(cam_id, neutral_frame_id)
                    if neutral_img is None:
                        continue
                    loaded = [(fid, _try_load_image(cam_id, fid)) for fid in frame_ids]
                    usable_frame_ids = [fid for fid, img in loaded if img is not None]
                    images = [img for _fid, img in loaded if img is not None]
                    if not usable_frame_ids:
                        continue
                    hop = raft_hop(raft_model, neutral_img, images[0], seeds)
                    seg_seeds = {idx: (float(xy[0]), float(xy[1])) for idx, (xy, _v) in hop.items()}
                    per_frame = cotracker_track_clip(cotracker_model, images, 0, seg_seeds)
                    for t, frame_id in enumerate(usable_frame_ids):
                        for idx, (xy, vis) in per_frame.get(t, {}).items():
                            tracked_by_frame_and_landmark.setdefault(frame_id, {}).setdefault(idx, []).append(
                                (cam_id, (float(xy[0]), float(xy[1])))
                            )

        # Triangulate per (frame, landmark) and write outputs.
        for frame_id, by_landmark in tracked_by_frame_and_landmark.items():
            points_by_group: dict[str, list[dict]] = {}
            seg_id = next((seg for seg, frames in segments.items() if frame_id in frames), "")
            for idx, observations in by_landmark.items():
                cams_attempted = [cam_id for cam_id, _ in observations]
                point_list = []
                intrinsics = []
                extrinsics = []
                for local_i, (cam_id, (x, y)) in enumerate(observations):
                    K, Rt = camera_params[cam_id]
                    width, height = resolution_from_K(K)
                    intrinsics.append(K)
                    extrinsics.append(Rt)
                    point_list.append((local_i, (x, y), is_in_bounds_px(x, y, width, height)))
                if len(point_list) < 2:
                    # triangulate_point()'s own MIN_VIEWS_FOR_TRIANGULATION=2
                    # fallback ("use every view anyway") still needs >=2 raw
                    # observations to solve a non-singular least-squares
                    # system -- a single camera successfully tracking this
                    # landmark this frame (e.g. every other assigned camera
                    # was missing this frame's image) is a real gap, not a
                    # bug, so skip it rather than let the singular-matrix
                    # exception propagate.
                    continue
                xyz = triangulate_point(point_list, np.array(intrinsics), extrinsics)
                if xyz is None:
                    continue
                group = group_for_index(idx)
                points_by_group.setdefault(group, []).append({
                    "index": idx,
                    "x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2]),
                    "cameras_used": [
                        c for c, (px, py) in observations
                        if is_in_bounds_px(px, py, *resolution_from_K(camera_params[c][0]))
                    ],
                    "cameras_attempted": cams_attempted,
                    "method": "cotracker_intra_segment" if seg_id == neutral_segment_id else "raft_hop+cotracker_intra_segment",
                })
            write_frame_outputs(
                ava256_landmark_root, capture_id, frame_id, neutral_frame_id, seg_id, points_by_group, dry_run
            )

        if only_extra_skin:
            print(f"{capture_id}: propagated extra skin rows {landmark_indices[0]}-{landmark_indices[-1]} to "
                  f"{len(tracked_by_frame_and_landmark)} frame(s); masks, other landmarks and the label are unchanged")
            return

        # The neutral frame's skin landmarks exist now: re-wrap it with them
        # and compute the capture's face mask (GPU). Free the trackers first.
        del cotracker_model, raft_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ensure_capture_face_mask(capture_id, force=force, dry_run=dry_run, **wrap_kwargs)
        # Per-expression face masks + landmark filters, from the landmarks just
        # propagated -- before the capture becomes "unreviewed" (the wrap
        # batch's pickup signal), since run_pipeline.py needs them for every
        # non-neutral frame.
        ensure_segment_masks(capture_id, segments_filter=segments_filter, force=True,
                                        dry_run=dry_run, **wrap_kwargs)

        tracker = Ava256LabelTracker(label_tracker_path)
        result = tracker.confirm_labeled(capture_id)
        if result is None:
            print(f"NOTE: not moving {capture_id} to 'unreviewed' -- current status is {tracker.get_status(capture_id)!r}")


def resolution_from_K(K: np.ndarray) -> tuple[int, int]:
    """Approximate (width, height) from the principal point (cx, cy),
    assumed centered -- deliberately NOT derived by loading any specific
    frame's image: confirmed on disk that not every camera's zip contains
    every frame_id, so probing an arbitrary "first" frame_id across the
    whole capture crashes on cameras missing that specific one. K is
    already AVIF-scaled (render_overlay.py's load_camera()), so this lands
    in the same pixel space as the images/projections already used for the
    in-bounds check this feeds -- exact resolution isn't needed for that,
    just a close bound."""
    return int(round(K[0, 2] * 2)), int(round(K[1, 2] * 2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture_id")
    parser.add_argument("--ava256-data-root", default=str(DEFAULTS["ava256_data_root"]))
    parser.add_argument("--ava256-landmark-root", default=str(DEFAULTS["ava256_landmark_root"]))
    parser.add_argument("--ava256-output-root", default=str(DEFAULTS["ava256_output_root"]))
    parser.add_argument("--label-tracker-path", default=str(DEFAULTS["label_tracker_path"]))
    parser.add_argument("--ava256-mesh-topology-path", default=str(DEFAULTS["ava256_mesh_topology_path"]))
    parser.add_argument("--wrap-script-path", default=str(DEFAULTS["wrap_script_path"]))
    parser.add_argument("--template-pot-path", default=str(DEFAULTS["template_pot_path"]))
    parser.add_argument("--template-wrap-path", default=str(DEFAULTS["template_wrap_path"]))
    parser.add_argument("--faceform-wrap-cmd-path", default=str(DEFAULTS["faceform_wrap_cmd_path"]))
    parser.add_argument("--faceform-wrap-license-path", default=str(DEFAULTS["faceform_wrap_license_path"]))
    parser.add_argument("--sam-checkpoint-path", default=str(DEFAULTS["sam_checkpoint_path"]))
    parser.add_argument("--u2net-checkpoint-path", default=str(DEFAULTS["u2net_checkpoint_path"]))
    parser.add_argument("--wrap-script-dir", default=str(DEFAULTS["wrap_script_dir"]))
    parser.add_argument("--facescape-mask-path", default=str(DEFAULTS["facescape_mask_path"]))
    parser.add_argument("--blendshape-root", default=str(DEFAULTS["blendshape_root"]))
    parser.add_argument("--facescape-run-pipeline-path", default=str(DEFAULTS["facescape_run_pipeline_path"]))
    parser.add_argument("--triangulate-script-path", default=str(DEFAULTS["triangulate_script_path"]))
    parser.add_argument("--cotracker-root", default=str(DEFAULTS["cotracker_root"]))
    parser.add_argument("--cotracker-checkpoint-path", default=str(DEFAULTS["cotracker_checkpoint_path"]))
    parser.add_argument("--raft-checkpoint-path", default=str(DEFAULTS["raft_checkpoint_path"]))
    parser.add_argument("--min-cameras-per-landmark", type=int, default=5)
    parser.add_argument("--angle-threshold-deg", type=float, default=80.0)
    parser.add_argument("--segments", nargs="+", default=None, help="Debug: restrict propagation to these seg_ids only")
    parser.add_argument("--frame-stride", type=int, default=10,
                        help="Propagate to every Nth listed frame of each segment (default 10, matching "
                             "run_pipeline_batch.py's --frame-stride; 1 = every frame). The neutral frame is always kept.")
    parser.add_argument("--max-frames-per-segment", type=int, default=None, help="Debug: cap frames processed per segment")
    parser.add_argument("--force", action="store_true",
                         help="Re-propagate even if this capture's label_tracker.json status is already past "
                              "'unlabeled' (normally skipped for free; use this to force a genuine re-propagate)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mask-only", action="store_true",
                        help="Only re-wrap the neutral frame with its skin landmarks and compute the capture's face "
                             "mask (for captures already propagated); no propagation, no label change")
    parser.add_argument("--recompute-scale", action="store_true",
                        help="Recompute the capture's dynamic_transform_params.npz (face-based scale) and redo the "
                             "bootstrap neutral wrap with it before propagating (use with --force on an already "
                             "propagated capture). Not combined with --mask-only.")
    parser.add_argument("--only-extra-skin", action="store_true",
                        help="Only track the opt-in extra skin rows (AVA256_EXTRA_SKIN=1, extra_skin_landmarks.py) of an "
                             "already-propagated capture; writes them as group 'skin_extra', touches nothing else")
    args = parser.parse_args()
    if args.recompute_scale and args.mask_only:
        parser.error("--recompute-scale needs a full propagation (the skin seeds come from the bootstrap wrap); drop --mask-only")

    process_capture(
        args.capture_id,
        ava256_data_root=Path(args.ava256_data_root),
        ava256_landmark_root=Path(args.ava256_landmark_root),
        ava256_output_root=Path(args.ava256_output_root),
        label_tracker_path=Path(args.label_tracker_path),
        ava256_mesh_topology_path=Path(args.ava256_mesh_topology_path),
        wrap_script_path=Path(args.wrap_script_path),
        template_pot_path=Path(args.template_pot_path),
        template_wrap_path=Path(args.template_wrap_path),
        faceform_wrap_cmd_path=Path(args.faceform_wrap_cmd_path),
        faceform_wrap_license_path=Path(args.faceform_wrap_license_path),
        sam_checkpoint_path=Path(args.sam_checkpoint_path),
        u2net_checkpoint_path=Path(args.u2net_checkpoint_path),
        wrap_script_dir=Path(args.wrap_script_dir),
        facescape_mask_path=Path(args.facescape_mask_path),
        blendshape_root=Path(args.blendshape_root),
        facescape_run_pipeline_path=Path(args.facescape_run_pipeline_path),
        triangulate_script_path=Path(args.triangulate_script_path),
        cotracker_root=Path(args.cotracker_root),
        cotracker_checkpoint_path=Path(args.cotracker_checkpoint_path),
        raft_checkpoint_path=Path(args.raft_checkpoint_path),
        min_cameras_per_landmark=args.min_cameras_per_landmark,
        angle_threshold_deg=args.angle_threshold_deg,
        segments_filter=args.segments,
        max_frames_per_segment=args.max_frames_per_segment,
        frame_stride=args.frame_stride,
        dry_run=args.dry_run,
        force=args.force,
        mask_only=args.mask_only,
        recompute_scale=args.recompute_scale,
        only_extra_skin=args.only_extra_skin,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
