"""Per-landmark pixel error of a wrapped frame, for run_pipeline.py's "drop and rewrap" pass.

error(landmark) = distance in pixels between the landmark's annotated position and the same landmark
read off the wrapped mesh (point_overlay.landmark_world_points -- exactly what the landmark-error
video compares), each projected through the capture's cameras, averaged over the cameras that face
that landmark (surface normal within FACING_ANGLE_DEG of the camera direction; the MIN_CAMERAS best
cameras if fewer qualify). Geometry only: needs camera calibration, never the photos, so it triggers
no downloads.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import camera_selection
import camera_utils
import mesh_utils
import point_overlay
import render_wrapped_landmarks as rwl

DEFAULT_ERROR_PX = 4.0
FACING_ANGLE_DEG = 60.0
MIN_CAMERAS = 5


def landmark_errors_px(
    capture_id: str, frame_id: str, *, ava256_data_root: Path, ava256_output_root: Path, ava256_landmark_root: Path,
) -> dict[int, float]:
    """{landmark index: mean pixel error over its facing cameras}; only landmarks that have both an
    annotated and a wrapped-mesh position."""
    actor_dir = mesh_utils.resolve_capture_dir(ava256_data_root, capture_id)
    mesh_world, annotated_world = point_overlay.landmark_world_points(
        capture_id, frame_id, actor_dir=actor_dir, ava256_output_root=ava256_output_root,
        ava256_landmark_root=ava256_landmark_root,
    )
    indices = sorted(set(mesh_world) & set(annotated_world))
    if not indices:
        return {}
    verts_world, faces = rwl.load_wrapped_mesh_world(ava256_output_root, capture_id, frame_id)
    pot_rows = point_overlay._load_pot_rows()
    normals = np.stack([mesh_utils.pot_row_face_normal(verts_world, faces, pot_rows[i]) for i in indices])
    mesh_xyz = np.stack([mesh_world[i] for i in indices])
    annotated_xyz = np.stack([annotated_world[i] for i in indices])

    camera_ids = camera_utils.load_all_camera_ids(actor_dir)
    errors = np.zeros((len(camera_ids), len(indices)))
    angles = np.zeros_like(errors)
    for c, camera_id in enumerate(camera_ids):
        K, Rt = camera_utils.load_camera(actor_dir, camera_id)
        errors[c] = np.linalg.norm(camera_utils.project_points(mesh_xyz, K, Rt)
                                   - camera_utils.project_points(annotated_xyz, K, Rt), axis=1)
        forward = camera_utils.camera_forward_world(Rt)
        angles[c] = np.arccos(np.clip(normals @ -forward, -1.0, 1.0))

    out: dict[int, float] = {}
    limit = math.radians(FACING_ANGLE_DEG)
    for j, idx in enumerate(indices):
        facing = np.flatnonzero(angles[:, j] <= limit)
        if len(facing) < MIN_CAMERAS:
            facing = np.argsort(angles[:, j])[:MIN_CAMERAS]
        value = float(np.mean(errors[facing, j]))
        if math.isfinite(value):
            out[idx] = value
    return out


def landmarks_over_error(errors: dict[int, float], threshold_px: float, already_missing: set[int]) -> list[int]:
    return sorted(i for i, e in errors.items() if e > threshold_px and i not in already_missing)
