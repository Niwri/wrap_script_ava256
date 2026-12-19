#!/usr/bin/env python3
"""Ava-256 "wrapped mesh" render: each wrapped frame's wrapped_mesh.obj, shaded
and alpha-blended over one camera's photo, so the wrap's fit to the face can be
judged directly (the keyline and point-overlay videos only show lines/points).

- Mesh: render_wrapped_landmarks.load_wrapped_mesh_world (wrap undone to world
  space), projected with the camera's own K/Rt (camera_utils).
- Rasterization: back faces culled, remaining triangles painted far-to-near
  with Lambert shading against the viewing direction -- plain OpenCV, no GPU.
- Camera: point_overlay.front_camera_id (same camera as the point-overlay
  video, so the two FaceView tabs line up).

Output: <output-root>/<capture>.mp4 (one video frame per wrapped frame, capture
order, "#<position> <frame id>" burned in).

Usage:
    python3 render_mesh_overlay.py <CAPTURE_ID> [--camera CAMERA_ID]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import camera_utils  # noqa: E402
import mesh_utils  # noqa: E402
import neutral_frame as neutral_frame_module  # noqa: E402
import render_wrapped_landmarks as rwl  # noqa: E402

DEFAULT_OUTPUT_ROOT = Path(os.environ.get("MESH_OVERLAY_ROOT", "/scratch/niwri/mesh_overlay_renders_ava256"))
MESH_COLOR_BGR = np.array([215, 190, 160], dtype=np.float64)  # light blue-grey
MESH_ALPHA = 0.55
AMBIENT = 0.3


def render_mesh_overlay_image(verts_world: np.ndarray, faces: np.ndarray, image: np.ndarray, K: np.ndarray,
                              Rt: np.ndarray, alpha: float = MESH_ALPHA) -> np.ndarray:
    """image with the mesh shaded on top (BGR in, BGR out)."""
    verts_cam = verts_world @ Rt[:3, :3].T + Rt[:3, 3]
    pixels = camera_utils.project_points(verts_world, K, Rt)
    tri_cam = verts_cam[faces]  # (F, 3, 3)
    normals = np.cross(tri_cam[:, 1] - tri_cam[:, 0], tri_cam[:, 2] - tri_cam[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    centroids = tri_cam.mean(axis=1)
    to_camera = -centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
    facing = np.einsum("ij,ij->i", normals, to_camera)
    # Winding isn't guaranteed outward: treat the dominant sign as "front".
    if np.sum(facing > 0) < np.sum(facing < 0):
        facing = -facing
    visible = (facing > 0) & (centroids[:, 2] > 0)
    order = np.argsort(-centroids[visible, 2])  # far to near
    face_ids = np.flatnonzero(visible)[order]

    overlay = image.copy()
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    shades = AMBIENT + (1.0 - AMBIENT) * np.clip(facing, 0.0, 1.0)
    tri_px = np.round(pixels[faces] * 16).astype(np.int32)  # 4 fractional bits
    for f in face_ids:
        color = tuple(float(c) for c in MESH_COLOR_BGR * shades[f])
        cv2.fillConvexPoly(overlay, tri_px[f], color, lineType=cv2.LINE_AA, shift=4)
        cv2.fillConvexPoly(mask, tri_px[f], 255, shift=4)
    blended = cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)
    out = image.copy()
    out[mask > 0] = blended[mask > 0]
    return out


def burn_label(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (12 + 14 * len(text), 36), (0, 0, 0), -1)
    cv2.putText(image, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def render_mesh_overlay_video(
    capture_id: str, frame_ids: list[str], camera_id: str, *,
    ava256_data_root: Path, ava256_output_root: Path, output_root: Path = DEFAULT_OUTPUT_ROOT,
    fps: float = rwl.DEFAULT_KEYLINE_VIDEO_FPS,
) -> Path | None:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / f"{capture_id}.mp4"
    temp_output_path = output_path.with_name(f"{capture_id}_tmp.mp4")
    actor_dir = mesh_utils.resolve_capture_dir(ava256_data_root, capture_id)
    K, Rt = camera_utils.load_camera(actor_dir, camera_id)

    writer = None
    size = None
    written = 0
    try:
        for position, frame_id in enumerate(frame_ids, 1):
            try:
                verts_world, faces = rwl.load_wrapped_mesh_world(ava256_output_root, capture_id, frame_id)
                image = camera_utils.load_image(actor_dir, camera_id, frame_id)
            except (KeyError, FileNotFoundError, OSError, ValueError) as exc:
                print(f"  skip frame {frame_id}: {exc}")
                continue
            frame = render_mesh_overlay_image(verts_world, faces, image, K, Rt)
            if writer is None:
                h, w = frame.shape[:2]
                size = (w - w % 2, h - h % 2)  # libx264 yuv420p needs even sizes
                writer = cv2.VideoWriter(str(temp_output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size)
            burn_label(frame, f"#{position}  {frame_id}  cam {camera_id}")
            writer.write(frame)
            written += 1
    finally:
        if writer is not None:
            writer.release()

    if not written:
        temp_output_path.unlink(missing_ok=True)
        print(f"{capture_id}: no frame could be rendered -- no mesh overlay video")
        return None
    rwl.finalize_mp4(temp_output_path, output_path)
    print(f"{capture_id}/{camera_id}: wrote {written}-frame mesh overlay video -> {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture_id")
    parser.add_argument("--camera", default=None, help="Camera id (default: point_overlay.front_camera_id)")
    parser.add_argument("--ava256-data-root", type=Path, default=Path(os.environ.get("AVA256_DATA_ROOT", "/scratch/niwri/ava-256")))
    parser.add_argument("--ava256-output-root", type=Path,
                        default=Path(os.environ.get("AVA256_OUTPUT_ROOT", "/scratch/niwri/ava_256_output")))
    parser.add_argument("--ava256-landmark-root", type=Path,
                        default=Path(os.environ.get("AVA256_LANDMARK_ROOT", "/scratch/niwri/landmarks_ava-256")))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()

    import point_overlay
    actor_dir = mesh_utils.resolve_capture_dir(args.ava256_data_root, args.capture_id)
    neutral = neutral_frame_module.resolve_neutral_frame(args.capture_id, actor_dir, args.ava256_landmark_root)
    camera_id = args.camera or point_overlay.front_camera_id(
        args.capture_id, ava256_data_root=args.ava256_data_root, ava256_output_root=args.ava256_output_root,
        ava256_landmark_root=args.ava256_landmark_root)
    frame_ids = rwl.list_wrapped_frames_in_capture_order(actor_dir, args.ava256_output_root, args.capture_id,
                                                         neutral_frame_id=neutral["frame_id"])
    return 0 if render_mesh_overlay_video(args.capture_id, frame_ids, camera_id,
                                          ava256_data_root=args.ava256_data_root,
                                          ava256_output_root=args.ava256_output_root,
                                          output_root=args.output_root) else 1


if __name__ == "__main__":
    raise SystemExit(main())
