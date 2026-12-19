#!/usr/bin/env python3
"""Batch/sweep wrapper for run_pipeline.py. Unlike FaceScape's own
run_pipeline_batch.py (many expressions chaining off one shared neutral, see
wrap_script/run_pipeline_batch_all.py), Ava-256 has exactly one capture-level
neutral frame but potentially hundreds/thousands of other frames in
decoder/frame_list.csv -- this script wraps the capture's neutral frame
FIRST (required: its wrapped mesh is the source _build_propagated_target_
correspondence()/face_ray_masking need for every other frame, see
run_pipeline.py), then, on success, loops through every remaining frame_list.csv
frame and wraps each one too (skipping any frame run_neutral_skin_propagation.py
hasn't produced landmark data for yet), one run_pipeline.py subprocess per
frame -- mirroring wrap_script/run_pipeline_batch_all.py's per-pair frame loop,
but simpler: Ava-256 expression frames no longer pay their own SAM/U2Net pass
at all (run_pipeline.py now reuses the neutral frame's own face_ray_mask.json
by default -- see its own module docstring), so there's no need for that
script's in-process/shared-segmentation-model refactor here; a subprocess per
frame is cheap enough as-is.

Usage:
    python3 run_pipeline_batch.py [--captures ID ...] [--parallel N] [--gpu-ids 0 1 ...]
        [--segments SEG_ID ...] [--frame-stride N] [--max-frames-per-segment N] [--neutral-only] [--dry-run]
    python3 run_pipeline_batch.py --rerun-only [--frame-label-path DIR] [--captures ID ...] [--dry-run]

--rerun-only re-wraps (forced) only the frames labeled "Rerun" in each
capture's FaceView label CSV (--frame-label-path/<capture>.csv, FRAME_ID,STATUS);
without --captures it sweeps every capture whose CSV has Rerun frames.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_SCRIPT = SCRIPT_DIR / "run_pipeline.py"
sys.path.insert(0, str(SCRIPT_DIR))

from label_tracker_ava256 import Ava256LabelTracker, ensure_label_tracker_file
from landmark_store import LandmarkStore

DEFAULTS = {
    "ava256_data_root": Path("/scratch/thirty/irwinngo/ava-256"),
    "ava256_landmark_root": Path("/scratch/ondemand32/irwinngo/landmarks_ava-256/"),
    "ava256_output_root": Path("/scratch/ondemand32/irwinngo/ava_256_output/"),
    "label_tracker_path": Path("/scratch/ondemand32/irwinngo/label_tracker.json"),
    # Local, self-contained copy -- see run_pipeline.py's own DEFAULTS
    # comment on the directory-consolidation into wrap_script_ava256/.
    "ava256_mesh_topology_path": Path("/scratch/ondemand32/irwinngo/wrap_script_ava256/face_topology.obj"),
    "wrap_script_path": Path("/scratch/ondemand32/irwinngo/wrap_script_ava256/run_wrap_script.py"),
    # Base 74-row file -- see run_pipeline.py's own DEFAULTS comment for why
    # not the cached "_all" file (skin rows are live-extended at runtime).
    "template_pot_path": Path(
        "/scratch/ondemand32/irwinngo/wrap_script_ava256/neutral_correspondence_without_eyes_POT.json"
    ),
    "template_wrap_path": Path("/scratch/ondemand32/irwinngo/wrap_script_ava256/template.wrap"),
    "faceform_wrap_cmd_path": Path("/scratch/ondemand32/irwinngo/faceform/Faceform_Wrap_2025.11.14_Linux/WrapCmd"),
    "faceform_wrap_license_path": Path(
        "/scratch/ondemand32/irwinngo/faceform/Faceform_Wrap_License_1035244_10483637.lic"
    ),
    # --- portability: same new flags run_pipeline.py itself gained (see its
    # own DEFAULTS comment) -- forwarded to each per-capture subprocess below.
    "sam_checkpoint_path": Path("/scratch/ondemand32/irwinngo/models/sam_vit_h_4b8939.pth"),
    "u2net_checkpoint_path": Path("/scratch/ondemand32/irwinngo/models/u2net_human_seg.pth"),
    "wrap_script_dir": Path("/scratch/ondemand32/irwinngo/wrap_script_ava256/segmentation"),
    "facescape_mask_path": Path("/scratch/ondemand32/irwinngo/wrap_script_ava256/facescape_mask.txt"),
    "blendshape_root": Path("/scratch/ondemand32/irwinngo/wrap_script_ava256/blendshape"),
    "facescape_run_pipeline_path": Path("/scratch/ondemand32/irwinngo/wrap_script_ava256/facescape_run_pipeline.py"),
    # Ava-256's own equivalent of Nersemble's LINE_RENDERS_ROOT convention --
    # see render_wrapped_landmarks.py's render_keyline_video().
    "line_renders_root": Path("/scratch/ondemand32/irwinngo/line_renders_ava256"),
    # point_overlay.py's post-capture landmark point-overlay video
    # (<capture>_<camera>.mp4) -- same default as point_overlay.DEFAULT_OUTPUT_ROOT.
    "point_overlay_root": Path("/scratch/ondemand32/irwinngo/point_overlay_renders_ava256"),
    # render_mesh_overlay.py's post-capture wrapped-mesh-on-photo video (<capture>.mp4).
    "mesh_overlay_root": Path("/scratch/niwri/mesh_overlay_renders_ava256"),
    # FaceView's Ava-256 tab archives each capture's reviewed frame labels here
    # on Done: <capture>.csv with FRAME_ID,STATUS (Valid / Invalid / Rerun).
    "frame_label_path": Path("/scratch/ondemand32/irwinngo/ava256-labels"),
}

RERUN_STATUS = "Rerun"

POLL_INTERVAL_SECONDS = 60


@dataclass
class CaptureResult:
    capture_id: str
    passed: bool  # neutral-frame wrap succeeded (or was already done) -- gates keyline video, same meaning as before
    frames_total: int = 0
    frames_wrapped: int = 0
    frames_failed: int = 0
    frames_skipped_no_landmarks: int = 0
    skipped: bool = False  # no face mask yet -- not a failure, left for propagation


# Captures whose wrap failed earlier in this (--poll) run: their status stays "unreviewed",
# so they would otherwise be retried every sweep. Restart to retry.
FAILED_THIS_RUN: set[str] = set()


def discover_unreviewed_captures(ava256_data_root: Path, label_tracker_path: Path) -> list[str]:
    tracker = Ava256LabelTracker(label_tracker_path)
    all_statuses = tracker.get_all()
    captures = sorted(p.name for p in Path(ava256_data_root).iterdir() if p.is_dir())
    return [
        c for c in captures
        if tracker.get_status(c, all_statuses=all_statuses) == "unreviewed"
    ]


def read_rerun_frames(frame_label_path: Path, capture_id: str) -> list[str] | None:
    """Zero-padded frame ids labeled "Rerun" in <frame_label_path>/<capture>.csv
    (FRAME_ID,STATUS), in file order; None when the capture has no label CSV."""
    path = Path(frame_label_path) / f"{capture_id}.csv"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        return [row["FRAME_ID"].strip().zfill(6) for row in csv.DictReader(f)
                if row.get("STATUS", "").strip() == RERUN_STATUS]


def discover_rerun_captures(frame_label_path: Path) -> list[str]:
    """--rerun-only sweep: every capture whose label CSV has a "Rerun" frame."""
    return sorted(p.stem for p in Path(frame_label_path).glob("*.csv") if read_rerun_frames(frame_label_path, p.stem))


def read_segments(actor_dir: Path) -> dict[str, list[str]]:
    """seg_id -> ordered list of zero-padded 6-digit frame_ids, in
    frame_list.csv's own row order. Duplicated from run_neutral_skin_
    propagation.read_segments() rather than imported -- that module pulls in
    torch/CoTracker at import time just for this one small CSV-reading
    function, which this lightweight subprocess-dispatch script has no other
    reason to depend on."""
    path = actor_dir / "decoder" / "frame_list.csv"
    segments: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seg_id = row["seg_id"]
            frame_id = row["frame_id"].strip().zfill(6)
            segments.setdefault(seg_id, []).append(frame_id)
    return segments


def _run_pipeline_once(
    capture_id: str, frame_id: str | None, root_flags: list[str],
    log_dir: Path | None, gpu_id: str | None, dry_run: bool,
) -> bool:
    """Runs one run_pipeline.py subprocess -- the capture's neutral frame if
    frame_id is None, else that specific --frame override. Returns whether it
    succeeded (exit code 0, which also covers run_pipeline.py's own "already
    wrapped, skipping" idempotency no-op)."""
    tag = f"[capture={capture_id}" + (f" frame={frame_id}]" if frame_id else "]") + (f" gpu={gpu_id}" if gpu_id is not None else "")
    cmd = [sys.executable, str(PIPELINE_SCRIPT), capture_id, *root_flags]
    if frame_id is not None:
        cmd += ["--frame", frame_id]
    if dry_run:
        cmd.append("--dry-run")
    print("RUN  " + " ".join(cmd) + f"  {tag}")

    job_env = None
    if gpu_id is not None:
        job_env = os.environ.copy()
        job_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    if log_dir is None:
        returncode = subprocess.run(cmd, env=job_env).returncode
    else:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_name = f"{capture_id}.log" if frame_id is None else f"{capture_id}_{frame_id}.log"
        log_path = log_dir / log_name
        with log_path.open("w") as log_file:
            returncode = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=job_env).returncode

    if returncode != 0:
        print(f"FAIL {tag}: exit_code={returncode}")
        return False
    return True


def process_capture(
    capture_id: str, root_flags: list[str], log_dir: Path | None, gpu_id: str | None, dry_run: bool, args,
) -> CaptureResult:
    """Wraps capture_id's neutral frame first (required -- every other
    frame's target correspondence and face-ray-mask reuse depends on its
    wrapped_mesh.obj/face_ray_mask.json already existing, see run_pipeline.py).
    On success, unless --neutral-only was given, loops through every other
    frame_list.csv frame and wraps it too -- skipped (not failed) if
    run_neutral_skin_propagation.py hasn't produced any landmark data for it
    yet (mirrors wrap_script/run_pipeline_batch_all.py's own pre-flight
    skin_landmarks_complete() gate).

    Skipped (not failed) when the capture has no neutral face_ray_mask.json
    yet -- run_neutral_skin_propagation.py computes it. When every frame
    wrapped cleanly, the capture is moved to 'unconfirmed' here (each
    run_pipeline.py call gets --no-mark-unconfirmed)."""
    import mesh_utils
    import neutral_frame as neutral_frame_module

    ava256_data_root = Path(args.ava256_data_root)
    ava256_landmark_root = Path(args.ava256_landmark_root)
    actor_dir = mesh_utils.resolve_capture_dir(ava256_data_root, capture_id)
    neutral = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, ava256_landmark_root)
    neutral_frame_id = neutral["frame_id"]

    face_mask_path = Path(args.ava256_output_root) / capture_id / neutral_frame_id / "face_ray_mask.json"
    if not face_mask_path.exists():
        print(f"SKIP [capture={capture_id}]: no face mask at {face_mask_path} -- "
              "run run_neutral_skin_propagation.py (or its --mask-only) first")
        return CaptureResult(capture_id, passed=False, skipped=True)

    if args.rerun_only:
        return rerun_capture_frames(capture_id, neutral_frame_id, root_flags, log_dir, gpu_id, dry_run, args)

    neutral_ok = _run_pipeline_once(capture_id, None, root_flags, log_dir, gpu_id, dry_run)
    if not neutral_ok:
        return CaptureResult(capture_id, passed=False)

    result = CaptureResult(capture_id, passed=True)
    if args.neutral_only:
        return result

    segments = read_segments(actor_dir)
    if args.segments:
        segments = {seg: frames for seg, frames in segments.items() if seg in args.segments}
    if args.frame_stride > 1:
        # Every Nth listed frame of each segment (frame_list.csv order). Only the
        # wrapping is strided -- propagation tracks every frame.
        segments = {seg: frames[:: args.frame_stride] for seg, frames in segments.items()}
    if args.max_frames_per_segment:
        segments = {seg: frames[: args.max_frames_per_segment] for seg, frames in segments.items()}
    frame_ids = [fid for frames in segments.values() for fid in frames if fid != neutral_frame_id]

    landmark_frames = LandmarkStore(ava256_landmark_root, capture_id)
    for frame_id in frame_ids:
        result.frames_total += 1
        if not landmark_frames.has_frame(frame_id):
            result.frames_skipped_no_landmarks += 1
            continue
        ok = _run_pipeline_once(capture_id, frame_id, root_flags, log_dir, gpu_id, dry_run)
        if ok:
            result.frames_wrapped += 1
        else:
            result.frames_failed += 1

    print(
        f"[capture={capture_id}] frames: total={result.frames_total} wrapped={result.frames_wrapped} "
        f"failed={result.frames_failed} skipped_no_landmarks={result.frames_skipped_no_landmarks}"
    )
    if not dry_run and result.frames_failed == 0:
        tracker = Ava256LabelTracker(Path(args.label_tracker_path))
        if tracker.mark_unconfirmed(capture_id) is None:
            print(f"NOTE: not moving {capture_id} to 'unconfirmed' -- current status is {tracker.get_status(capture_id)!r}")
        else:
            print(f"[capture={capture_id}] marked 'unconfirmed'")
    return result


def rerun_capture_frames(
    capture_id: str, neutral_frame_id: str, root_flags: list[str], log_dir: Path | None,
    gpu_id: str | None, dry_run: bool, args,
) -> CaptureResult:
    """--rerun-only: re-wraps (forced) just the frames labeled "Rerun" in the
    capture's --frame-label-path CSV -- the neutral frame first if it is one of
    them, otherwise its existing wrap is left as is. Frames without landmark
    data are skipped (not failed). The capture's label_tracker.json status is
    not touched: its frames were already reviewed in FaceView."""
    rerun = read_rerun_frames(Path(args.frame_label_path), capture_id)
    if rerun is None:
        print(f"SKIP [capture={capture_id}]: no label CSV at {Path(args.frame_label_path) / (capture_id + '.csv')}")
        return CaptureResult(capture_id, passed=False, skipped=True)
    if not rerun:
        print(f"SKIP [capture={capture_id}]: no frames labeled {RERUN_STATUS!r}")
        return CaptureResult(capture_id, passed=False, skipped=True)
    print(f"[capture={capture_id}] {len(rerun)} frame(s) labeled {RERUN_STATUS!r}")

    result = CaptureResult(capture_id, passed=True)
    if neutral_frame_id in rerun:
        result.frames_total += 1
        if not _run_pipeline_once(capture_id, None, root_flags, log_dir, gpu_id, dry_run):
            result.frames_failed += 1
            return CaptureResult(capture_id, passed=False, frames_total=1, frames_failed=1)
        result.frames_wrapped += 1

    landmark_frames = LandmarkStore(Path(args.ava256_landmark_root), capture_id)
    for frame_id in rerun:
        if frame_id == neutral_frame_id:
            continue
        result.frames_total += 1
        if not landmark_frames.has_frame(frame_id):
            result.frames_skipped_no_landmarks += 1
            continue
        if _run_pipeline_once(capture_id, frame_id, root_flags, log_dir, gpu_id, dry_run):
            result.frames_wrapped += 1
        else:
            result.frames_failed += 1
    print(
        f"[capture={capture_id}] Rerun frames: total={result.frames_total} wrapped={result.frames_wrapped} "
        f"failed={result.frames_failed} skipped_no_landmarks={result.frames_skipped_no_landmarks}"
    )
    return result


def render_capture_keyline_video(capture_id: str, args) -> None:
    """Post-capture step: after every frame run_pipeline.py wrapped for this
    capture is on disk, render one keyline-only video across all of them
    (Ava-256's equivalent of Nersemble's own keyline-video convention -- see
    wrap_script/render_landmarks.py/batch_render_gt.py). Camera choice is
    derived fresh via classify_front_right_left() on the capture's own
    neutral-frame wrapped mesh (NOT hardcoded -- confirmed this session that
    no single camera id is front-facing for every actor's rig framing)."""
    import mesh_utils
    import neutral_frame as neutral_frame_module
    import render_wrapped_landmarks
    import camera_classify  # torch-free (face_ray_masking_ava256 imports torch)
    import camera_utils

    ava256_data_root = Path(args.ava256_data_root)
    ava256_output_root = Path(args.ava256_output_root)
    ava256_landmark_root = Path(args.ava256_landmark_root)

    actor_dir = mesh_utils.resolve_capture_dir(ava256_data_root, capture_id)
    neutral = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, ava256_landmark_root)
    neutral_frame_id = neutral["frame_id"]

    try:
        verts_world, faces = render_wrapped_landmarks.load_wrapped_mesh_world(ava256_output_root, capture_id, neutral_frame_id)
    except FileNotFoundError as exc:
        print(f"NOTE: skipping keyline video for {capture_id} -- {exc}")
        return

    with render_wrapped_landmarks.DEFAULT_TEMPLATE_POT_LIVE_PATH.open("r", encoding="utf-8") as f:
        pot_rows_by_index = {i: row for i, row in enumerate(json.load(f))}

    camera_ids = camera_utils.load_all_camera_ids(actor_dir)
    camera_params = {cid: camera_utils.load_camera(actor_dir, cid) for cid in camera_ids}
    front, _right, _left = camera_classify.classify_front_right_left(
        verts_world, faces, pot_rows_by_index, camera_ids, camera_params,
    )
    if not front:
        print(f"WARNING: no front-facing camera derived for {capture_id} -- skipping keyline video")
        return
    camera_id = sorted(front)[0]  # deterministic pick among equally-valid front cameras

    frame_ids = render_wrapped_landmarks.list_wrapped_frames_in_capture_order(
        actor_dir, ava256_output_root, capture_id, neutral_frame_id=neutral_frame_id,
    )
    render_wrapped_landmarks.render_keyline_video(
        capture_id, frame_ids, camera_id,
        ava256_data_root=ava256_data_root,
        ava256_output_root=ava256_output_root,
        line_renders_root=Path(args.line_renders_root),
    )


def render_capture_line_video(capture_id: str, args) -> None:
    """FaceView's line render overlay (render_capture_line_video.py): front | left | right
    keyline panels, <line_renders_root>/<capture>.mp4 + .csv for the Ava-256 tab."""
    import render_capture_line_video as rclv

    if rclv.render_capture(capture_id, force=True, wraps_root=Path(args.ava256_output_root),
                           data_root=Path(args.ava256_data_root), output_root=Path(args.line_renders_root),
                           labels_root=Path(args.frame_label_path),
                           label_tracker_path=Path(args.label_tracker_path)) != 0:
        raise RuntimeError("render_capture_line_video.py reported a failure")
    if not (Path(args.line_renders_root) / f"{capture_id}.mp4").exists():
        raise RuntimeError("no line render written (see its SKIP message above)")


def render_capture_mesh_overlay_video(capture_id: str, args) -> None:
    """The wrapped mesh shaded over the point-overlay video's camera (render_mesh_overlay.py)."""
    import mesh_utils
    import neutral_frame as neutral_frame_module
    import point_overlay
    import render_mesh_overlay
    import render_wrapped_landmarks

    roots = dict(
        ava256_data_root=Path(args.ava256_data_root),
        ava256_output_root=Path(args.ava256_output_root),
        ava256_landmark_root=Path(args.ava256_landmark_root),
    )
    actor_dir = mesh_utils.resolve_capture_dir(roots["ava256_data_root"], capture_id)
    neutral = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, roots["ava256_landmark_root"])
    camera_id = point_overlay.front_camera_id(capture_id, **roots)
    frame_ids = render_wrapped_landmarks.list_wrapped_frames_in_capture_order(
        actor_dir, roots["ava256_output_root"], capture_id, neutral_frame_id=neutral["frame_id"],
    )
    if render_mesh_overlay.render_mesh_overlay_video(
            capture_id, frame_ids, camera_id, ava256_data_root=roots["ava256_data_root"],
            ava256_output_root=roots["ava256_output_root"], output_root=Path(args.mesh_overlay_root)) is None:
        raise RuntimeError("no frame could be rendered")


def render_capture_review_videos(capture_id: str, args) -> bool:
    """The three FaceView review renders of a capture -- line render overlay, landmark
    error (point overlay) and wrapped mesh overlay -- then, if all three were written,
    the capture's camera image zips are deleted (they are re-downloaded on demand,
    see ava256_remote.py). Returns whether all three renders succeeded."""
    import ava256_remote
    import mesh_utils

    ok = True
    for label, render in (("line render overlay", render_capture_line_video),
                          ("landmark error (point overlay)", render_capture_point_overlay_video),
                          ("wrapped mesh overlay", render_capture_mesh_overlay_video)):
        try:
            render(capture_id, args)
        except Exception as exc:  # noqa: BLE001 -- a video-render failure shouldn't fail the whole sweep
            print(f"WARNING: {label} video failed for {capture_id}: {exc}")
            ok = False
    if args.keep_images:
        return ok
    if not ok:
        print(f"NOTE: keeping {capture_id}'s camera zips -- not every review render succeeded")
        return ok
    actor_dir = mesh_utils.resolve_capture_dir(Path(args.ava256_data_root), capture_id)
    count, freed = ava256_remote.delete_camera_zips(actor_dir)
    print(f"{capture_id}: renders done, deleted {count} camera zip(s) ({freed / 1e9:.1f} GB)")
    import neutral_frame as neutral_frame_module
    neutral = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, Path(args.ava256_landmark_root))
    count, freed = ava256_remote.delete_extracted_decoder(actor_dir, keep_frame_ids=[neutral["frame_id"]])
    print(f"{capture_id}: deleted {count} extracted kinematic_tracking/head_pose/keypoints_3d file(s) "
          f"({freed / 1e9:.1f} GB); re-downloaded on demand")
    return ok


def render_capture_point_overlay_video(capture_id: str, args) -> None:
    """Post-capture step next to render_capture_keyline_video(): one
    landmark point-overlay video (annotated vs. wrapped-mesh landmarks, see
    point_overlay.py) across every wrapped frame of the capture, written to
    --point-overlay-root on the capture's most frontal camera."""
    import mesh_utils
    import neutral_frame as neutral_frame_module
    import point_overlay
    import render_wrapped_landmarks

    roots = dict(
        ava256_data_root=Path(args.ava256_data_root),
        ava256_output_root=Path(args.ava256_output_root),
        ava256_landmark_root=Path(args.ava256_landmark_root),
    )
    actor_dir = mesh_utils.resolve_capture_dir(roots["ava256_data_root"], capture_id)
    neutral = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, roots["ava256_landmark_root"])
    frame_ids = render_wrapped_landmarks.list_wrapped_frames_in_capture_order(
        actor_dir, roots["ava256_output_root"], capture_id, neutral_frame_id=neutral["frame_id"],
    )
    # Same front | left | right cameras as the line render overlay.
    if point_overlay.render_point_overlay_panels_video(capture_id, frame_ids, **roots,
                                                       output_root=Path(args.point_overlay_root)) is None:
        raise RuntimeError("no frame could be rendered")


def run_sweep(args, root_flags: list[str]) -> tuple[int, int, int, int, int]:
    if args.captures:
        captures = args.captures
    elif args.rerun_only:
        captures = discover_rerun_captures(Path(args.frame_label_path))
    else:
        captures = discover_unreviewed_captures(Path(args.ava256_data_root), Path(args.label_tracker_path))
        if args.poll:
            captures = [c for c in captures if c not in FAILED_THIS_RUN]

    if not captures:
        print("No captures to process.")
        return 0, 0, 0, 0, 0

    passed = failed = 0
    frames_wrapped = frames_failed = frames_skipped = 0
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as executor:
        futures = {
            executor.submit(
                process_capture, capture_id, root_flags,
                Path(args.log_dir) if args.log_dir else None,
                args.gpu_ids[i % len(args.gpu_ids)] if args.gpu_ids else None,
                args.dry_run, args,
            ): capture_id
            for i, capture_id in enumerate(captures)
        }
        for future in as_completed(futures):
            result = future.result()
            frames_wrapped += result.frames_wrapped
            frames_failed += result.frames_failed
            frames_skipped += result.frames_skipped_no_landmarks
            if result.passed:
                passed += 1
                if not args.no_video and not args.dry_run:
                    render_capture_review_videos(result.capture_id, args)
            elif not result.skipped:
                failed += 1
                FAILED_THIS_RUN.add(result.capture_id)
    return passed, failed, frames_wrapped, frames_failed, frames_skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--captures", nargs="+", default=None, help="Explicit capture ids; omit to sweep every capture at 'unreviewed' status")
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
    parser.add_argument("--no-face-ray-masking", action="store_true")
    parser.add_argument("--force", action="store_true",
                         help="Forward run_pipeline.py's --force to every capture -- re-wrap even if label_tracker.json "
                              "already shows it done (normally skipped for free; use this to force a genuine re-wrap)")
    parser.add_argument("--line-renders-root", default=str(DEFAULTS["line_renders_root"]),
                         help="Output directory for the per-capture keyline video (Ava-256's own LINE_RENDERS_ROOT)")
    parser.add_argument("--point-overlay-root", default=str(DEFAULTS["point_overlay_root"]),
                         help="Output directory for the per-capture landmark point-overlay video (point_overlay.py)")
    parser.add_argument("--rewrap-error-px", type=float, default=12.0,
                        help="Per wrapped frame: drop landmarks whose annotated-vs-wrapped-mesh pixel error exceeds "
                             "this and rewrap without them (default 4; 0 disables)")
    parser.add_argument("--mesh-overlay-root", default=str(DEFAULTS["mesh_overlay_root"]),
                        help="render_mesh_overlay.py's wrapped-mesh-on-photo video, <capture>.mp4")
    parser.add_argument("--keep-images", action="store_true",
                        help="Keep each capture's camera image zips after its review renders "
                             "(default: delete them to save space; they are re-downloaded on demand)")
    parser.add_argument("--no-video", action="store_true",
                         help="Skip the automatic post-capture keyline video render (batch wrapping only)")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--gpu-ids", nargs="+", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--poll", action="store_true", help="Loop forever, re-sweeping every %ds (default: one-shot)" % POLL_INTERVAL_SECONDS)
    parser.add_argument("--segments", nargs="+", default=None,
                         help="Restrict the post-neutral frame sweep to these seg_ids only (same convention as "
                              "run_neutral_skin_propagation.py's own --segments)")
    parser.add_argument("--frame-stride", type=int, default=10,
                        help="Wrap every Nth frame of each segment (frame_list.csv order; Ava-256 already lists "
                             "every 4th capture frame). Default 10; 1 = every listed frame. The neutral frame is always wrapped.")
    parser.add_argument("--max-frames-per-segment", type=int, default=None,
                         help="Cap frames wrapped per segment in the post-neutral frame sweep (debug/testing)")
    parser.add_argument("--neutral-only", action="store_true",
                         help="Wrap only each capture's neutral frame, skipping the frame_list.csv sweep "
                              "(restores this script's old, pre-frame-loop behavior)")
    parser.add_argument("--rerun-only", action="store_true",
                         help="Re-wrap (forced) only the frames labeled 'Rerun' in each capture's --frame-label-path "
                              "CSV; without --captures, sweeps every capture with a label CSV that has Rerun frames")
    parser.add_argument("--frame-label-path", default=str(DEFAULTS["frame_label_path"]),
                         help="Directory of FaceView's archived Ava-256 frame labels (<capture>.csv: FRAME_ID,STATUS), "
                              "read by --rerun-only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.rerun_only and not Path(args.frame_label_path).is_dir():
        parser.error(f"--rerun-only needs --frame-label-path to be a directory: {args.frame_label_path}")

    ensure_label_tracker_file(Path(args.label_tracker_path))
    Path(args.ava256_landmark_root).mkdir(parents=True, exist_ok=True)
    Path(args.ava256_output_root).mkdir(parents=True, exist_ok=True)

    root_flags = [
        "--ava256-data-root", args.ava256_data_root,
        "--ava256-landmark-root", args.ava256_landmark_root,
        "--ava256-output-root", args.ava256_output_root,
        "--label-tracker-path", args.label_tracker_path,
        "--ava256-mesh-topology-path", args.ava256_mesh_topology_path,
        "--wrap-script-path", args.wrap_script_path,
        "--template-pot-path", args.template_pot_path,
        "--template-wrap-path", args.template_wrap_path,
        "--faceform-wrap-cmd-path", args.faceform_wrap_cmd_path,
        "--faceform-wrap-license-path", args.faceform_wrap_license_path,
        "--sam-checkpoint-path", args.sam_checkpoint_path,
        "--u2net-checkpoint-path", args.u2net_checkpoint_path,
        "--wrap-script-dir", args.wrap_script_dir,
        "--facescape-mask-path", args.facescape_mask_path,
        "--blendshape-root", args.blendshape_root,
        "--facescape-run-pipeline-path", args.facescape_run_pipeline_path,
    ]
    root_flags += ["--rewrap-error-px", str(args.rewrap_error_px)]
    if args.no_face_ray_masking:
        root_flags.append("--no-face-ray-masking")
    if args.force or args.rerun_only:  # Rerun frames are already wrapped
        root_flags.append("--force")
    # This script marks each capture 'unconfirmed' itself, after its frames.
    root_flags.append("--no-mark-unconfirmed")

    total_passed = total_failed = total_frames_wrapped = total_frames_failed = total_frames_skipped = 0
    while True:
        passed, failed, frames_wrapped, frames_failed, frames_skipped = run_sweep(args, root_flags)
        total_passed += passed
        total_failed += failed
        total_frames_wrapped += frames_wrapped
        total_frames_failed += frames_failed
        total_frames_skipped += frames_skipped
        print(
            f"Sweep complete: {passed} capture(s) passed, {failed} failed; "
            f"frames: {frames_wrapped} wrapped, {frames_failed} failed, {frames_skipped} skipped (no landmarks yet)"
        )
        if not args.poll:
            break
        time.sleep(POLL_INTERVAL_SECONDS)

    return 2 if (total_failed or total_frames_failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
