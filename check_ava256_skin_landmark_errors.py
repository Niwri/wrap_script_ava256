#!/usr/bin/env python3
"""Ava-256 counterpart to wrap_script_facescape/check_skin_landmark_errors.py:
per-frame mean skin-landmark error of each wrap, and flags frames above a
threshold as "Invalid" in the capture's review CSV (FaceView's Ava-256 tab).

For every frame listed in line_renders_ava256/<capture>.csv:
  - target points: the frame's target_correspondence_filtered.json (where the
    wrap was asked to put each landmark),
  - wrap points:   the frame's neutral_correspondence_filtered.json POT rows
    evaluated on its wrapped_mesh.obj (where the wrap actually put them),
  - skin rows only (original correspondence index >= 74, recovered from the
    non-empty rows of target_correspondence.json, which line up 1:1 with the
    filtered files),
  - both taken back to world space (capture's dynamic_transform_params.npz)
    and projected into the capture's most frontal camera (images are 667 px
    wide); error = mean 2D distance in pixels. The 3D mean (world units) is
    recorded too.

Chin check: the wrap's chin (standard landmark 50, its POT row on the
wrapped_mesh.obj, back in world space) vs. that frame's keypoints_3d chin
(keypoint id landmark_map.STANDARD_INDEX_TO_KEYPOINT3D_ID[50]), projected into
the same camera; frames where keypoints_3d has no chin are not chin-checked.

Writes line_renders_ava256/skin_errors/<capture>.json:
    {"camera": ..., "threshold_px": ..., "chin_threshold_px": ...,
     "frames": {frame_id: {"px": .., "world": .., "n": .., "chin_px": ..}}}
which FaceView's Ava-256 tab shows per frame. With --apply, frames whose mean
skin error exceeds --threshold OR whose chin is more than --chin-threshold
(default 20 px) from the keypoints_3d chin, and whose CSV status is still
"unconfirmed", are set to "Invalid" (under the same per-capture lock FaceView's backend uses). Labels
you already set (Valid/Invalid/Rerun) are never overwritten, and captures
already finished with Done (archived CSV) are skipped.

Usage:
    python3 check_ava256_skin_landmark_errors.py [--threshold 4.0] [--chin-threshold 20] [--captures ...] [--parallel 16] [--apply]
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import trimesh

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import camera_classify  # noqa: E402
import camera_utils  # noqa: E402
import dynamic_transform  # noqa: E402
import landmark_error_filter  # noqa: E402
import landmark_map  # noqa: E402
import mesh_utils  # noqa: E402
from render_capture_line_video import EAR_INDICES, NOSE_TIP_INDEX  # noqa: E402

# Roots come from .env (run_wrapping_batch.sh's variables); a variable set in the shell wins.
WRAPS_ROOT = Path(os.environ.get("AVA256_OUTPUT_ROOT", "/scratch/niwri/ava_256_output"))
DATA_ROOT = Path(os.environ.get("AVA256_DATA_ROOT", "/scratch/niwri/ava-256"))
LANDMARK_ROOT = Path(os.environ.get("AVA256_LANDMARK_ROOT", "/scratch/niwri/landmarks_ava-256"))
REVIEW_ROOT = Path(os.environ.get("LINE_RENDERS_ROOT", "/scratch/niwri/line_renders_ava256"))  # <capture>.csv, FaceView's line_renders_ava256_root
ERRORS_DIR = REVIEW_ROOT / "skin_errors"
LOCK_DIR = REVIEW_ROOT / ".locks"  # same per-capture lock as FaceView's services/ava256_labels.py
DEFAULT_THRESHOLD_PX = 4.0
DEFAULT_CHIN_THRESHOLD_PX = 20.0
DEFAULT_WITH_DROPPED_THRESHOLD_PX = 20.0  # px_with_dropped: catches frames whose wrap discarded many landmarks (px alone only sees the survivors)
FROM_SAVED = False  # --from-saved: reuse skin_errors/<capture>.json instead of re-measuring
WITH_DROPPED_THRESHOLD_PX = DEFAULT_WITH_DROPPED_THRESHOLD_PX
CHIN_INDEX = 50  # standard chin landmark
CHIN_KEYPOINT3D_ID = landmark_map.STANDARD_INDEX_TO_KEYPOINT3D_ID[CHIN_INDEX]
NUM_STANDARD_LANDMARKS = 74
ERROR_ROOTS = dict(ava256_data_root=DATA_ROOT, ava256_output_root=WRAPS_ROOT, ava256_landmark_root=LANDMARK_ROOT)


@contextmanager
def capture_lock(capture_id: str):
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    with (LOCK_DIR / f"{capture_id}.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_csv(path: Path) -> list[tuple[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return [(row["FRAME_ID"], row["STATUS"]) for row in csv.DictReader(f)]


def write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["FRAME_ID", "STATUS"])
        writer.writerows(rows)
    tmp.replace(path)


def frontal_camera(actor_dir: Path, verts_world: np.ndarray, faces: np.ndarray, pot_rows: dict) -> tuple[str, np.ndarray, np.ndarray]:
    """Most frontal calibrated camera (no image needed): the front set from
    classify_front_right_left, then nose-tip-minus-ear-midpoint alignment."""
    ids = camera_utils.load_all_camera_ids(actor_dir)
    params = {c: camera_utils.load_camera(actor_dir, c) for c in ids}
    front, _, _ = camera_classify.classify_front_right_left(verts_world, faces, pot_rows, ids, params)
    ears = np.mean([mesh_utils.pot_row_world_xyz(verts_world, faces, pot_rows[i]) for i in EAR_INDICES], axis=0)
    nose = mesh_utils.pot_row_world_xyz(verts_world, faces, pot_rows[NOSE_TIP_INDEX])
    fwd = (nose - ears) / np.linalg.norm(nose - ears)

    def frontalness(c):
        v = camera_utils.camera_center_world(params[c][1]) - ears
        return float(np.dot(v / np.linalg.norm(v), fwd))

    cam = max(sorted(front) or sorted(ids), key=frontalness)
    return cam, *params[cam]


def frame_error(capture_id: str, frame_id: str) -> dict | None:
    """Per-frame errors of the wrapped frame against the annotated landmarks, from
    landmark_error_filter.landmark_errors_px (pixel distance, averaged over each landmark's facing
    cameras; the same measure run_pipeline.py's drop-and-rewrap pass uses -- it needs the camera
    calibration only, no images and no keypoints_3d download). The wrap's own correspondence files
    can't be used for this any more: the drop/rewrap and SAM filters remove rows from them, so they no
    longer line up with target_correspondence.json.
      px      mean error over the skin landmarks (index >= 74) the final wrap was asked to hit -- i.e. not the
              ones run_pipeline.py's rewrap pass dropped (those are >4 px by definition, so counting them
              would flag nearly every frame; px_with_dropped has them in)
      chin_px the chin (standard landmark 50) -- annotated from keypoints_3d
      dropped how many landmarks run_pipeline.py's rewrap pass had dropped (landmark_error_filter.json)"""
    errors = landmark_error_filter.landmark_errors_px(capture_id, frame_id, **ERROR_ROOTS)
    dropped: set[int] = set()
    in_wrap: set[int] | None = None
    try:
        record = json.loads((WRAPS_ROOT / capture_id / frame_id / "landmark_error_filter.json").read_text())
        dropped = {int(i) for i in record["dropped"]}
        in_wrap = {int(i) for i in record["errors_px"]} - dropped  # what the final wrap was actually asked to hit
    except (OSError, KeyError, ValueError):
        pass
    measured = {i: e for i, e in errors.items() if in_wrap is None or i in in_wrap}
    skin = [e for i, e in measured.items() if i >= NUM_STANDARD_LANDMARKS]
    skin_all = [e for i, e in errors.items() if i >= NUM_STANDARD_LANDMARKS]
    out: dict = {}
    if CHIN_INDEX in errors:
        if in_wrap is None or CHIN_INDEX in in_wrap:
            out["chin_px"] = round(float(errors[CHIN_INDEX]), 3)
        else:
            out["chin_excluded"] = True  # the filters kept the chin out of the wrap: nothing to check it against
    if not skin:
        # Every skin landmark was dropped (the filters removed them all: a failed wrap). Nothing is left to measure the wrap
        # by, so the dropped ones' error stands in (px_with_dropped > WITH_DROPPED_THRESHOLD_PX flags the frame).
        if skin_all:
            return {"n": 0, "px_with_dropped": round(float(np.mean(skin_all)), 3), "dropped": len(dropped), **out}
        return out or None
    return {"px": round(float(np.mean(skin)), 3), "n": len(skin), "px_with_dropped": round(float(np.mean(skin_all)), 3),
            "dropped": len(dropped), **out}


def process_capture(capture_id: str, threshold: float, chin_threshold: float, apply: bool, pot_rows: dict) -> dict:
    """check_capture(), then drops per-frame keypoints_3d files that were downloaded again for it
    (file-count quota) -- the neutral frame's file stays."""
    try:
        return check_capture(capture_id, threshold, chin_threshold, apply, pot_rows)
    finally:
        if os.environ.get("KEEP_EXTRACTED") != "1":
            import ava256_remote
            try:
                neutral = json.loads((LANDMARK_ROOT / capture_id / "neutral_frame.json").read_text())["frame_id"]
            except (OSError, KeyError, ValueError):
                neutral = None
            ava256_remote.delete_extracted_decoder(DATA_ROOT / capture_id, keep_frame_ids=[neutral] if neutral else [])


def check_capture(capture_id: str, threshold: float, chin_threshold: float, apply: bool, pot_rows: dict) -> dict:
    review_csv = REVIEW_ROOT / f"{capture_id}.csv"
    rows = read_csv(review_csv)
    if not rows:
        return {"capture": capture_id, "frames": 0}
    camera_id = "all facing cameras"
    errors: dict[str, dict] = {}
    failed = 0
    saved = ERRORS_DIR / f"{capture_id}.json"
    for frame_id, _status in ([] if FROM_SAVED and saved.exists() else rows):
        try:
            err = frame_error(capture_id, frame_id)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            if not failed:
                print(f"  {capture_id}/{frame_id}: {exc!r}", flush=True)
            failed += 1
            continue
        if err is not None:
            errors[frame_id] = err

    released: set[str] = set()
    if FROM_SAVED and saved.exists():
        errors = json.loads(saved.read_text())["frames"]
        # Saved results from before the chin-exclusion rule: a chin that run_pipeline.py's filters kept out of the wrap
        # is not checked. Frames that were flagged for that chin alone are released again (see below).
        for frame_id, e in errors.items():
            if "chin_px" not in e:
                continue
            try:
                record = json.loads((WRAPS_ROOT / capture_id / frame_id / "landmark_error_filter.json").read_text())
                in_wrap = {int(i) for i in record["errors_px"]} - {int(i) for i in record["dropped"]}
            except (OSError, KeyError, ValueError):
                continue
            if CHIN_INDEX not in in_wrap:
                if e["chin_px"] > chin_threshold:
                    released.add(frame_id)
                del e["chin_px"]
                e["chin_excluded"] = True
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ERRORS_DIR / f"{capture_id}.json.tmp"
    tmp.write_text(json.dumps({"camera": camera_id, "threshold_px": threshold, "chin_threshold_px": chin_threshold,
                               "frames": errors}))
    tmp.replace(ERRORS_DIR / f"{capture_id}.json")

    skin_over = {f for f, e in errors.items() if e.get("px", 0.0) > threshold}
    chin_over = {f for f, e in errors.items() if e.get("chin_px", 0.0) > chin_threshold}
    dropped_over = {f for f, e in errors.items() if e.get("px_with_dropped", 0.0) > WITH_DROPPED_THRESHOLD_PX}
    over = skin_over | chin_over | dropped_over
    flagged = kept_label = unflagged = 0
    if apply and released - over:
        with capture_lock(capture_id):
            if review_csv.exists():
                current = read_csv(review_csv)
                updated = []
                for frame_id, status in current:
                    if frame_id in released - over and status == "Invalid":
                        updated.append((frame_id, "unconfirmed"))
                        unflagged += 1
                    else:
                        updated.append((frame_id, status))
                write_csv(review_csv, updated)
    if apply and over:
        with capture_lock(capture_id):
            if review_csv.exists():  # not moved away by Done meanwhile
                current = read_csv(review_csv)
                updated = []
                for frame_id, status in current:
                    if frame_id in over and status == "unconfirmed":
                        updated.append((frame_id, "Invalid"))
                        flagged += 1
                    else:
                        if frame_id in over:
                            kept_label += 1
                        updated.append((frame_id, status))
                write_csv(review_csv, updated)
    return {"capture": capture_id, "camera": camera_id, "frames": len(rows), "measured": len(errors), "failed": failed,
            "over": len(over), "skin_over": len(skin_over), "chin_over": len(chin_over), "dropped_over": len(dropped_over),
            "chin_checked": sum(1 for e in errors.values() if "chin_px" in e),
            "flagged": flagged, "kept_existing_label": kept_label, "unflagged": unflagged,
            "median_px": float(np.median([e["px"] for e in errors.values() if "px" in e]))
            if any("px" in e for e in errors.values()) else None,
            "median_chin_px": float(np.median([e["chin_px"] for e in errors.values() if "chin_px" in e]))
            if any("chin_px" in e for e in errors.values()) else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_PX,
                        help=f"Mean skin landmark pixel error above which a frame is flagged (default {DEFAULT_THRESHOLD_PX})")
    parser.add_argument("--chin-threshold", type=float, default=DEFAULT_CHIN_THRESHOLD_PX,
                        help=f"Chin-vs-keypoints_3d-chin pixel distance above which a frame is flagged (default {DEFAULT_CHIN_THRESHOLD_PX})")
    parser.add_argument("--captures", nargs="*", default=None, help="Only these captures (default: every capture in review)")
    parser.add_argument("--with-dropped-threshold", type=float, default=DEFAULT_WITH_DROPPED_THRESHOLD_PX,
                        help="Mean error over ALL annotated skin landmarks, dropped ones included, above which a frame is flagged "
                             f"(default {DEFAULT_WITH_DROPPED_THRESHOLD_PX})")
    parser.add_argument("--from-saved", action="store_true", help="Reuse skin_errors/<capture>.json instead of re-measuring (re-apply new thresholds quickly)")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--apply", action="store_true", help="Set flagged, still-unconfirmed frames to Invalid in the CSV")
    args = parser.parse_args()
    global FROM_SAVED, WITH_DROPPED_THRESHOLD_PX
    FROM_SAVED, WITH_DROPPED_THRESHOLD_PX = args.from_saved, args.with_dropped_threshold

    captures = sorted(p.stem for p in REVIEW_ROOT.glob("*.csv") if "--" in p.stem)
    if args.captures:
        captures = [c for c in captures if c in set(args.captures)]
    print(f"{len(captures)} capture(s) in review (Done/archived captures are skipped); threshold {args.threshold}px, chin threshold {args.chin_threshold}px; "
          f"{'APPLY' if args.apply else 'dry run -- errors saved, CSVs unchanged'}")
    with (SCRIPT_DIR / "neutral_correspondence_without_eyes_POT_all_live.json").open() as f:
        pot_rows = dict(enumerate(json.load(f)))

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futures = {pool.submit(process_capture, c, args.threshold, args.chin_threshold, args.apply, pot_rows): c for c in captures}
        for future in as_completed(futures):
            capture_id = futures[future]
            try:
                r = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"FAIL {capture_id}: {exc!r}", flush=True)
                continue
            results.append(r)
            if r.get("over"):
                med = "n/a" if r["median_px"] is None else f"{r['median_px']:.2f}px"
                chin_med = "n/a" if r["median_chin_px"] is None else f"{r['median_chin_px']:.2f}px"
                print(f"{capture_id}: {r['over']}/{r['measured']} frame(s) flagged -- skin > {args.threshold}px: {r['skin_over']}, "
                      f"chin > {args.chin_threshold}px: {r['chin_over']} of {r['chin_checked']} checked "
                      f"(median skin {med}, chin {chin_med}, cam {r['camera']})"
                      + (f"; set {r['flagged']} to Invalid, left {r['kept_existing_label']} already-labeled" if args.apply else ""),
                      flush=True)

    total = sum(r.get("measured", 0) for r in results)
    over = sum(r.get("over", 0) for r in results)
    print(f"\n{len(results)} capture(s), {total} frame(s) measured, {over} flagged "
          f"({sum(r.get('skin_over', 0) for r in results)} skin > {args.threshold}px, "
          f"{sum(r.get('chin_over', 0) for r in results)} chin > {args.chin_threshold}px of "
          f"{sum(r.get('chin_checked', 0) for r in results)} chin-checked) "
          f"({sum(r.get('failed', 0) for r in results)} frame(s) couldn't be measured)"
          + (f"; {sum(r.get('flagged', 0) for r in results)} set to Invalid" if args.apply else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
