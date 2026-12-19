"""Marks a capture's frames Invalid when a wrapped ear vertex is too far from the ear annotation.

Landmarks checked (standard landmark indices): the ear tops 2 (left, world x > 0) and 9 (right), when they
were labeled on the capture's neutral frame, and the middle-ear points 4 (left) and 14 (right), which come
with every frame's propagated ears. (Ears 1 / 6, the lobes, are not checked; --ears overrides the list.)
A capture confirmed as "never ear" (ears covered) is skipped. For every wrapped frame of CAPTURE this
measures the distance in world units (mm) between

  * the wrapped mesh's vertex for that landmark (the template vertex the landmark's correspondence row of
    neutral_correspondence_without_eyes_POT.json lands on, wrapped mesh in Ava-256 world space) and
  * that frame's annotation: the x/y/z of the point in landmarks_ava-256/<capture>/ear_<frame>.json
    (propagated from the neutral frame; the ear tops are the head-pose-fixed ones headpose_ear_tops.py wrote).

Frames over the threshold -- --threshold-mm (default 12) for the ear tops 2 / 9, --middle-threshold-mm (default 12) for
the middle-ear points 4 / 14 -- are set to "Invalid" in the capture's review CSV
(line_renders_ava256/<capture>.csv, FaceView's Ava-256 tab) when they are still "unconfirmed" -- Valid /
Invalid / Rerun labels somebody set are never overwritten, as in check_ava256_skin_landmark_errors.py,
and the CSV is edited under the same per-capture lock FaceView's backend uses. A capture that has been
confirmed (its CSV was moved to ava256-labels/) is only measured.

--overwrite-labeled also overwrites Valid / Rerun labels on flagged frames (CSV backed up; a later run that finds such a
frame within the threshold again restores its old label). Dry run by default; --apply writes the labels. The report is /scratch/niwri/earfix/invalidated/<capture>.json
(distances for every frame and the frames this script set). On a later --apply, frames this script set
earlier that are still Invalid and are now within the threshold (re-wrapped, or the annotation fixed) go
back to "unconfirmed".

Usage:
    invalidate_ear_top_frames.py CAPTURE_ID [--threshold-mm 12] [--middle-threshold-mm 12] [--apply] [--frames F ...]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_ava256_skin_landmark_errors as chk  # noqa: E402  (capture_lock, read_csv, write_csv)
import extract_obj  # noqa: E402
import landmark_map  # noqa: E402
import landmark_store  # noqa: E402
import mesh_utils  # noqa: E402
import neutral_frame as neutral_frame_module  # noqa: E402
import render_wrapped_landmarks as rwl  # noqa: E402

DATA_ROOT = Path(os.environ.get("AVA256_DATA_ROOT", "/scratch/niwri/ava-256"))
LANDMARK_ROOT = Path(os.environ.get("AVA256_LANDMARK_ROOT", "/scratch/niwri/landmarks_ava-256"))
OUTPUT_ROOT = Path(os.environ.get("AVA256_OUTPUT_ROOT", "/scratch/niwri/ava_256_output"))
LINE_RENDERS_ROOT = Path(os.environ.get("LINE_RENDERS_ROOT", "/scratch/niwri/line_renders_ava256"))
REPORT_ROOT = Path("/scratch/niwri/earfix/invalidated")
BACKUP_ROOT = Path("/scratch/niwri/earfix/label_backups")
TOPOLOGY_PATH = SCRIPT_DIR / "face_topology.obj"
DEFAULT_THRESHOLD_MM = 12.0
DEFAULT_MIDDLE_THRESHOLD_MM = 12.0


MIDDLE_EAR_INDICES = (4, 14)  # left, right (world x > 0 is left, like the ear tops 2 / 9)


def measure(capture_id: str, only_frames: list[str] | None, ears: tuple[int, ...] | None = None) -> tuple[dict, dict]:
    """({frame: {landmark index: distance}}, {"neutral_frame", "ear_tops", "landmarks"}) for the capture's wrapped frames."""
    actor_dir = mesh_utils.resolve_capture_dir(DATA_ROOT, capture_id)
    neutral_id = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, LANDMARK_ROOT)["frame_id"]
    tops = landmark_map.load_ear_tops(LANDMARK_ROOT, capture_id, neutral_id)
    if landmark_map.ear_label_status(LANDMARK_ROOT, capture_id) == "never":
        return {}, {"neutral_frame": neutral_id, "ear_tops": [], "landmarks": [], "never_ear": True}
    wanted = set(ears) if ears else set(landmark_map.EAR_TOP_INDICES) | set(MIDDLE_EAR_INDICES)
    tops = {i: v for i, v in tops.items() if i in wanted}  # labeled ear tops
    checked = sorted(set(tops) | (wanted - set(landmark_map.EAR_TOP_INDICES)))  # + the unlabeled-kind landmarks
    info = {"neutral_frame": neutral_id, "ear_tops": sorted(tops), "landmarks": checked}
    if not checked:
        return {}, info
    extract_obj.FACE_TOPOLOGY_PATH = TOPOLOGY_PATH
    with rwl.DEFAULT_TEMPLATE_POT_LIVE_PATH.open() as f:
        pot_rows = json.load(f)
    landmark_frames = landmark_store.LandmarkStore(LANDMARK_ROOT, capture_id)
    frames = landmark_frames.frame_ids("ear")
    frames = [f for f in frames if f != neutral_id and (not only_frames or f in only_frames)]
    distances, vertex = {}, None
    info["unreadable"] = []  # wrapped_mesh.obj present but empty / not a mesh (a failed wrap): can't be measured, always Invalid
    for n, frame_id in enumerate(frames, 1):
        if not (OUTPUT_ROOT / capture_id / frame_id / "wrapped_mesh.obj").exists():
            continue
        try:
            annotation = {p["index"]: np.array([p["x"], p["y"], p["z"]], dtype=np.float64)
                          for p in landmark_frames.get(frame_id, "ear")["points"]}
        except (OSError, ValueError, KeyError, TypeError):
            continue
        try:
            verts, faces = rwl.load_wrapped_mesh_world(OUTPUT_ROOT, capture_id, frame_id)
        except (OSError, ValueError, KeyError, AttributeError):
            info["unreadable"].append(frame_id)
            continue
        if vertex is None:
            vertex = {i: mesh_utils.pot_row_vertex_index(faces, pot_rows[i]) for i in checked}
        distances[frame_id] = {i: float(np.linalg.norm(verts[vertex[i]] - annotation[i])) for i in checked if i in annotation}
        if n % 100 == 0:
            print(f"  {n}/{len(frames)} frames measured", flush=True)
    return distances, info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture_id")
    parser.add_argument("--threshold-mm", type=float, default=DEFAULT_THRESHOLD_MM)
    parser.add_argument("--middle-threshold-mm", type=float, default=DEFAULT_MIDDLE_THRESHOLD_MM,
                        help=f"Threshold for landmarks 4 / 14 (default {DEFAULT_MIDDLE_THRESHOLD_MM:g})")
    parser.add_argument("--apply", action="store_true", help="Write the labels (default: measure and report only)")
    parser.add_argument("--overwrite-labeled", action="store_true",
                        help="Also set frames somebody already labeled Valid / Rerun to Invalid (the CSV is backed up to "
                             "/scratch/niwri/earfix/label_backups/ and the old labels are kept in the report)")
    parser.add_argument("--frames", nargs="+", default=None, help="Only these frame ids")
    parser.add_argument("--ears", nargs="+", type=int, default=None,
                        help="Landmark indices to check (default: 2 9 4 14)")
    args = parser.parse_args()
    capture_id, threshold = args.capture_id, args.threshold_mm

    distances, info = measure(capture_id, args.frames, tuple(args.ears) if args.ears else None)
    if not info["landmarks"] and not info.get("unreadable"):
        why = "confirmed never-ear" if info.get("never_ear") else "no ear landmark to check"
        print(f"{capture_id}: {why} -- nothing to check")
        return 0
    middle_threshold = args.middle_threshold_mm
    limit = lambda i: middle_threshold if i in MIDDLE_EAR_INDICES else threshold  # noqa: E731
    over = {f: sorted(i for i, d in per.items() if d > limit(i)) for f, per in distances.items()}
    over = {f: ears for f, ears in over.items() if ears}
    over.update({f: [-1] for f in info.get("unreadable", [])})  # -1: no readable wrapped mesh
    worst = max((d for per in distances.values() for d in per.values()), default=0.0)
    print(f"{capture_id}: landmarks {info['landmarks']} (labeled ear tops {info['ear_tops']}); {len(distances)} wrapped frame(s) measured, "
          f"{len(over)} over {threshold:g} mm (ear tops) / {middle_threshold:g} mm (4, 14) (worst {worst:.1f} mm)")

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_ROOT / f"{capture_id}.json"
    try:
        saved = json.loads(report_path.read_text())
        previous, overwritten = set(saved.get("set_invalid", [])), dict(saved.get("overwritten", {}))
    except (OSError, ValueError):
        previous, overwritten = set(), {}
    report = {"capture_id": capture_id, "threshold_mm": threshold, "middle_threshold_mm": middle_threshold, "neutral_frame": info["neutral_frame"],
              "ear_tops": info["ear_tops"], "landmarks": info["landmarks"], "measured_at": time.time(), "distances_mm": distances,
              "over": over, "set_invalid": sorted(previous), "overwritten": overwritten, "applied": False}

    review_csv = LINE_RENDERS_ROOT / f"{capture_id}.csv"
    if args.apply:
        if not review_csv.exists():
            print(f"{capture_id}: no review CSV at {review_csv} (confirmed/archived or not rendered) -- labels not changed")
        else:
            set_now, kept, released, restored = set(), 0, set(), set()
            with chk.capture_lock(capture_id):
                if args.overwrite_labeled:
                    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
                    shutil.copy(review_csv, BACKUP_ROOT / f"{capture_id}_{int(time.time())}.csv")
                updated = []
                for frame_id, status in chk.read_csv(review_csv):
                    if frame_id in over and status == "unconfirmed":
                        updated.append((frame_id, "Invalid"))
                        set_now.add(frame_id)
                    elif frame_id in over and args.overwrite_labeled and status in ("Valid", "Rerun"):
                        overwritten[frame_id] = status
                        updated.append((frame_id, "Invalid"))
                        set_now.add(frame_id)
                    elif frame_id in overwritten and frame_id in distances and frame_id not in over and status == "Invalid":
                        updated.append((frame_id, overwritten.pop(frame_id)))  # back to the label it had
                        restored.add(frame_id)
                    elif frame_id in over and status != "Invalid":
                        kept += 1
                        updated.append((frame_id, status))
                    elif frame_id in previous and frame_id in distances and frame_id not in over and status == "Invalid":
                        updated.append((frame_id, "unconfirmed"))
                        released.add(frame_id)
                    else:
                        updated.append((frame_id, status))
                chk.write_csv(review_csv, updated)
            report["set_invalid"] = sorted((previous - released) | (set_now - set(overwritten)))
            report["overwritten"] = overwritten
            report["applied"] = True
            print(f"{capture_id}: set {len(set_now)} to Invalid, kept {kept} already-labeled, "
                  f"released {len(released)} earlier ones now within the threshold"
                  + (f"; overwrote {len([f for f in set_now if f in overwritten])} Valid/Rerun labels" if args.overwrite_labeled else "")
                  + (f"; restored {len(restored)} overwritten labels" if restored else ""))
    tmp = report_path.with_name(report_path.name + ".tmp")
    tmp.write_text(json.dumps(report))
    tmp.replace(report_path)
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
