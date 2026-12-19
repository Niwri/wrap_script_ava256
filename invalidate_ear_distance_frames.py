"""Marks frames Invalid when the distance between the wrapped mesh's ear landmarks 4 (left middle ear) and 14 (right middle
ear) differs from a reference frame's by more than a threshold.

The distance is measured in world units (mm) between the wrapped mesh's vertices for landmark 4 and landmark 14 (the template
vertices their correspondence rows land on). --reference-frame is a frame whose ear distance is right; a frame is flagged when
|distance - reference distance| > --threshold-mm (default 5). Without --apply it only measures. --apply writes "Invalid" to the
capture's review CSV (line_renders_ava256/<capture>.csv, under the capture lock) for frames that are still "unconfirmed";
Valid / Rerun frames change only with --overwrite-labeled; a confirmed (Done) capture only with --include-archived (CSV backed up
to /scratch/niwri/earfix/label_backups/). Frames this script set earlier that are now within the threshold go back to
"unconfirmed" on a later --apply (Valid / Rerun overwritten ones back to their old label).

Usage:
    invalidate_ear_distance_frames.py CAPTURE (--reference-frame 084510 | --reference-mean) [--threshold-mm 5] [--apply] [--overwrite-labeled] [--include-archived]
Report: /scratch/niwri/earfix/ear_distance/<capture>.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_ava256_skin_landmark_errors as chk  # noqa: E402
import extract_obj  # noqa: E402
import mesh_utils  # noqa: E402
import render_wrapped_landmarks as rwl  # noqa: E402

OUTPUT_ROOT = Path(os.environ.get("AVA256_OUTPUT_ROOT", "/scratch/niwri/ava_256_output"))
REVIEW_ROOT = Path(os.environ.get("LINE_RENDERS_ROOT", "/scratch/niwri/line_renders_ava256"))
ARCHIVE_ROOT = Path(os.environ.get("FRAME_LABEL_PATH", "/scratch/niwri/ava256-labels"))
REPORT_ROOT = Path("/scratch/niwri/earfix/ear_distance")
BACKUP_ROOT = Path("/scratch/niwri/earfix/label_backups")
LEFT_MIDDLE, RIGHT_MIDDLE = 4, 14


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture_id")
    parser.add_argument("--reference-frame", default=None, help="a frame whose 4-14 distance is right; or use --reference-mean")
    parser.add_argument("--reference-mean", action="store_true", help="use the mean 4-14 distance of all measured frames as the reference")
    parser.add_argument("--threshold-mm", type=float, default=5.0)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--overwrite-labeled", action="store_true")
    parser.add_argument("--include-archived", action="store_true")
    args = parser.parse_args()
    cap = args.capture_id
    review, archive = REVIEW_ROOT / f"{cap}.csv", ARCHIVE_ROOT / f"{cap}.csv"
    csv_path = review if review.exists() else archive if archive.exists() else None
    if csv_path is None:
        print(f"{cap}: no label CSV"); return 1
    archived = csv_path == archive
    extract_obj.FACE_TOPOLOGY_PATH = SCRIPT_DIR / "face_topology.obj"
    with rwl.DEFAULT_TEMPLATE_POT_LIVE_PATH.open() as f:
        pot = json.load(f)

    def distance(frame_id: str) -> float | None:
        try:
            verts, faces = rwl.load_wrapped_mesh_world(OUTPUT_ROOT, cap, frame_id)
            a, b = (np.asarray(mesh_utils.pot_row_world_xyz(verts, faces, pot[i])) for i in (LEFT_MIDDLE, RIGHT_MIDDLE))
            return float(np.linalg.norm(a - b))
        except (OSError, ValueError, KeyError, AttributeError):
            return None

    rows = chk.read_csv(csv_path)
    if not args.reference_frame and not args.reference_mean:
        parser.error("give --reference-frame or --reference-mean")
    with ThreadPoolExecutor(8) as pool:
        measured = list(pool.map(lambda r: distance(r[0]), rows))
    dist = {f: d for (f, _), d in zip(rows, measured) if d is not None}
    if args.reference_mean:
        if not dist:
            print(f"{cap}: no readable wraps"); return 1
        ref = float(np.mean(list(dist.values()))); args.reference_frame = "mean"
    else:
        ref = distance(args.reference_frame)
        if ref is None:
            print(f"{cap}: no readable wrap for the reference frame {args.reference_frame}"); return 1
    dev = {f: d - ref for f, d in dist.items()}
    over = {f for f, x in dev.items() if abs(x) > args.threshold_mm}
    status = dict(rows)
    print(f"{cap}: reference {args.reference_frame} = {ref:.1f} mm; {len(dist)} wrapped frame(s) measured, {len(over)} differ by more than "
          f"{args.threshold_mm:g} mm ({sum(status[f] == 'unconfirmed' for f in over)} unconfirmed, "
          f"{sum(status[f] in ('Valid', 'Rerun') for f in over)} Valid/Rerun, {sum(status[f] == 'Invalid' for f in over)} already Invalid)")

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_ROOT / f"{cap}.json"
    try:
        saved = json.loads(report_path.read_text())
        previous, overwritten = set(saved.get("set_invalid", [])), dict(saved.get("overwritten", {}))
    except (OSError, ValueError):
        previous, overwritten = set(), {}
    report = {"capture_id": cap, "reference_frame": args.reference_frame, "reference_mm": ref, "threshold_mm": args.threshold_mm,
              "distance_mm": dist, "over": sorted(over), "set_invalid": sorted(previous), "overwritten": overwritten, "applied": False,
              "measured_at": time.time()}
    if args.apply and (not archived or args.include_archived):
        with chk.capture_lock(cap):
            BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
            shutil.copy(csv_path, BACKUP_ROOT / f"{cap}_{int(time.time())}_eardist.csv")
            updated, set_now, released = [], set(), set()
            for frame_id, st in chk.read_csv(csv_path):
                if frame_id in over and st == "unconfirmed":
                    updated.append((frame_id, "Invalid")); set_now.add(frame_id)
                elif frame_id in over and args.overwrite_labeled and st in ("Valid", "Rerun"):
                    overwritten[frame_id] = st; updated.append((frame_id, "Invalid")); set_now.add(frame_id)
                elif frame_id in overwritten and frame_id in dist and frame_id not in over and st == "Invalid":
                    updated.append((frame_id, overwritten.pop(frame_id)))
                elif frame_id in previous and frame_id in dist and frame_id not in over and st == "Invalid":
                    updated.append((frame_id, "unconfirmed")); released.add(frame_id)
                else:
                    updated.append((frame_id, st))
            chk.write_csv(csv_path, updated)
        report["set_invalid"] = sorted((previous - released) | (set_now - set(overwritten)))
        report["overwritten"], report["applied"] = overwritten, True
        print(f"{cap}: set {len(set_now)} to Invalid, released {len(released)} earlier ones now within the threshold")
    elif args.apply:
        print(f"{cap}: confirmed (Done) capture -- labels not changed (--include-archived to write them)")
    tmp = report_path.with_name(report_path.name + ".tmp")
    tmp.write_text(json.dumps(report)); tmp.replace(report_path)
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
