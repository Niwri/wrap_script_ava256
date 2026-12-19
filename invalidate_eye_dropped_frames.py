"""Marks frames Invalid when their wrap lost more than one eye landmark on the same eye.

Eye landmarks (standard indices, point_overlay.py's eye groups): left 71, 16, 13, 11, 15, 17; right 35, 33, 32, 65, 34, 36.
A frame's eye landmark counts as dropped when it is not a target of the final wrap: left out before the wrap (keypoints_3d
had no keypoint for it, the SAM landmark filter) or dropped by the 4 px drop-and-rewrap pass. Read from the frame's
landmark_error_filter.json (errors_px = the landmarks that were in the wrap's correspondence, dropped = the ones the 4 px pass
then removed). Frames without that file (wrapped before it existed) are skipped and counted.

A frame is flagged when either eye dropped more than --max-dropped (default 1) of its own landmarks (left and right counted separately). Without --apply it only measures.
--apply writes "Invalid" to the capture's review CSV (line_renders_ava256/<capture>.csv, under the capture lock) for frames
that are still "unconfirmed". Frames labeled Valid / Rerun are changed only with --overwrite-labeled, and confirmed (Done)
captures -- whose labels are in ava256-labels/<capture>.csv -- only with --include-archived (CSVs backed up to
/scratch/niwri/earfix/label_backups/). Frames this script set earlier that now drop few enough (re-wrapped) go back to
"unconfirmed" on a later --apply (Valid/Rerun overwritten ones back to their old label).

Usage:
    invalidate_eye_dropped_frames.py [CAPTURE ...] [--all] [--max-dropped 1] [--apply] [--overwrite-labeled] [--include-archived]
Report per capture: /scratch/niwri/earfix/eye_dropped/<capture>.json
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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_ava256_skin_landmark_errors as chk  # noqa: E402  (capture_lock, read_csv, write_csv)

OUTPUT_ROOT = Path(os.environ.get("AVA256_OUTPUT_ROOT", "/scratch/niwri/ava_256_output"))
REVIEW_ROOT = Path(os.environ.get("LINE_RENDERS_ROOT", "/scratch/niwri/line_renders_ava256"))
ARCHIVE_ROOT = Path(os.environ.get("FRAME_LABEL_PATH", "/scratch/niwri/ava256-labels"))
REPORT_ROOT = Path("/scratch/niwri/earfix/eye_dropped")
BACKUP_ROOT = Path("/scratch/niwri/earfix/label_backups")
LEFT_EYE = (71, 16, 13, 11, 15, 17)
RIGHT_EYE = (35, 33, 32, 65, 34, 36)
EYE = LEFT_EYE + RIGHT_EYE


def dropped_eye_landmarks(capture_id: str, frame_id: str) -> list[int] | None:
    """Eye landmarks missing from the final wrap's targets; None if the frame has no landmark_error_filter.json."""
    try:
        record = json.loads((OUTPUT_ROOT / capture_id / frame_id / "landmark_error_filter.json").read_text())
        dropped = {int(i) for i in record["dropped"]}
        in_wrap = {int(i) for i in record["errors_px"]} - dropped
    except (OSError, KeyError, ValueError):
        return None
    return [i for i in EYE if i not in in_wrap]


def process(capture_id: str, max_dropped: int, apply: bool, overwrite_labeled: bool, include_archived: bool) -> dict:
    review, archive = REVIEW_ROOT / f"{capture_id}.csv", ARCHIVE_ROOT / f"{capture_id}.csv"
    csv_path = review if review.exists() else archive if archive.exists() else None
    archived = csv_path == archive
    if csv_path is None:
        return {"capture": capture_id, "skipped": "no label CSV"}
    rows = chk.read_csv(csv_path)
    with ThreadPoolExecutor(8) as pool:
        result = list(pool.map(lambda r: dropped_eye_landmarks(capture_id, r[0]), rows))
    dropped = {f: d for (f, _), d in zip(rows, result) if d is not None}
    over = {f: d for f, d in dropped.items()
            if max(sum(i in LEFT_EYE for i in d), sum(i in RIGHT_EYE for i in d)) > max_dropped}
    status = dict(rows)
    summary = {"capture": capture_id, "archived": archived, "frames": len(rows), "no_filter_file": len(rows) - len(dropped), "over": len(over),
               "over_unconfirmed": sum(status[f] == "unconfirmed" for f in over), "over_valid_rerun": sum(status[f] in ("Valid", "Rerun") for f in over),
               "over_invalid": sum(status[f] == "Invalid" for f in over), "set": 0, "released": 0, "overwritten": 0}
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_ROOT / f"{capture_id}.json"
    try:
        saved = json.loads(report_path.read_text())
        previous, overwritten = set(saved.get("set_invalid", [])), dict(saved.get("overwritten", {}))
    except (OSError, ValueError):
        previous, overwritten = set(), {}
    report = {"capture_id": capture_id, "max_dropped": max_dropped, "measured_at": time.time(), "dropped_eye": dropped, "over": sorted(over),
              "set_invalid": sorted(previous), "overwritten": overwritten, "applied": False}
    if apply and (not archived or include_archived):
        with chk.capture_lock(capture_id):
            BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
            shutil.copy(csv_path, BACKUP_ROOT / f"{capture_id}_{int(time.time())}_eye.csv")
            updated, set_now, released = [], set(), set()
            for frame_id, st in chk.read_csv(csv_path):
                if frame_id in over and st == "unconfirmed":
                    updated.append((frame_id, "Invalid")); set_now.add(frame_id)
                elif frame_id in over and overwrite_labeled and st in ("Valid", "Rerun"):
                    overwritten[frame_id] = st; updated.append((frame_id, "Invalid")); set_now.add(frame_id)
                elif frame_id in overwritten and frame_id in dropped and frame_id not in over and st == "Invalid":
                    updated.append((frame_id, overwritten.pop(frame_id)))
                elif frame_id in previous and frame_id in dropped and frame_id not in over and st == "Invalid":
                    updated.append((frame_id, "unconfirmed")); released.add(frame_id)
                else:
                    updated.append((frame_id, st))
            chk.write_csv(csv_path, updated)
        report["set_invalid"] = sorted((previous - released) | (set_now - set(overwritten)))
        report["overwritten"], report["applied"] = overwritten, True
        summary.update(set=len(set_now), released=len(released), overwritten=len([f for f in set_now if f in overwritten]))
    tmp = report_path.with_name(report_path.name + ".tmp")
    tmp.write_text(json.dumps(report)); tmp.replace(report_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("captures", nargs="*")
    parser.add_argument("--all", action="store_true", help="every capture with a review or archived label CSV")
    parser.add_argument("--max-dropped", type=int, default=1)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--overwrite-labeled", action="store_true")
    parser.add_argument("--include-archived", action="store_true")
    args = parser.parse_args()
    caps = args.captures or []
    if args.all:
        caps = sorted({p.stem for p in REVIEW_ROOT.glob("*.csv")} | {p.stem for p in ARCHIVE_ROOT.glob("*.csv")})
    totals: dict[str, int] = {}
    for cap in caps:
        s = process(cap, args.max_dropped, args.apply, args.overwrite_labeled, args.include_archived)
        print(json.dumps(s), flush=True)
        for k, v in s.items():
            if isinstance(v, int) and not isinstance(v, bool):
                totals[k] = totals.get(k, 0) + v
    print("TOTAL", json.dumps(totals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
