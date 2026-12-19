#!/usr/bin/env python3
"""Flags Ava-256 frames whose wrapped ear top landed on the hair, and fixes their ear-top targets.

Per capture (only ears that were labeled on the capture's neutral frame, see landmark_map.load_ear_tops --
an unlabeled ear top is skipped for the whole capture):

  1. The neutral frame's ear top lands on one vertex of the neutral registration (scan) mesh -- the scan
     vertex nearest to it. That mesh has the same topology in every frame, so in frame f the same vertex
     is where that ear top is on the real ear.
  2. The wrapped mesh's ear top (the template vertex landmark 2 / 9 is pinned to) is compared with that
     scan vertex in world space. Above --threshold-mm, the wrap's ear top is not on the ear (hair, usually):
     the frame is flagged for that ear top.
  3. The fix: the ear-top target in ear_<frame>.json (x, y, z of index 2 / 9) becomes the neutral ear top
     moved by that frame's head pose and snapped to the scan surface (closest point). The original file is
     kept under <backup-root>/<capture>/.

Only frames nobody has validated yet are touched (frames of a capture whose labels are archived, and frames
labeled Valid / Rerun, or Invalid by a person rather than by check_ava256_skin_landmark_errors.py, are left):
  * already wrapped: flagged frames only -- they get the fixed target and are listed in the report's
    "rewrap" (run_pipeline.py --frame F --force re-wraps them);
  * not wrapped yet: always get the fixed target for the ears labeled on the neutral frame, so whatever
    wraps them next uses it.

Reads head_pose.zip and registration_vertices.zip straight from their zips (the capture's own decoder
copy if it exists, else a temporary download that is deleted again) -- nothing is extracted.

Usage:
    python3 headpose_ear_tops.py CAPTURE_ID [--threshold-mm 6] [--apply] [--report-root DIR]
Without --apply it only measures and writes the report.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import trimesh

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import ava256_remote  # noqa: E402
import dynamic_transform  # noqa: E402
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
LABELS_ROOT = Path(os.environ.get("FRAME_LABEL_PATH", "/scratch/niwri/ava256-labels"))
TOPOLOGY_PATH = SCRIPT_DIR / "face_topology.obj"
WORK_ROOT = Path("/scratch/niwri/earfix")
DEFAULT_THRESHOLD_MM = 6.0
HUMAN_STATUSES = ("Valid", "Rerun")


class ScanSource:
    """Per-frame head pose and registration vertices, read from the zips."""

    def __init__(self, capture_id: str, actor_dir: Path, work_root: Path):
        self.temp_dir = work_root / "zips" / capture_id
        self.zips = {}
        self.downloaded = False
        for name, rel in (("pose", "head_pose/head_pose.zip"), ("mesh", "kinematic_tracking/registration_vertices.zip")):
            path = actor_dir / "decoder" / rel
            if not path.exists():
                path = self.temp_dir / Path(rel).name
                if not path.exists():
                    self.temp_dir.mkdir(parents=True, exist_ok=True)
                    ava256_remote._download(f"{ava256_remote.remote_url()}{capture_id}/decoder/{rel}", path)
                    self.downloaded = True
            self.zips[name] = zipfile.ZipFile(path)

    def pose(self, frame_id: str) -> np.ndarray:
        data = self.zips["pose"].read(f"{frame_id}.txt").decode()
        return np.vstack([np.loadtxt(io.StringIO(data)).reshape(3, 4), [0, 0, 0, 1]])

    def verts_local(self, frame_id: str) -> np.ndarray:
        ply = trimesh.load(io.BytesIO(self.zips["mesh"].read(f"{frame_id}.ply")), file_type="ply", process=False)
        return np.asarray(ply.vertices, dtype=np.float64)

    def verts_world(self, frame_id: str) -> tuple[np.ndarray, np.ndarray]:
        pose = self.pose(frame_id)
        local = self.verts_local(frame_id)
        return local @ pose[:3, :3].T + pose[:3, 3], pose

    def close(self) -> None:
        for z in self.zips.values():
            z.close()
        if self.downloaded:
            shutil.rmtree(self.temp_dir, ignore_errors=True)


def validated_frames(capture_id: str, wrapped_ids: set[str]) -> set[str]:
    """Frames somebody has already labeled. Invalid counts only when check_ava256_skin_landmark_errors.py
    did not set it (its flags are in skin_errors/<capture>.json)."""
    # Labels from when the capture was last confirmed (Done) count as validated, then and now.
    confirmed_csv = WORK_ROOT / "confirmed_labels" / f"{capture_id}.csv"
    confirmed = {r["FRAME_ID"] for r in csv.DictReader(confirmed_csv.open())} if confirmed_csv.exists() else set()
    if (LABELS_ROOT / f"{capture_id}.csv").exists():  # archived: the whole capture is done
        return set(wrapped_ids) | {r["FRAME_ID"] for r in csv.DictReader((LABELS_ROOT / f"{capture_id}.csv").open())}
    csv_path = LINE_RENDERS_ROOT / f"{capture_id}.csv"
    if not csv_path.exists():
        return confirmed
    try:
        skin = json.loads((LINE_RENDERS_ROOT / "skin_errors" / f"{capture_id}.json").read_text())
    except (OSError, ValueError):
        skin = {}
    skin_frames = skin.get("frames", {})
    chin_limit = skin.get("chin_threshold_px", 20.0)
    done = set(confirmed)
    for row in csv.DictReader(csv_path.open()):
        status, frame = row["STATUS"], row["FRAME_ID"]
        if status in HUMAN_STATUSES:
            done.add(frame)
        elif status == "Invalid":
            m = skin_frames.get(frame, {})
            by_checker = (m.get("px", 0) > skin.get("threshold_px", 4.0)
                          or (m.get("chin_px", 0) > chin_limit and not m.get("chin_excluded"))
                          or m.get("px_with_dropped", 0) > 20.0)
            if not by_checker:
                done.add(frame)
    return done


def wrapped_mesh_world(capture_id: str, frame_id: str, mesh_dir: Path | None, params) -> tuple[np.ndarray, np.ndarray]:
    if mesh_dir is None:
        return rwl.load_wrapped_mesh_world(OUTPUT_ROOT, capture_id, frame_id)
    mesh = trimesh.load(str(mesh_dir / f"{frame_id}.obj"), process=False)
    return dynamic_transform.untransform(np.asarray(mesh.vertices, dtype=np.float64), params), np.asarray(mesh.faces)


MIDDLE_EAR_INDICES = (4, 14)  # left, right middle ear: no hand label; their neutral position is the neutral wrap's landmark


def run(capture_id: str, threshold_mm: float, apply: bool, report_root: Path, mesh_dir: Path | None = None,
        only_frames: list[str] | None = None, middle_ears: bool = False) -> dict:
    actor_dir = mesh_utils.resolve_capture_dir(DATA_ROOT, capture_id)
    neutral_id = neutral_frame_module.resolve_neutral_frame(capture_id, actor_dir, LANDMARK_ROOT)["frame_id"]
    tops = landmark_map.load_ear_tops(LANDMARK_ROOT, capture_id, neutral_id)
    report = {"capture_id": capture_id, "neutral_frame": neutral_id, "threshold_mm": threshold_mm,
              "segmented_ear_tops": sorted(tops), "frames": {}, "patched": {}, "rewrap": []}
    report_path = report_root / f"{capture_id}.json"
    report_root.mkdir(parents=True, exist_ok=True)
    if not tops and not middle_ears:
        report["skipped"] = "no ear top was labeled on the neutral frame"
        report_path.write_text(json.dumps(report))
        print(f"{capture_id}: no ear top labeled on neutral frame {neutral_id} -- skipped")
        return report

    landmark_frames = landmark_store.LandmarkStore(LANDMARK_ROOT, capture_id)
    frame_ids = landmark_frames.frame_ids("ear")
    frame_ids = [f for f in frame_ids if f != neutral_id and (not only_frames or f in only_frames)]
    wrapped_ids = {f for f in frame_ids if (mesh_dir / f"{f}.obj" if mesh_dir else OUTPUT_ROOT / capture_id / f / "wrapped_mesh.obj").exists()}
    validated = validated_frames(capture_id, wrapped_ids)
    todo = [f for f in frame_ids if f not in validated]
    report["n_frames"], report["n_validated_skipped"], report["n_unvalidated"] = len(frame_ids), len(frame_ids) - len(todo), len(todo)
    print(f"{capture_id}: ear tops {sorted(tops)}; {len(frame_ids)} frame(s), {len(frame_ids) - len(todo)} validated (skipped), "
          f"{len(todo)} to check ({sum(f in wrapped_ids for f in todo)} wrapped)")
    if not todo:
        report_path.write_text(json.dumps(report))
        return report

    extract_obj.FACE_TOPOLOGY_PATH = TOPOLOGY_PATH
    faces = extract_obj.load_faces(num_vertices_expected=7306)
    params = dynamic_transform.load_params(dynamic_transform.params_path(OUTPUT_ROOT, capture_id))
    with rwl.DEFAULT_TEMPLATE_POT_LIVE_PATH.open() as f:
        pot_rows = json.load(f)
    if middle_ears:
        # --middle-ears: landmarks 4 / 14 are moved by the head pose like the ear tops, from where the neutral wrap has them.
        nv, nf = rwl.load_wrapped_mesh_world(OUTPUT_ROOT, capture_id, neutral_id)
        tops = {**tops, **{i: [float(x) for x in mesh_utils.pot_row_world_xyz(nv, nf, pot_rows[i])] for i in MIDDLE_EAR_INDICES}}
        report["segmented_ear_tops"] = sorted(tops)
    source = ScanSource(capture_id, actor_dir, WORK_ROOT)
    try:
        neutral_verts, neutral_pose = source.verts_world(neutral_id)
        neutral_inv = np.linalg.inv(neutral_pose)
        landing, local = {}, {}
        for i, xyz in tops.items():
            xyz = np.asarray(xyz)
            landing[i] = int(np.argmin(np.linalg.norm(neutral_verts - xyz, axis=1)))
            local[i] = (neutral_inv @ np.append(xyz, 1))[:3]
            report.setdefault("neutral_top_to_vertex_mm", {})[i] = float(np.linalg.norm(neutral_verts[landing[i]] - xyz))
        report["landing_vertex"] = landing

        wrapped_vertex = None
        for n, frame_id in enumerate(todo, 1):
            try:
                verts, pose = source.verts_world(frame_id)
            except KeyError:
                report["frames"][frame_id] = {"error": "no scan / head pose for this frame"}
                continue
            rec = {"wrapped": frame_id in wrapped_ids, "d_mm": {}, "snap": {}, "shift_mm": {}}
            scan = None
            ear_json = landmark_frames.get(frame_id, "ear")
            if ear_json is None:
                continue
            current = {p["index"]: np.array([p["x"], p["y"], p["z"]]) for p in ear_json["points"]}
            for i in tops:
                if scan is None:
                    scan = trimesh.Trimesh(verts, faces, process=False)
                head_pose_point = (pose @ np.append(local[i], 1))[:3]
                snapped = trimesh.proximity.closest_point(scan, head_pose_point[None])[0][0]
                rec["snap"][i] = snapped.tolist()
                if i in current:
                    rec["shift_mm"][i] = float(np.linalg.norm(current[i] - snapped))
            if rec["wrapped"]:
                try:
                    wverts, wfaces = wrapped_mesh_world(capture_id, frame_id, mesh_dir, params)
                except (OSError, ValueError, KeyError):
                    rec["wrapped"] = False
                else:
                    if wrapped_vertex is None:
                        wrapped_vertex = {i: mesh_utils.pot_row_vertex_index(wfaces, pot_rows[i]) for i in tops}
                    for i in tops:
                        rec["d_mm"][i] = float(np.linalg.norm(wverts[wrapped_vertex[i]] - verts[landing[i]]))
            rec["flagged"] = sorted(i for i, d in rec["d_mm"].items() if d > threshold_mm)
            report["frames"][frame_id] = rec
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} frames measured")
    finally:
        source.close()

    flagged = {f: r["flagged"] for f, r in report["frames"].items() if r.get("flagged")}
    unwrapped = [f for f, r in report["frames"].items() if "snap" in r and not r["wrapped"]]
    report["n_wrapped_checked"] = sum(1 for r in report["frames"].values() if r.get("wrapped"))
    report["n_flagged"] = len(flagged)
    report["n_unwrapped_patched"] = len(unwrapped)
    print(f"{capture_id}: {report['n_wrapped_checked']} wrapped frame(s) checked, {len(flagged)} flagged "
          f"(ear top > {threshold_mm:g} mm from the scan vertex); {len(unwrapped)} not wrapped yet")

    if apply:
        backup = WORK_ROOT / "orig" / capture_id
        backup.mkdir(parents=True, exist_ok=True)
        plan = {f: flagged[f] for f in flagged}
        plan.update({f: sorted(tops) for f in unwrapped})
        # first-seen ear payload of every patched frame, one file per capture (older runs left ear_<frame>.json copies)
        originals_path = backup / "ear_orig.json"
        originals = json.loads(originals_path.read_text()) if originals_path.exists() else {}
        for frame_id, ears in plan.items():
            legacy_copy = backup / f"ear_{frame_id}.json"
            if frame_id not in originals:
                originals[frame_id] = json.loads(legacy_copy.read_text()) if legacy_copy.exists() else landmark_frames.get(frame_id, "ear")
                tmp_orig = originals_path.with_name(originals_path.name + ".tmp")
                tmp_orig.write_text(json.dumps(originals))
                tmp_orig.replace(originals_path)
            payload = json.loads(json.dumps(originals[frame_id]))
            for point in payload["points"]:
                if point["index"] in ears:
                    point["x"], point["y"], point["z"] = report["frames"][frame_id]["snap"][point["index"]]
            have = {point["index"] for point in payload["points"]}
            for i in ears:  # an ear top that was labeled after the frames were propagated has no entry yet: add it
                if i not in have:
                    x, y, z = report["frames"][frame_id]["snap"][i]
                    payload["points"].append({"index": i, "x": x, "y": y, "z": z})
            landmark_frames.put(frame_id, "ear", payload)
            report["patched"][frame_id] = {"ears": ears, "at": time.time(), "was_wrapped": report["frames"][frame_id]["wrapped"]}
        report["rewrap"] = sorted(f for f in plan if report["frames"][f]["wrapped"])
        print(f"{capture_id}: patched {len(plan)} ear record(s) ({len(report['rewrap'])} to re-wrap)")
        if report_path.exists():  # a re-run (e.g. after a time limit): keep the first report
            report_path.rename(report_path.with_suffix(f".{int(time.time())}.json"))
    report_path.write_text(json.dumps(report))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture_id")
    parser.add_argument("--threshold-mm", type=float, default=DEFAULT_THRESHOLD_MM)
    parser.add_argument("--apply", action="store_true", help="Write the fixed ear-top targets (default: measure only)")
    parser.add_argument("--report-root", type=Path, default=WORK_ROOT / "reports")
    parser.add_argument("--mesh-dir", type=Path, default=None, help="Measure meshes <dir>/<frame>.obj instead of the wraps (calibration)")
    parser.add_argument("--frames", nargs="+", default=None)
    parser.add_argument("--middle-ears", action="store_true",
                        help="Also fix the middle-ear landmarks 4 / 14 (neutral position: the neutral wrap's) the same way as the ear tops")
    args = parser.parse_args()
    run(args.capture_id, args.threshold_mm, args.apply, args.report_root, args.mesh_dir, args.frames, args.middle_ears)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
