#!/usr/bin/env python3
"""Build the rsync file lists for wrapping Ava-256 on Trillium from the AllTracker L=2 packs (run at Killarney).
Only captures whose L=2 tracking is finished ('done' in L3/status) are listed; re-run any time, rsync only sends what is new.

Per capture the wrap needs (checked by tracing one real wrap with strace):
  packs    <LM>/<cap>/{landmarks.jsonl,neutral_frame.json,ear_tops.json}
  neutral  <OUT>/<cap>/dynamic_transform_params.npz and the whole neutral-frame folder <OUT>/<cap>/<neutral>/
           (wrapped neutral mesh, face_ray_mask*.json, landmark_filter*.json ... the wrap reads them; they are small, ~4.5 MB)
  decoder  <DATA>/<cap>/decoder/{camera_calibration.json,frame_list.csv} plus, for each frame the batch wraps
           (every 10th frame of each segment + the neutral frame):  head_pose/<f>.txt  keypoints_3d/<f>.npy  kinematic_tracking/<f>.ply
           (no images are read). If a per-frame file was never extracted at Killarney, that kind's zip is listed instead.
"""
import csv, json, os, sys, argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--status", default="/scratch/niwri/alltracker_prod/L3/status")
ap.add_argument("--packs", default="/scratch/niwri/landmarks_ava-256_alltracker_L3")
ap.add_argument("--data", default="/scratch/niwri/ava-256")
ap.add_argument("--out", default="/scratch/niwri/ava_256_output", help="production wrap output root (only READ)")
ap.add_argument("--lists", default=str(Path(__file__).resolve().parent / "lists"))
ap.add_argument("--stage", default="/scratch/niwri/ava256_trillium/decoder_stage", help="where fetch_decoder.py put per-frame files that Killarney had already cleaned up")
ap.add_argument("--stride", type=int, default=10, help="must match run_pipeline_batch.py --frame-stride used for wrapping")
ap.add_argument("--captures", nargs="*", default=None)
a = ap.parse_args()
L = Path(a.lists); L.mkdir(parents=True, exist_ok=True)
caps = a.captures or sorted(p.stem for p in Path(a.status).glob("*.json") if json.load(open(p)).get("state") == "done")
packs, neutral, decoder, stage_list, missing = [], [], [], [], []
n_frames = 0
wanted = {}
for c in caps:
    pk = Path(a.packs) / c
    if not all((pk / f).is_file() for f in ("landmarks.jsonl", "neutral_frame.json")):
        missing.append(f"{c}\tpack incomplete"); continue
    nf = json.load(open(pk / "neutral_frame.json"))["frame_id"]
    od = Path(a.out) / c / nf
    if not od.is_dir() or not (Path(a.out) / c / "dynamic_transform_params.npz").is_file():
        missing.append(f"{c}\tno production neutral wrap for neutral frame {nf} (L=2 neutral differs from production?)"); continue
    packs += [f"{c}/{f}" for f in ("landmarks.jsonl", "neutral_frame.json", "ear_tops.json") if (pk / f).is_file()]
    neutral.append(f"{c}/dynamic_transform_params.npz")
    for r, _, fs in os.walk(od):
        neutral += [os.path.relpath(os.path.join(r, f), a.out) for f in fs]
    dec = Path(a.data) / c / "decoder"
    decoder += [f"{c}/decoder/camera_calibration.json", f"{c}/decoder/frame_list.csv"]
    seg = {}
    for row in csv.DictReader(open(dec / "frame_list.csv")):
        seg.setdefault(row["seg_id"], []).append(row["frame_id"].strip().zfill(6))
    frames = sorted({f for v in seg.values() for f in v[::a.stride]} | {nf})
    n_frames += len(frames)
    for kind, ext, zipn in (("head_pose", "txt", "head_pose.zip"), ("keypoints_3d", "npy", "keypoints_3d.zip"),
                            ("kinematic_tracking", "ply", "registration_vertices.zip")):
        paths = [f"{c}/decoder/{kind}/{f}.{ext}" for f in frames]
        have = [p for p in paths if (Path(a.data) / p).is_file()]
        staged = [p for p in paths if p not in set(have) and (Path(a.stage) / p).is_file()]
        decoder += have; stage_list += staged
        if len(have) + len(staged) < len(paths):
            n_miss = len(paths) - len(have) - len(staged)
            z = f"{c}/decoder/{kind}/{zipn}"
            if (Path(a.data) / z).is_file():
                decoder.append(z); missing.append(f"{c}\t{kind}: {n_miss} per-frame files not extracted -> sending {zipn}")
            else:
                missing.append(f"{c}\t{kind}: {n_miss} per-frame files not on disk -> run fetch_decoder.py")
    wanted[c] = frames
for name, v in (("packs", packs), ("neutral", neutral), ("decoder", decoder), ("decoder_stage", stage_list), ("missing", missing)):
    (L / f"{name}.txt").write_text("\n".join(v) + ("\n" if v else ""))
json.dump(wanted, open(L / "wanted_frames.json", "w")); (L / "captures.txt").write_text("\n".join(c for c in caps if not any(m.startswith(c + "\t") and "pack incomplete" in m or m.startswith(c + "\t") and "no production" in m for m in missing)) + "\n")
print(f"{len(caps)} done captures; {n_frames} frames to wrap; lists in {L}")
print(f"  packs {len(packs)} files, neutral {len(neutral)}, decoder {len(decoder)}, problems {len(missing)} (see lists/missing.txt)")
