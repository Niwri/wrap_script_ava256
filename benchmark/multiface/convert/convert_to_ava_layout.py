#!/usr/bin/env python3
"""Multiface subject (as downloaded) -> an Ava-256-style capture folder, so the existing pipeline/benchmark code runs unchanged with
AVA256_DATA_ROOT=/scratch/niwri/multiface_ava. Never modifies /scratch/niwri/multiface.
  python convert_to_ava_layout.py [entity ...]         (default: every subject with a camera_selection.json)
Per capture  <date>--0000--MF<entity>/decoder/:
  camera_calibration.json   only the selected cameras; K, T stored the way render_overlay.load_camera expects (column-major, K x4 because it applies AVIF_SCALE=0.25),
                            images are downscaled x0.5 (1334x2048 -> 667x1024 = the stored Ava image size) so K_file = 2*K_native/0.25... see code
  frame_list.csv            seg_id,frame_id: the sentence's frames; its 3 most neutral frames (smallest rigid-aligned distance to the E001 neutral mesh) are segment EXP_neutral_peak
  kinematic_tracking/<f>.ply  tracked mesh, 7306 float32 vertices (Ava's binary ply layout), already in world (KRT) coordinates
  head_pose/<f>.txt         identity 3x4 (Multiface meshes are already in world coordinates)
  keypoints_3d/<f>.npy      SYNTHESISED: rows [id,x,y,z,0,0] = the tracked-mesh vertex nearest each production landmark/inner-lip keypoint (Multiface ships no detector keypoints)
  image/cam<ID>.zip         cam<ID>/<frame>.avif, 667x1024 AVIF (same container/name as Ava)
"""
import sys, os, json, zipfile, io, csv, re
import numpy as np, cv2
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
SRC = Path("/scratch/niwri/multiface"); DST = Path("/scratch/niwri/multiface_ava"); HERE = Path(__file__).resolve().parent
KP = {int(k): v for k, v in json.load(open(HERE / "keypoint_gt_vertices.json")).items()}
PLY_HEAD = b"ply\nformat binary_little_endian 1.0\nelement vertex 7306\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
IMG_SCALE = 0.5; AVIF_SCALE = 0.25

def read_obj(p):
    return np.array([l.split()[1:4] for l in open(p) if l.startswith("v ")], np.float64)
def krt(path):
    L = [l.split() for l in open(path)]; i = 0; cams = {}
    while i < len(L):
        if len(L[i]) == 1:
            cams[L[i][0]] = (np.array(L[i+1:i+4], float), np.array(L[i+5:i+8], float), np.array(L[i+4], float)); i += 9
        else: i += 1
    return cams
def rigid_resid(X, Y):
    X0, Y0 = X - X.mean(0), Y - Y.mean(0); U, S, Vt = np.linalg.svd(Y0.T @ X0)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; return float(np.sqrt(((X0 @ R.T - Y0) ** 2).sum(1)).mean())

def convert(entity, workers=6):
    sd = next((SRC / entity).glob("m--*--GHS")); sel = json.load(open(SRC / entity / "camera_selection.json")); seq = sel["sentence"]
    plan = json.load(open(SRC / "plan.json"))["plan"][entity]["sequences"][seq]; cams_used = [c for c, _ in plan]
    date = sd.name.split("--")[1]; cap = f"{date}--0000--MF{entity}"; dec = DST / cap / "decoder"
    for k in ("kinematic_tracking", "head_pose", "keypoints_3d", "image"): (dec / k).mkdir(parents=True, exist_ok=True)
    frames = [l.split()[1] for l in open(sd / "frame_list.txt") if l.split()[0] == seq]
    meshes = {f: read_obj(sd / "tracked_mesh" / seq / f"{f}.obj") for f in frames}
    n0 = read_obj(sorted((sd / "tracked_mesh" / "E001_Neutral_Eyes_Open").glob("*.obj"))[0])
    face = np.array(sorted(set(KP.values())))               # landmark vertices: compare only the face landmarks, not the neck
    res = {f: rigid_resid(meshes[f][face], n0[face]) for f in frames}
    neutral = sorted(frames, key=lambda f: res[f])[:3]; neutral_sorted = sorted(neutral)
    rows = [("EXP_neutral_peak" if f in neutral else seq, f) for f in frames]
    with open(dec / "frame_list.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["seg_id", "frame_id"]); w.writerows(rows)
    cams = krt(sd / "KRT"); entries = []
    for c in cams_used:
        K, Rt, dist = cams[c]; Kf = K.copy()
        for (i, j) in ((0, 0), (1, 1), (0, 2), (1, 2)): Kf[i, j] = K[i, j] * IMG_SCALE / AVIF_SCALE   # load_camera multiplies these by AVIF_SCALE
        Kf = Kf.copy(); T4 = np.vstack([Rt, [0, 0, 0, 1]])
        entries.append({"cameraId": c, "projectionModel": "Pinhole", "distortionModel": "RadialAndTangential", "K": Kf.T.tolist(), "distortion": dist[:4].tolist(), "T": T4.T.tolist()})
    json.dump({"KRT": entries}, open(dec / "camera_calibration.json", "w"))
    kp_ids = sorted(KP)
    for f in frames:
        V = meshes[f]; (dec / "kinematic_tracking" / f"{f}.ply").write_bytes(PLY_HEAD + V.astype("<f4").tobytes())
        (dec / "head_pose" / f"{f}.txt").write_text("1.0 0.0 0.0 0.0\n0.0 1.0 0.0 0.0\n0.0 0.0 1.0 0.0\n")
        np.save(dec / "keypoints_3d" / f"{f}.npy", np.array([[k, *V[KP[k]], 0, 0] for k in kp_ids], np.float64))
    def zip_cam(c):
        zp = dec / "image" / f"cam{c}.zip"
        if zp.exists(): return c
        with zipfile.ZipFile(zp.with_suffix(".tmp"), "w", zipfile.ZIP_STORED) as zf:
            for f in frames:
                im = cv2.imread(str(sd / "images" / seq / c / f"{f}.png")); im = cv2.resize(im, None, fx=IMG_SCALE, fy=IMG_SCALE, interpolation=cv2.INTER_AREA)
                b = io.BytesIO(); Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).save(b, format="AVIF", quality=92); zf.writestr(f"cam{c}/{f}.avif", b.getvalue())
        zp.with_suffix(".tmp").rename(zp); return c
    with ThreadPoolExecutor(workers) as ex: list(ex.map(zip_cam, cams_used))
    meta = {"entity": entity, "capture_id": cap, "sentence": seq, "cameras": cams_used, "frames": len(frames), "neutral_candidates": neutral_sorted,
            "neutral_resid_mm": {f: round(res[f], 2) for f in neutral_sorted}, "source": "Multiface (CC-BY-NC 4.0); keypoints_3d synthesised from the tracked mesh"}
    json.dump(meta, open(DST / cap / "multiface_meta.json", "w"), indent=1)
    print(cap, seq, len(frames), "frames", len(cams_used), "cams; neutral", neutral_sorted, flush=True); return cap

if __name__ == "__main__":
    ents = sys.argv[1:] or sorted(p.parent.name for p in SRC.glob("*/camera_selection.json"))
    for e in ents: convert(e)
