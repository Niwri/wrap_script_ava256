"""One (subject, expression) -> Ava-style capture folder in multiface_ava_x (calibration copied from the subject's existing capture; keypoints_3d come later from Sapiens2). usage: convert_x.py TASK_ID"""
import sys, os, json, zipfile, io, csv, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np, cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
t = task(sys.argv[1]); ent, ex, cap, cams = t["entity"], t["expression"], t["capture"], t["cameras"]; sd = subject_dir(ent); dec = DST / cap / "decoder"
KP = {int(k): v for k, v in json.load(open("/scratch/niwri/multiface/tools/keypoint_gt_vertices.json")).items()}
PLY_HEAD = b"ply\nformat binary_little_endian 1.0\nelement vertex 7306\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
read_obj = lambda p: np.array([l.split()[1:4] for l in open(p) if l.startswith("v ")], np.float64)
def rigid_resid(X_, Y):
    X0, Y0 = X_ - X_.mean(0), Y - Y.mean(0); U, S, Vt = np.linalg.svd(Y0.T @ X0); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; return float(np.sqrt(((X0 @ R.T - Y0) ** 2).sum(1)).mean())
for k in ("kinematic_tracking", "head_pose", "keypoints_3d", "image"): (dec / k).mkdir(parents=True, exist_ok=True)
frames = [l.split()[1] for l in open(sd / "frame_list.txt") if l.split()[0] == ex and (sd / "tracked_mesh" / ex / f"{l.split()[1]}.obj").is_file()]; meshes = {f: read_obj(sd / "tracked_mesh" / ex / f"{f}.obj") for f in frames}
n0 = read_obj(sorted((sd / "tracked_mesh" / "E001_Neutral_Eyes_Open").glob("*.obj"))[0]); face = np.array(sorted(set(KP.values()))); res = {f: rigid_resid(meshes[f][face], n0[face]) for f in frames}
neutral = sorted(frames, key=lambda f: res[f])[:3]
with open(dec / "frame_list.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["seg_id", "frame_id"]); w.writerows([("EXP_neutral_peak" if f in neutral else ex, f) for f in frames])
shutil.copy(BASE / t["base_capture"] / "decoder" / "camera_calibration.json", dec / "camera_calibration.json")
for f in frames:
    (dec / "kinematic_tracking" / f"{f}.ply").write_bytes(PLY_HEAD + meshes[f].astype("<f4").tobytes()); (dec / "head_pose" / f"{f}.txt").write_text("1.0 0.0 0.0 0.0\n0.0 1.0 0.0 0.0\n0.0 0.0 1.0 0.0\n")
def zip_cam(c):
    zp = dec / "image" / f"cam{c}.zip"
    if zp.exists(): return c
    with zipfile.ZipFile(zp.with_suffix(".tmp"), "w", zipfile.ZIP_STORED) as zf:
        for f in frames:
            im = cv2.imread(str(sd / "images" / ex / c / f"{f}.png")); im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            b = io.BytesIO(); Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).save(b, format="AVIF", quality=92); zf.writestr(f"cam{c}/{f}.avif", b.getvalue())
    zp.with_suffix(".tmp").rename(zp); return c
with ThreadPoolExecutor(6) as pool: list(pool.map(zip_cam, cams))
json.dump({"entity": ent, "capture_id": cap, "sentence": ex, "cameras": cams, "frames": len(frames), "neutral_candidates": sorted(neutral), "neutral_resid_mm": {f: round(res[f], 2) for f in sorted(neutral)}, "base_capture": t["base_capture"], "source": "Multiface (CC-BY-NC 4.0); keypoints_3d from Sapiens2 triangulation"}, open(DST / cap / "multiface_meta.json", "w"), indent=1)
print("CONVERTED", cap, ex, len(frames), "frames; neutral", sorted(neutral), {f: round(res[f], 2) for f in sorted(neutral)})
