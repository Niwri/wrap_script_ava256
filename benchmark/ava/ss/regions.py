"""Anatomical regions (eyes, nose, ears, mouth, jaw, cheeks) on the Ava-256 GT mesh topology.
Labelled once on YYA788's neutral frame in a head-aligned frame (u lateral, v up from eye level, w forward; mm), reused for every capture.
usage: regions.py   -> regions_gt.npz (face_label, vert_label, names) + regions_check.png (front / side views)"""
import json, sys
import numpy as np

sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp"); sys.path.insert(0, "/scratch/niwri/tracker_eval")
from common import *
import gt_lib, trimesh, cv2

NAMES = ["eyes", "nose", "ears", "mouth", "jaw", "cheeks"]
CAP = "20230718--1434--YYA788"
E = f"/scratch/niwri/tracker_eval/data_s1/{CAP}"
meta = json.load(open(E + "/meta.json")); z = np.load(E + "/prep.npz")
idx = [int(i) for i in z["idx"]]; X = {i: z["xyz0"][k] for k, i in enumerate(idx)}; grp = dict(zip(idx, meta["groups"]))
bridge = np.mean([X[i] for i in (54, 57, 60)], 0)
up = bridge - X[50]; up /= np.linalg.norm(up)
lat = X[1] - X[6]; lat -= up * (lat @ up); lat /= np.linalg.norm(lat)
fwd = np.cross(lat, up)
if (X[38] - 0.5 * (X[1] + X[6])) @ fwd < 0:
    fwd = -fwd
origin = np.mean([X[i] for i in idx if grp[i] == "eyelid_lip" and (X[i] - bridge) @ up > -25], 0)

actor = mesh_utils.resolve_capture_dir(DATA, CAP)
V = gt_lib.world_verts(actor, meta["neutral"])
F = gt_lib.gt_faces()
u, v, w = ((V - origin) @ a for a in (lat, up, fwd))
au = np.abs(u)

lab = np.full(len(V), -1)
jaw_top = -82 + np.clip(-w / 55, 0, 1) * 17          # jaw boundary rises towards the jaw angle
cheek = (au > 14) & (v < -14) & (v >= jaw_top) & (w > -62)
jaw = (v < jaw_top) & (v > -125) & (w > -62)
ears = (au > 66) & (w < -68) & (w > -125) & (v > -74) & (v < 4)
eyes = (((au - 33) / 27) ** 2 + ((v - 7) / 24) ** 2 <= 1) & (w > -35)
mouth = ((u / 34) ** 2 + ((v + 61) / 23) ** 2 <= 1) & (w > 0)
nose_half = 11 + 12 * np.clip((10 - v) / 45, 0, 1)
nose = (au < nose_half) & (v > -41) & (v < 12) & (w > 0)
for name, m in (("cheeks", cheek), ("jaw", jaw), ("ears", ears), ("eyes", eyes), ("mouth", mouth), ("nose", nose)):   # later wins
    lab[m] = NAMES.index(name)

fl = np.full(len(F), -1)
for k in range(len(NAMES)):
    fl[(lab[F] == k).sum(1) >= 2] = k
np.savez("/scratch/niwri/alltracker_prod/wrapexp/ss/regions_gt.npz", face_label=fl, vert_label=lab, names=np.array(NAMES))
print({n: int((fl == k).sum()) for k, n in enumerate(NAMES)}, "unassigned", int((fl < 0).sum()), "of", len(F))

# CPU painter's-algorithm check render
COL = [(255, 140, 0), (0, 0, 230), (200, 0, 200), (0, 200, 255), (0, 170, 0), (180, 180, 60)]   # BGR
P = np.stack([u, v, w], 1)
tri = P[F]
nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
panels = []
for ang in (0, 40, 90):
    a = np.radians(ang)
    view = np.array([np.sin(a), 0, np.cos(a)]); right = np.array([np.cos(a), 0, -np.sin(a)])
    px = P @ right; py = -P[:, 1]; depth = P @ view
    img = np.full((760, 620, 3), 255, np.uint8)
    S = 2.5
    pts = np.stack([310 + S * (px + (0 if ang == 0 else 30 * np.sin(a))), 260 + S * py], 1)
    for f in np.argsort(depth[F].mean(1)):
        shade = 0.35 + 0.65 * abs(nrm[f] @ view)
        base = COL[fl[f]] if fl[f] >= 0 else (190, 190, 190)
        cv2.fillConvexPoly(img, pts[F[f]].astype(np.int32), tuple(int(c * shade) for c in base))
    panels.append(img)
out = np.concatenate(panels, 1)
for k, n in enumerate(NAMES):
    cv2.rectangle(out, (20 + 130 * k, 12), (40 + 130 * k, 32), COL[k], -1)
    cv2.putText(out, n, (46 + 130 * k, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
cv2.imwrite("/scratch/niwri/alltracker_prod/wrapexp/ss/regions_check.png", out)
