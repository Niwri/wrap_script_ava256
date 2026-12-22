"""Triangulate Sapiens2 keypoints308 into Ava-format keypoints_3d (rows [id,x,y,z,conf_sum,n_views]) with the pipeline's own triangulate_point (score>=0.3 gate, in-bounds,
leave-one-out outlier rejection). Sapiens2 id -> keypoints_3d id: id-70 for [70,220), id-34 for >=220 (landmark_map.py). usage: triangulate_kp.py CAPTURE OUT_ROOT"""
import os, sys, json, shutil
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp/code")
import numpy as np
from pathlib import Path
import camera_utils, triangulate as T
cap, out_root = sys.argv[1], Path(sys.argv[2]); src = Path("/scratch/niwri/multiface_ava_v2") / cap
Z = np.load(f"/scratch/niwri/multiface_run2/sapiens/{cap}.npz"); KPS, SCS = Z["kps"], Z["scores"]; cams = [str(c) for c in Z["cams"]]; frames = [str(f) for f in Z["frames"]]
Ks, Es = [], []
for c in cams: K, Rt = camera_utils.load_camera(src, c); Ks.append(np.asarray(K, float)); E4 = np.eye(4); E4[:3, :4] = np.asarray(Rt)[:3, :4]; Es.append(E4)
W, H = 667, 1024; need = set(json.load(open('/scratch/niwri/multiface/tools/keypoint_gt_vertices_v2.json')).keys()) | set(json.load(open('/scratch/niwri/multiface/tools/index_to_kid.json')).values().__iter__().__class__ and [str(v) for v in json.load(open('/scratch/niwri/multiface/tools/index_to_kid.json')).values()])
need = {int(k) for k in need}; sid2kid = {s: (s - 70 if s < 220 else s - 34) for s in list(range(70, 220)) + list(range(220, 308))}; sid2kid = {s: k for s, k in sid2kid.items() if k in need}; print(len(sid2kid), "keypoint ids triangulated")
(out_root / cap / "decoder" / "keypoints_3d").mkdir(parents=True, exist_ok=True); nmiss = []
import multiprocessing as mp, io, contextlib
def do(fi):
  with contextlib.redirect_stdout(io.StringIO()):
    f = frames[fi]; rows = []
    for s, k in sid2kid.items():
        pl = []
        for ci in range(len(cams)):
            p = KPS[ci, fi, s] * 0.5; sc = SCS[ci, fi, s]
            pl.append((ci, p, bool(sc >= float(os.environ.get("KP_THR", "0.3")) and 0 <= p[0] < W and 0 <= p[1] < H)))
        if sum(1 for *_, ib in pl if ib) < 2: continue
        x = T.triangulate_point(pl, np.stack(Ks), Es, W, H)
        if x is None or not np.all(np.isfinite(x)): continue
        used = [SCS[ci, fi, s] for ci, _, ib in pl if ib]; rows.append([k, *x, float(np.sum(used)), len(used)])
    np.save(out_root / cap / "decoder" / "keypoints_3d" / f"{f}.npy", np.array(rows, np.float64)); return len(rows)
with mp.Pool(int(os.environ.get("NPROC", "6"))) as pool: nmiss = pool.map(do, range(len(frames)))
print(cap[-9:], "frames", len(frames), "keypoints per frame: min %d median %d max %d" % (min(nmiss), np.median(nmiss), max(nmiss)))
