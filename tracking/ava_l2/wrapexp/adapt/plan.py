"""Adaptive frame plan for AllTracker point propagation (flow only, no tracks needed).
usage: plan.py CAPTURE L [L ...]   -> writes adapt/plan_<cap>_L<L>.json {segment: [frames to track]} and prints the frame fraction + timing.
Stride-10 frames of every segment (+ last frame) are always tracked (these are the wrap frames); between them a frame is added whenever the
front-camera optical-flow path length accumulated since the last tracked frame reaches L px."""
import sys, json, time, os
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp"); sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp/adapt")
from common import *
import numpy as np, cv2
from pathlib import Path
from sampler import select
C = sys.argv[1]; Ls = [float(x) for x in sys.argv[2:]]
t0 = time.time(); actor = mesh_utils.resolve_capture_dir(DATA, C)
meta = json.load(open(Path(W) / "s1all" / C / "meta.json")); P = np.load(Path(W) / "s1all" / C / "prep.npz")
cam = point_overlay.front_camera_id(C, ava256_data_root=DATA, ava256_output_root=OUT, ava256_landmark_root=LM); K, Rt = camera_utils.load_camera(actor, cam)
p0 = camera_utils.project_points(P["xyz0"], K, Rt)[:, :2]; c = np.median(p0, 0); sz = max(250., float(np.ptp(p0, 0).max()) * 1.4)
FL = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
def crop(im):
    x0, y0 = int(c[0] - sz / 2), int(c[1] - sz / 2); pad = cv2.copyMakeBorder(im, int(sz), int(sz), int(sz), int(sz), cv2.BORDER_CONSTANT)
    return cv2.cvtColor(cv2.resize(pad[y0 + int(sz):y0 + int(2 * sz), x0 + int(sz):x0 + int(2 * sz)], (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
MAG = {}; t1 = time.time()
for seg, fr in meta["segments"].items():
    g = []
    for f in fr:
        try: g.append(crop(camera_utils.load_image(actor, cam, f)))
        except Exception: g.append(None)
    m = np.zeros(len(fr), np.float32)
    for i in range(1, len(fr)):
        if g[i] is not None and g[i - 1] is not None: m[i] = np.linalg.norm(cv2.calcOpticalFlowFarneback(g[i - 1], g[i], None, **FL), axis=2).mean() * (sz / 128.)
    MAG[seg] = m
tflow = time.time() - t1; total = sum(len(v) for v in MAG.values())
np.savez(f"adapt/mag_{C}.npz", **{k: v for k, v in MAG.items()})
for L in Ls:
    plan = {}; n = 0
    for seg, fr in meta["segments"].items():
        sel = select(MAG[seg], L); plan[seg] = [fr[i] for i in sel]; n += len(sel)
    json.dump(plan, open(f"adapt/plan_{C}_L{L:g}.json", "w")); print(f"L={L:g}: {n}/{total} frames = {100*n/total:.1f}% of stride 1")
print(f"{C}: flow pass on front cam {cam}: {tflow:.0f}s ({total} frames), total {time.time()-t0:.0f}s")
