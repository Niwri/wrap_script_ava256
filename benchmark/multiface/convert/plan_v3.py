#!/usr/bin/env python3
"""Ten ~40-camera Multiface subjects: run the PRODUCTION camera selection (camera_selection.py: ray-cast occlusion on the neutral mesh, <=80 deg,
greedy coverage to 5 cameras/landmark + free reuse) on the neutral tracked mesh, keep at most MAXCAM (18) cameras per subject, then download only those
cameras' image archives for one sentence per subject. Selection needs no images, so unused cameras are never downloaded.
  python plan_v3.py plan  -> ../plan.json ; then  python plan_multiface.py download"""
import sys, os, re, json, tarfile
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CODE = "/scratch/niwri/alltracker_prod/wrapexp/code"; sys.path.insert(0, CODE); os.chdir(CODE)
import plan_multiface as P
import numpy as np, trimesh
import camera_selection, mesh_utils
from concurrent.futures import ThreadPoolExecutor
SUBJ = ["6795937","002643814","002539136","7889059","002757580","2183941","5372021","8870559","6674443","002914589"]
MAXCAM = int(os.environ.get("MAXCAM", 18)); BUDGET = float(os.environ.get("BUDGET_GB", 49.0)) * 1e9; MINCOV = 30
LM = {int(k): v for k, v in json.load(open(f"{HERE}/landmark_gt_vertices.json")).items()}
ex = ThreadPoolExecutor(16)
def mesh(obj):
    V, F = [], []
    for l in open(obj):
        if l.startswith("v "): V.append(l.split()[1:4])
        elif l.startswith("f "): F.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(V, float), np.array(F, np.int64)
def pot_rows(F, V):
    rows = {}; first = {}
    for fi, f in enumerate(F):
        for c, v in enumerate(f): first.setdefault(int(v), (fi, c))
    corner = {0: [1.0, 0.0], 1: [0.0, 1.0], 2: [0.0, 0.0]}
    used = np.array(sorted(first)); rows = {}
    for i, g in LM.items():
        if g not in first:      # vertex not on any face of this subject's mesh (e.g. orphan vertex): use the nearest vertex that is
            g = int(used[np.argmin(np.linalg.norm(V[used] - V[g], axis=1))]); print("  landmark", i, "vertex not in faces -> nearest used vertex", g)
        rows[i] = [first[g][0]] + corner[first[g][1]]
    return rows
out = {}; sizes = {}; used_sen = set()
for si, s in enumerate(SUBJ):
    nm = P.names(s); d = P.ROOT / s; d.mkdir(parents=True, exist_ok=True)
    if not list(d.glob("m--*--GHS/KRT")) or not list(d.glob("m--*--GHS/tracked_mesh/E001_Neutral_Eyes_Open/*.obj")):
        for f in ("metadata.tar", "tracked_mesh--E001_Neutral_Eyes_Open.tar"):
            (d / f).write_bytes(P.get(P.B + f"{s}/{f}", 600)); tarfile.open(d / f).extractall(d); (d / f).unlink()
    sd = next(d.glob("m--*--GHS")); cams = P.krt(sd / "KRT")
    V, F = mesh(sorted((sd / "tracked_mesh" / "E001_Neutral_Eyes_Open").glob("*.obj"))[0])
    percam = {}
    for x in nm:
        m = re.match(r"images--(.+)_cam(\d+)\.tar$", x)
        if m: percam.setdefault(m.group(1), []).append(m.group(2))
    meshes = {x[len("tracked_mesh--"):-4] for x in nm if x.startswith("tracked_mesh--")}
    sens = sorted(q for q in percam if q.startswith("SEN_") and q in meshes and len([c for c in percam[q] if c in cams]) >= MINCOV)
    if not sens: print("skip", s, "no sentence with >=", MINCOV, "cameras"); continue
    q = [x for x in sens if x not in used_sen][(si * 7) % max(1, len([x for x in sens if x not in used_sen]))]; used_sen.add(q)
    avail = sorted(c for c in percam[q] if c in cams)
    asg = camera_selection.select_cameras_for_landmarks(sorted(LM), pot_rows(F, V), V, F, avail, {c: cams[c] for c in avail}, min_cameras=5, angle_threshold_deg=80.0)
    cnt = Counter(c for v in asg.values() for c in v)
    pool = len(cnt); keep = [c for c, _ in cnt.most_common(MAXCAM)]
    print(f"{s} {q}: {len(avail)} cams with images; selection union {pool}; landmarks with >=2 cams {sum(len(v) >= 2 for v in asg.values())}/{len(asg)}; keeping {len(keep)}")
    zs = list(ex.map(lambda c: P.head(f"{P.B}{s}/images--{q}_cam{c}.tar"), keep)); mz = P.head(f"{P.B}{s}/tracked_mesh--{q}.tar")
    for c, z in zip(keep, zs): sizes[f"{s}/images--{q}_cam{c}.tar"] = z
    sizes[f"{s}/tracked_mesh--{q}.tar"] = mz
    json.dump({"sentence": q, "available": avail, "union": pool, "landmark_count_per_camera": dict(cnt), "kept": keep}, open(d / "camera_selection.json", "w"), indent=1)
    out[s] = {"entity": s, "dir": sd.name, "sequences": {q: [(c, cnt[c]) for c in keep]}, "count": dict(cnt),
              "archives": [f"tracked_mesh--{q}.tar"] + [f"images--{q}_cam{c}.tar" for c in keep]}
tot = sum(sizes.values()); print("planned", round(tot / 1e9, 1), "GB; budget", BUDGET / 1e9)
while tot > BUDGET + 0 and any(len(next(iter(v["sequences"].values()))) > 8 for v in out.values()):   # drop the weakest camera of the subject with the most cameras
    s = max(out, key=lambda s: len(next(iter(out[s]["sequences"].values())))); q = next(iter(out[s]["sequences"]))
    c, _ = out[s]["sequences"][q].pop(); a = f"images--{q}_cam{c}.tar"; out[s]["archives"].remove(a); tot -= sizes[f"{s}/{a}"]
print("final", round(tot / 1e9, 1), "GB;", {s: len(next(iter(v["sequences"].values()))) for s, v in out.items()})
json.dump({"sizes": sizes, "plan": out, "total": tot}, open(P.ROOT / "plan.json", "w"), indent=1)
