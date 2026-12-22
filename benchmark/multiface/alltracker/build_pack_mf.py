#!/usr/bin/env python3
"""Triangulate one tracker's 2D tracks (tracker_eval/data/<cap>/tracks_<MODEL>[_tag].npz) into a landmark pack, exactly like
run_neutral_skin_propagation.py does (same cameras, same triangulate_point, same in-bounds flags, same group names), for a
chosen list of frames.  The wrap reads propagated points from this pack; lips/eyelids/chin are keypoints_3d-direct in
run_pipeline._build_propagated_target_correspondence, so whatever this pack holds for those rows is ignored by the wrap.

usage: build_tracker_pack.py CAPTURE MODEL OUT_ROOT [--tag T] [--frames f1 f2 ...] [--compare-pack]
   writes OUT_ROOT/<capture>/{landmarks.jsonl, neutral_frame.json, ear_tops.json}"""
import os, sys, json, shutil, argparse, collections
import numpy as np
import sys; sys.path.insert(0, '/scratch/niwri/multiface_run_x/alltracker'); sys.path.insert(1, '/scratch/niwri/alltracker_prod/wrapexp')
from common_mf import *   # isolated code copy (27 extra-skin rows) first

ap = argparse.ArgumentParser(); ap.add_argument("capture"); ap.add_argument("model"); ap.add_argument("out_root")
ap.add_argument("--tag", default=""); ap.add_argument("--frames", nargs="*"); ap.add_argument("--compare-pack", action="store_true")
a = ap.parse_args(); cap = a.capture
SRC_LM = Path("/scratch/niwri/multiface_run_x/landmarks")
D = Path(os.environ["TRACK_DATA"]) / cap; meta = json.load(open(D / "meta.json")); P = np.load(D / "prep.npz"); idxs = [int(i) for i in P["idx"]]
actor = mesh_utils.resolve_capture_dir(DATA, cap); cams = {c: camera_utils.load_camera(actor, c) for c in meta["cams"]}
tri = rn.load_triangulate_point(rn.DEFAULTS["triangulate_script_path"]); nfid = meta["neutral"]
want = set(a.frames) if a.frames else None
z = np.load(D / f"tracks_{a.model}{a.tag}.npz")
obs = collections.defaultdict(lambda: collections.defaultdict(list)); seg_of = {}
for k in z.files:
    p = k.split("|")
    if len(p) != 2 or p[1] == "lm": continue
    cam, seg = p; tr = z[k]; fr = z[f"{cam}|{seg}|frames"]; lm = z[f"{cam}|lm"]
    for t, f in enumerate(fr):
        f = str(f)
        if f == nfid or (want is not None and f not in want): continue
        seg_of[f] = seg
        for j, l in enumerate(lm): obs[f][int(l)].append((cam, tuple(map(float, tr[t, j]))))
pack = {}
for f, by_lm in obs.items():
    groups = {}
    for l, ob in by_lm.items():
        if len(ob) < 2: continue
        K_all = [cams[c][0] for c, _ in ob]; Rt_all = [cams[c][1] for c, _ in ob]
        pl = [(q, xy, rn.is_in_bounds_px(xy[0], xy[1], *rn.resolution_from_K(cams[c][0]))) for q, (c, xy) in enumerate(ob)]
        xyz = tri(pl, np.array(K_all), Rt_all)
        if xyz is None: continue
        idx = idxs[l]; g = rn.group_for_index(idx)
        groups.setdefault(g, []).append(dict(index=idx, x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]),
            cameras_used=[c for (c, xy), (_q, _xy, inb) in zip(ob, pl) if inb], cameras_attempted=[c for c, _ in ob], method=a.model))
    pack[f] = groups
out = Path(a.out_root) / cap; out.mkdir(parents=True, exist_ok=True)
for fn in ("neutral_frame.json", "ear_tops.json"):
    if (SRC_LM / cap / fn).exists(): shutil.copy(SRC_LM / cap / fn, out / fn)
(out / "landmarks.jsonl").unlink(missing_ok=True)
st = landmark_store.LandmarkStore(a.out_root, cap)
for f, groups in sorted(pack.items()):
    st.put_frame(f, {g: dict(capture_id=cap, frame_id=f, neutral_frame_id=nfid, segment_id=seg_of[f], group=g, points=pts) for g, pts in groups.items()})
n = [sum(len(v) for v in g.values()) for g in pack.values()]
print(f"{cap} {a.model}: {len(pack)} frames, points/frame min {min(n)} median {int(np.median(n))} max {max(n)}")
if a.compare_pack:
    ref = landmark_store.LandmarkStore(SRC_LM, cap); d = []
    for f, groups in pack.items():
        r = {int(p["index"]): np.array([p["x"], p["y"], p["z"]]) for p in ref.frame_points(f)}
        d += [np.linalg.norm(np.array([p["x"], p["y"], p["z"]]) - r[p["index"]]) for g in groups.values() for p in g if p["index"] in r]
    d = np.array(d); print(f"vs production pack: n={len(d)} median {np.median(d):.3f} p90 {np.percentile(d,90):.3f} (world units)")
