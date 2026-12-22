"""Landmark roots for the N-camera study: for each (frame, tracked row) triangulate from the best-N cameras (camera_selection angle rank over the whole 80-camera rig,
unoccluded at the neutral pose, <= 80 deg) that have an in-bounds track at that frame.  Same record format as build_pack_x.py / run_neutral_skin_propagation.
usage: build15.py CAP MODEL N [N ...]  -> lm_n15_<MODEL>_n<N>/<cap>/{landmarks.jsonl,neutral_frame.json,ear_tops.json}, ncam15/tasks_<cap>_<MODEL>.tsv (identical frames across N are symlinked, not re-wrapped), ncam15/<cap>/camstats_<MODEL>.json"""
import os, sys, json, glob, shutil, hashlib, collections
os.environ["AVA256_INNER_LIP"] = "1"; os.environ["AVA256_EXTRA_SKIN"] = "1"
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp")
from common import *
import numpy as np
cap, model = sys.argv[1], sys.argv[2]; Ns = sorted((int(n) for n in sys.argv[3:]), reverse=True)
W = Path("/scratch/niwri/alltracker_prod/wrapexp"); SRC_LM = Path("/scratch/niwri/landmarks_ava-256")
cand = json.load(open(W / "ncam15" / cap / "cand.json")); D = Path("/scratch/niwri/tracker_eval/data_n15") / cap
meta = json.load(open(D / "meta.json")); wins = json.load(open(D / "ss_windows.json")); idxs = cand["idx"]; nfid = meta["neutral"]
actor = mesh_utils.resolve_capture_dir(DATA, cap); allc = cand["union"]; cams = {c: camera_utils.load_camera(actor, c) for c in allc}; res = {c: rn.resolution_from_K(cams[c][0]) for c in allc}
tri = rn.load_triangulate_point(rn.DEFAULTS["triangulate_script_path"])
src = {}
for g in sorted(glob.glob(f"/scratch/niwri/tracker_eval/data_n15x/{cap}__g*/{cap}/tracks_{model}.npz")):
    z = np.load(g)
    for k in z.files:
        if k.endswith("|lm"): src[k[:-3]] = z
rank = [[c for c, _ in r] for r in cand["rank"]]; rowpos = {c: {} for c in allc}
fr_seg = {f: s for w in wins for f in w["frames"] for s in [w["seg"]]}; frames = [f for w in wins for f in w["frames"]]
cache = {}
def track(cam, seg, f, r):
    if cam not in src: return None
    k = (cam, seg)
    if k not in cache:
        z = src[cam]; kk = f"{cam}|{seg}"
        cache[k] = (z[kk], {str(x): i for i, x in enumerate(z[kk + "|frames"])}, {int(x): i for i, x in enumerate(z[f"{cam}|lm"])}) if kk in z.files else None
    if cache[k] is None: return None
    tr, fi, li = cache[k]
    return tr[fi[f], li[r]] if (f in fi and r in li) else None
out = {n: [] for n in Ns}; ncam = {n: [] for n in Ns}; miss = collections.Counter()
for f in frames:
    seg = fr_seg[f]; per = {n: collections.defaultdict(list) for n in Ns}
    for r, idx in enumerate(idxs):
        ob = []
        for c in rank[r]:
            xy = track(c, seg, f, r)
            if xy is None: miss[c] += 1; continue
            xy = (float(xy[0]), float(xy[1]))
            if rn.is_in_bounds_px(xy[0], xy[1], *res[c]): ob.append((c, xy))
        for n in Ns:
            sub = ob[:n]
            if len(sub) < 2: continue
            xyz = tri([(q, xy, True) for q, (c, xy) in enumerate(sub)], np.array([cams[c][0] for c, _ in sub]), [cams[c][1] for c, _ in sub])
            if xyz is None: continue
            per[n][rn.group_for_index(idx)].append(dict(index=idx, x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]), cameras_used=[c for c, _ in sub], cameras_attempted=list(rank[r]), method=model))
            ncam[n].append(len(sub))
    for n in Ns: out[n].append((f, per[n]))
tasks = []; seen = collections.defaultdict(dict)   # frame -> {hash: variant}
for n in Ns:                                         # descending N: N=15 is wrapped, a smaller N identical on this frame links to it
    var = f"n15_{model}_n{n}"; root = W / f"lm_ss_{var}"; (root / cap).mkdir(parents=True, exist_ok=True); (root / cap / "landmarks.jsonl").unlink(missing_ok=True)
    for fn in ("neutral_frame.json", "ear_tops.json"):
        if (SRC_LM / cap / fn).exists(): shutil.copy(SRC_LM / cap / fn, root / cap / fn)
    st = landmark_store.LandmarkStore(str(root), cap)
    for f, groups in out[n]:
        st.put_frame(f, {g: dict(capture_id=cap, frame_id=f, neutral_frame_id=nfid, segment_id=fr_seg[f], group=g, points=pts) for g, pts in groups.items()})
        h = hashlib.md5(json.dumps({g: [(p["index"], round(p["x"], 6), round(p["y"], 6), round(p["z"], 6)) for p in pts] for g, pts in sorted(groups.items())}).encode()).hexdigest()
        if h in seen[f]:
            dst = W / "wraps" / f"ss_{var}"; dst.mkdir(parents=True, exist_ok=True); lnk = dst / f
            if not lnk.exists() and not lnk.is_symlink(): os.symlink(W / "wraps" / f"ss_{seen[f][h]}" / f, lnk)
        else:
            seen[f][h] = var; tasks.append(f"ss_{var}\t{cap}\t{f}\t{nfid}")
(W / "ncam15" / f"tasks_{cap}_{model}.tsv").write_text("\n".join(tasks) + "\n")
json.dump(dict(n_cams={n: [float(np.mean(v)), int(np.median(v)), int(max(v))] for n, v in ncam.items()}, no_track=dict(miss)), open(W / "ncam15" / cap / f"camstats_{model}.json", "w"))
print(cap[-6:], model, "wraps needed", len(tasks), "of", len(frames) * len(Ns), "| mean cameras/row", {n: round(float(np.mean(v)), 2) for n, v in ncam.items()})
