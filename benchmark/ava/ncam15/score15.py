"""Point-tracking accuracy vs number of cameras (best-N by angle rank, same selection as the landmark roots).
Rows scored = propagation rows (ear, eyebrow, undernose, skin, skin_extra, chin) at the 93 window frames.  GT = neutral seed + motion of its nearest GT vertex (GTD).
 3D  : triangulated point (best-N in-bounds cameras) vs GTD, world units (~mm), mean / median / p90 over (frame,row)
 2D  : reprojection of the triangulated point into every GT-visible camera among ALL candidates (rig-wide, incl. cameras not used) vs GT projection, px; and the tracker's own 2D error in the N used cameras (visible only)
usage: score15.py CAP MODEL -> ncam15/<cap>/score_<MODEL>.json"""
import os, sys, json, glob, collections
os.environ["AVA256_INNER_LIP"] = "1"; os.environ["AVA256_EXTRA_SKIN"] = "1"
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp")
from common import *
import numpy as np
cap, model = sys.argv[1], sys.argv[2]; NS = [2, 3, 4, 6, 8, 10, 12, 15]
W = Path("/scratch/niwri/alltracker_prod/wrapexp/ncam15"); cand = json.load(open(W / cap / "cand.json")); D = Path("/scratch/niwri/tracker_eval/data_n15") / cap
meta = json.load(open(D / "meta.json")); wins = json.load(open(D / "ss_windows.json")); P = np.load(D / "prep.npz"); GTD = P["GTD"]; fidx = {f: i for i, f in enumerate(meta["frames"])}
V = np.load(D / "vis.npz"); vcam = {str(c): i for i, c in enumerate(V["cams"])}; vis = V["vis"]; groups = meta["groups"]
KEEP = {"ear", "eyebrow", "undernose", "skin", "skin_extra", "chin"}; rows = [r for r, g in enumerate(groups) if g in KEEP]
actor = mesh_utils.resolve_capture_dir(DATA, cap); cams = {c: camera_utils.load_camera(actor, c) for c in cand["union"]}; res = {c: rn.resolution_from_K(cams[c][0]) for c in cams}
tri = rn.load_triangulate_point(rn.DEFAULTS["triangulate_script_path"])
src = {}
for g in sorted(glob.glob(f"/scratch/niwri/tracker_eval/data_n15x/{cap}__g*/{cap}/tracks_{model}.npz")):
    z = np.load(g)
    for k in z.files:
        if k.endswith("|lm"): src[k[:-3]] = z
cache = {}
def track(cam, seg, f, r):
    if cam not in src: return None
    k = (cam, seg)
    if k not in cache:
        z = src[cam]; kk = f"{cam}|{seg}"
        cache[k] = (z[kk], {str(x): i for i, x in enumerate(z[kk + "|frames"])}, {int(x): i for i, x in enumerate(z[f"{cam}|lm"])}) if kk in z.files else None
    if cache[k] is None: return None
    tr, fi, li = cache[k]; return tr[fi[f], li[r]] if (f in fi and r in li) else None
proj = lambda X, c: (lambda K, Rt: (lambda Y: np.array([Y[0] / Y[2] * K[0, 0] + K[0, 2], Y[1] / Y[2] * K[1, 1] + K[1, 2]]))(Rt[:3, :3] @ X + Rt[:3, 3]))(*cams[c])
E3 = {n: collections.defaultdict(list) for n in NS}; E2u = {n: collections.defaultdict(list) for n in NS}; E2rig = {n: collections.defaultdict(list) for n in NS}
for w in wins:
    for f in w["frames"]:
        t = fidx[f]
        for r in rows:
            ob = []
            for c, _ in cand["rank"][r]:
                xy = track(c, w["seg"], f, r)
                if xy is not None and rn.is_in_bounds_px(float(xy[0]), float(xy[1]), *res[c]): ob.append((c, (float(xy[0]), float(xy[1]))))
            gtp = {c: proj(GTD[t, r], c) for c, _ in ob}
            vcs = [c for c in cams if vis[t, vcam[c], r]]
            for n in NS:
                sub = ob[:n]
                if len(sub) < max(2, min(n, 2)): continue
                X = tri([(q, xy, True) for q, (c, xy) in enumerate(sub)], np.array([cams[c][0] for c, _ in sub]), [cams[c][1] for c, _ in sub])
                if X is None: continue
                key = (w["kind"], groups[r])
                for kk in (w["kind"], "all", groups[r]):
                    E3[n][kk].append(float(np.linalg.norm(np.asarray(X) - GTD[t, r])))
                    for c, xy in sub:
                        if vis[t, vcam[c], r]: E2u[n][kk].append(float(np.linalg.norm(np.array(xy) - gtp[c])))
                    for c in vcs: E2rig[n][kk].append(float(np.linalg.norm(proj(np.asarray(X), c) - proj(GTD[t, r], c))))
st = lambda a: dict(mean=float(np.mean(a)), median=float(np.median(a)), p90=float(np.percentile(a, 90)), n=len(a)) if len(a) else None
out = {str(n): {kk: dict(err3d=st(E3[n][kk]), track2d_used=st(E2u[n][kk]), reproj2d_rig=st(E2rig[n][kk])) for kk in E3[n]} for n in NS}
json.dump(out, open(W / cap / f"score_{model}.json", "w"))
for n in NS: a = out[str(n)]["all"]; print(cap[-6:], model, "N=%2d" % n, "3D mean %.2f med %.2f p90 %.2f | used-cam 2D mean %.2f med %.2f | rig reproj 2D mean %.2f" % (a["err3d"]["mean"], a["err3d"]["median"], a["err3d"]["p90"], a["track2d_used"]["mean"], a["track2d_used"]["median"], a["reproj2d_rig"]["mean"]))
