"""Prepare the N-camera (up to 15) benchmark for one capture: SSME windows made of 31 consecutive L=2-plan frames (one SEN, one EXP, one head),
GT per window frame, 5 SSME evaluation cameras, and tracking group dirs (every camera x the rows whose best-15 list contains it).
usage: prep15.py CAP [CAMS_PER_GROUP=8]   needs ncam15/<cap>/cand.json (cand.py).
writes  /scratch/niwri/tracker_eval/data_n15/<cap>/{meta.json,prep.npz,ss_windows.json}   (SSME-eval + scoring inputs; same layout as data_s1)
        /scratch/niwri/tracker_eval/data_n15x/<cap>__gNN/<cap>/{meta.json,prep.npz}      (one track.py call each)"""
import os, sys, json
os.environ["AVA256_INNER_LIP"] = "1"; os.environ["AVA256_EXTRA_SKIN"] = "1"
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp"); sys.path.insert(0, "/scratch/niwri/tracker_eval")
from gt_lib import *
from ava_triptych import DATA, camera_utils
import run_neutral_skin_propagation as rn
cap = sys.argv[1]; GS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
W = Path("/scratch/niwri/alltracker_prod/wrapexp/ncam15") / cap; L3 = Path("/scratch/niwri/alltracker_prod/L3/work") / cap
cand = json.load(open(W / "cand.json")); m3 = json.load(open(L3 / "meta.json")); P3 = np.load(L3 / "prep.npz")
idx = [int(i) for i in P3["idx"]]; xyz0 = P3["xyz0"]; assert idx == cand["idx"]; nfid = m3["neutral"]; groups = m3["groups"]
actor = mesh_utils.resolve_capture_dir(DATA, cap)
vid, dist = neutral_vertex_map(actor, nfid, xyz0); V0 = world_verts(actor, nfid)
def has_mesh(f):
    try: world_verts(actor, f); return True
    except FileNotFoundError: return False
seg = {s: [f for f in fr if has_mesh(f)] for s, fr in m3["segments"].items()}; seg = {s: fr for s, fr in seg.items() if len(fr) >= 31}
kind = lambda s: "SEN" if s.startswith("SEN") else ("head" if s.startswith("EXP_head") else ("EXP" if s.startswith("EXP") else None))
best = {}
for s, fr in seg.items():
    k = kind(s)
    if k is None: continue
    G = np.stack([world_verts(actor, f)[vid] for f in fr]); sp = np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1); cs = np.concatenate([[0], np.cumsum(sp)])
    for a in range(0, len(fr) - 30, 3):
        sc = cs[a + 30] - cs[a]
        if k not in best or sc > best[k][0]: best[k] = (float(sc), s, a)
wins = [dict(kind=k, seg=best[k][1], frames=seg[best[k][1]][best[k][2]:best[k][2] + 31], score=best[k][0]) for k in ("SEN", "EXP", "head")]
print([(w["kind"], w["seg"], round(w["score"], 1), w["frames"][0], w["frames"][-1]) for w in wins])
# tracked segments: plan frames from the segment start up to the window end (AllTracker chains through every frame between the query and the target)
tseg = {w["seg"]: seg[w["seg"]][:seg[w["seg"]].index(w["frames"][-1]) + 1] for w in wins}
frames = sorted({f for w in wins for f in w["frames"]}); GTV = np.zeros((len(frames), len(idx), 3))
for t, f in enumerate(frames): GTV[t] = world_verts(actor, f)[vid]
GTD = xyz0[None] + GTV - V0[vid][None]
# SSME cameras: the 5 data_s1 eval cameras expressed in a head frame (lateral/up/forward from the neutral seeds), re-found in this capture's rig
def head_frame(X, ix):
    X = {i: X[k] for k, i in enumerate(ix)}; br = np.mean([X[i] for i in (54, 57, 60)], 0); up = br - X[50]; up /= np.linalg.norm(up)
    lat = X[1] - X[6]; lat -= up * (lat @ up); lat /= np.linalg.norm(lat); fwd = np.cross(lat, up)
    if (X[38] - 0.5 * (X[1] + X[6])) @ fwd < 0: fwd = -fwd
    return np.stack([lat, up, fwd])
ref_cap = "20230718--1434--YYA788"; RD = Path("/scratch/niwri/tracker_eval/data_s1") / ref_cap; rm = json.load(open(RD / "meta.json")); rp = np.load(RD / "prep.npz")
Rref = head_frame(rp["xyz0"], [int(i) for i in rp["idx"]]); ractor = mesh_utils.resolve_capture_dir(DATA, ref_cap)
want = [Rref @ camera_utils.camera_forward_world(camera_utils.load_camera(ractor, c)[1]) for c in rm["cams"]]
Rn = head_frame(xyz0, idx); allc = sorted(camera_utils.load_all_camera_ids(actor)); fw = {c: Rn @ camera_utils.camera_forward_world(camera_utils.load_camera(actor, c)[1]) for c in allc}
ev = []
for wv in want:
    c = max((c for c in allc if c not in ev), key=lambda c: float(fw[c] @ wv)); ev.append(c)
print("SSME cameras", ev, "angle to the reference direction (deg):", [round(float(np.degrees(np.arccos(np.clip(fw[c] @ wv, -1, 1)))), 1) for c, wv in zip(ev, want)])
D = Path("/scratch/niwri/tracker_eval/data_n15") / cap; D.mkdir(parents=True, exist_ok=True)
np.savez(D / "prep.npz", idx=np.array(idx), xyz0=xyz0, vid=vid, dist=dist, GTV=GTV, GTD=GTD)
json.dump(dict(capture=cap, neutral=nfid, cams=ev, groups=groups, frames=frames, segments=tseg), open(D / "meta.json", "w"))
json.dump(wins, open(D / "ss_windows.json", "w"))
rows_of = {}
for r, rk in enumerate(cand["rank"]):
    for c, _ in rk: rows_of.setdefault(c, []).append(r)
cams = sorted(rows_of); n = 0
for k in range(0, len(cams), GS):
    cg = cams[k:k + GS]; gd = Path("/scratch/niwri/tracker_eval/data_n15x") / f"{cap}__g{k // GS:02d}" / cap; gd.mkdir(parents=True, exist_ok=True)
    np.savez(gd / "prep.npz", idx=np.array(idx), xyz0=xyz0)
    json.dump(dict(capture=cap, neutral=nfid, cams=cg, groups=groups, assign=[[c for c in cg if r in rows_of[c]] for r in range(len(idx))], segments=tseg, frames=[f for v in tseg.values() for f in v]), open(gd / "meta.json", "w")); n += 1
print(cap[-6:], "tracked cameras", len(cams), "groups", n, "plan frames tracked", sum(len(v) for v in tseg.values()), "rows/camera mean %.1f" % np.mean([len(v) for v in rows_of.values()]))
