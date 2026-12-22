"""Per-region scan-to-mesh chamfer (same definition as the overall chamfer in mf_ssme.py, split by region) on the SSME-window frames.
gt2pred: GT vertices (within 3 mm of the neutral wrap's included surface) of the region -> predicted surface; pred2gt: predicted vertices (included faces) whose neutral position's nearest GT vertex
is in the region -> GT surface. Regions: FlowFace-style (regions_ff.npz: eyes/nose/mouth/ears) and my Ava-derived ones (regions_gt.npz). usage: mf_cd_regions.py CAP -> cdreg<SUF>_<cap>.json"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
from mf_common import *
import trimesh
from scipy.spatial import cKDTree
GF = mf_faces(); WIN = 31
REG = {"ff": np.load(Path(__file__).parent / "ff_regions" / "regions_ff.npz"), "mine": np.load("/scratch/niwri/alltracker_prod/wrapexp/ss/regions_gt.npz")}
for cap in sys.argv[1:]:
    actor = DATA / cap; nf = neutral_id(cap); seg = [s for s in segments(cap) if s != "EXP_neutral_peak"][0]; frames_all = segments(cap)[seg]
    nv, nfc = render_wrapped_landmarks.load_wrapped_mesh_world(OUT, cap, nf); gt_n = gt_world(actor, nf)
    pack = {l[l.find('"frame_id":"') + 12:l.find('"frame_id":"') + 18] for l in open((RUN / "alltracker_l2" / "landmarks" if ONL2 or VARIANT in ("l2", "l2fix") else LM) / cap / "landmarks.jsonl")}
    fa = sorted(f for f in frames_all if f in pack); wins = [fa[i:i + WIN] for i in range(0, len(fa), WIN) if len(fa[i:i + WIN]) >= 12]; frames = [f for w in wins for f in w]
    inc = np.array(json.load(open(OUT / cap / nf / f"face_ray_mask_{seg}_included.json")), np.int64)
    sub = trimesh.Trimesh(nv, nfc[inc], process=False); _, d, _ = trimesh.proximity.closest_point(sub, gt_n); gv = d < 3.0; gfm = gv[GF].all(1)
    pv = np.unique(nfc[inc]); tree = cKDTree(gt_n); pv_gt = tree.query(nv[pv])[1]            # wrap vertex -> GT vertex (neutral)
    lab = {}
    for key, R in REG.items():
        names = [str(n) for n in R["names"]]; vl = R["vert_label"]
        lab[key] = {n: (vl == k) for k, n in enumerate(names)}; lab[key]["face"] = np.ones(len(vl), bool)
    acc = {key: {n: dict(g2p=[], p2g=[], g2p_n=[], p2g_n=[]) for n in m} for key, m in lab.items()}; cnt = 0
    for f in frames:
        try: P, fc = render_wrapped_landmarks.load_wrapped_mesh_world(OUT, cap, f)
        except Exception: continue
        G = gt_world(actor, f); sb = trimesh.Trimesh(P, fc[inc], process=False); gs = trimesh.Trimesh(G, GF[gfm], process=False)
        _, dg, _ = trimesh.proximity.closest_point(sb, G); _, dp, _ = trimesh.proximity.closest_point(gs, P[pv]); cnt += 1          # all GT verts / all included pred verts, then split
        for key, m in lab.items():
            for n, mask in m.items():
                sg = gv & mask; sp = mask[pv_gt]
                if sg.sum() >= 5: acc[key][n]["g2p"].append(float(dg[sg].mean())); acc[key][n]["g2p_n"].append(int(sg.sum()))
                if sp.sum() >= 5: acc[key][n]["p2g"].append(float(dp[sp].mean())); acc[key][n]["p2g_n"].append(int(sp.sum()))
    out = {key: {n: dict(gt2pred=float(np.mean(v["g2p"])) if v["g2p"] else None, pred2gt=float(np.mean(v["p2g"])) if v["p2g"] else None, frames=len(v["g2p"]), gt_verts=float(np.mean(v["g2p_n"])) if v["g2p_n"] else 0) for n, v in m.items()} for key, m in acc.items()}
    json.dump(dict(cap=cap, frames=cnt, regions=out), open(Path(__file__).parent / f"cdreg{SUF}_{cap}.json", "w")); print(cap[-9:], "frames", cnt, "ok", flush=True)
