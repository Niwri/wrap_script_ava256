"""Point-tracking accuracy of the production pipeline's triangulated landmarks vs the Multiface tracked mesh.
GT of landmark r at frame t = its neutral-frame position + motion of the GT vertex nearest to it (same definition as the Ava benchmark's GTD).
usage: mf_points.py [CAP ...] -> eval/points_<cap>.json   (mean/median/p90 3D error in mm over all tracked (frame,row), per group)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, json, collections
from mf_common import *
I2K = json.load(open('/scratch/niwri/multiface/tools/index_to_kid.json')); KPV = json.load(open('/scratch/niwri/multiface/tools/keypoint_gt_vertices_v2.json'))
from scipy.spatial import cKDTree
KEEP = {"ear", "eyebrow", "undernose", "skin", "skin_extra", "chin"}
for cap in (sys.argv[1:] or caps()):
    actor = DATA / cap; nf = neutral_id(cap); gtn = gt_world(actor, nf); tree = cKDTree(gtn)
    pts = collections.defaultdict(dict); grp = {}
    prod_rows = {(json.loads(l)['group'], p['index']) for l in open(PROD_LM / cap / 'landmarks.jsonl') for p in json.loads(l)['payload']['points']}
    for l in open(LM / cap / "landmarks.jsonl"):
        d = json.loads(l)
        if d["group"] not in KEEP: continue
        for p in d["payload"]["points"]:
            if p.get("x") is None: continue
            pts[d["frame_id"]][(d["group"], p["index"])] = np.array([p["x"], p["y"], p["z"]], float); grp[(d["group"], p["index"])] = d["group"]
    if VARIANT in ("at", "l2", "l2fix"):      # AllTracker packs omit the neutral frame: seeds = the neutral 3D seeds the tracker was started from (prep.npz)
        P0 = np.load(AT_DIR / "work" / cap / "prep.npz"); i2g = {k[1]: k[0] for k in grp}
        pts[nf] = {(i2g[int(i)], int(i)): np.asarray(x, float) for i, x in zip(P0["idx"], P0["xyz0"]) if int(i) in i2g and i2g[int(i)] in KEEP}
    if nf not in pts: print(cap, "no neutral-frame points"); continue
    seed = pts[nf]; vid = {k: int(tree.query(v)[1]) for k, v in seed.items()}
    for k in seed:      # keypoint-backed rows (eyelid/lip/chin/lash/inner-lip...): GT vertex from the open-frame vote, not nearest-at-neutral (lips/lids touch at neutral)
        if str(k[1]) in I2K and str(I2K[str(k[1])]) in KPV: vid[k] = int(KPV[str(I2K[str(k[1])])])
    err = collections.defaultdict(list); stat = [];  per_lm = collections.defaultdict(list); gcache = {nf: gtn}
    L2F = {l[l.find('"frame_id":"') + 12:l.find('"frame_id":"') + 18] for l in open(RUN / 'alltracker_l2' / 'landmarks' / cap / 'landmarks.jsonl')} if ONL2 else None
    for f, P in pts.items():
        if f == nf or (L2F is not None and f not in L2F): continue
        G = gcache.setdefault(f, gt_world(actor, f))
        for k, x in P.items():
            if k not in seed: continue
            gt = seed[k] + (G[vid[k]] - gtn[vid[k]]); e = float(np.linalg.norm(x - gt)); err["all"].append(e); (err["prod_rows"].append(e) if k in prod_rows else None); stat.append(float(np.linalg.norm(x - seed[k]))); err[grp[k]].append(e); per_lm[k].append(e)
    st = lambda a: dict(mean=float(np.mean(a)), median=float(np.median(a)), p90=float(np.percentile(a, 90)), n=len(a))
    out = {g: st(v) for g, v in err.items()}; out["static_baseline"] = st(stat); out["frames"] = len(pts) - 1; out["landmarks"] = len(seed)
    json.dump(out, open(Path(__file__).parent / f"points{SUF}_{cap}.json", "w")); print(cap[-9:], "frames", out["frames"], "3D mean %.2f med %.2f p90 %.2f mm (n=%d)" % (out["all"]["mean"], out["all"]["median"], out["all"]["p90"], out["all"]["n"]), flush=True)
