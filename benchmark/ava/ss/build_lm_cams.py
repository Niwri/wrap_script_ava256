"""Landmark roots for the SSME best-N-cameras study with the FULL production camera assignment (5 eval cameras from data_s1 + extra cameras from data_s1x).
Per (frame, tracked landmark): candidates = original wrap cameras_used (5 eval cams) + extra assigned cameras whose track is in image bounds;
best N = lowest camera_selection.score_camera_for_landmark (normal at the neutral GT vertex vs camera axis); N=0 means all candidates.
usage: build_lm_cams.py check | build N [N ...]   (N=0 -> 'all') -> lm_ss_alltracker_c<N|all>/<cap>/..., ss/wrap_tasks_c<N|all>.tsv"""
import os, sys, json, shutil, glob
os.environ["AVA256_INNER_LIP"] = "1"; os.environ["AVA256_EXTRA_SKIN"] = "1"
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp"); sys.path.insert(0, "/scratch/niwri/tracker_eval")
from gt_lib import *
from ava_triptych import camera_utils, DATA
import run_neutral_skin_propagation as rn, trimesh
import camera_selection as cs_

W = Path("/scratch/niwri/alltracker_prod/wrapexp"); E = Path("/scratch/niwri/tracker_eval/data_s1"); X = Path("/scratch/niwri/tracker_eval/data_s1x")
CAPS = ["20230718--1434--YYA788", "20230407--1229--UMQ592", "20221213--1425--VBY735"]
mode = sys.argv[1]; Ns = [int(n) for n in sys.argv[2:]]
tri = rn.load_triangulate_point(rn.DEFAULTS["triangulate_script_path"])
tag = lambda n: "all" if n == 0 else str(n)
read = lambda m, cap: [json.loads(l) for l in open(W / f"lm_ss_{m}" / cap / "landmarks.jsonl")]
out_by_n = {n: {c: [] for c in CAPS} for n in Ns}; ncams = {n: [] for n in Ns}; agree = []
for cap in CAPS:
    meta = json.load(open(E / cap / "meta.json")); P = np.load(E / cap / "prep.npz"); P = {k: P[k] for k in P.files}
    full = json.load(open(X / cap / "meta_full.json")); evalc = set(full["eval_cams"]); pool = sorted(set(full["eval_cams"]) | set(full["extra_cams"]))
    idx = [int(i) for i in P["idx"]]; row_of = {i: k for k, i in enumerate(idx)}; nf = meta["neutral"]
    actor = mesh_utils.resolve_capture_dir(DATA, cap); cams = {c: camera_utils.load_camera(actor, c) for c in pool}; res = {c: rn.resolution_from_K(cams[c][0]) for c in pool}
    src = {}
    for c in full["eval_cams"]: src[c] = np.load(E / cap / "tracks_alltracker.npz")
    for g in sorted(glob.glob(str(X / f"{cap}__g*" / cap / "tracks_alltracker.npz"))):
        z = np.load(g)
        for c in {k.split("|")[0] for k in z.files}: src[c] = z
    fr_seg = {f: s for s, fr in meta["segments"].items() for f in fr}
    V0 = world_verts(actor, nf); vid, _ = neutral_vertex_map(actor, nf, P["xyz0"])
    N0 = trimesh.Trimesh(vertices=V0, faces=gt_faces(), process=False).vertex_normals[vid]
    score = {(r, c): cs_.score_camera_for_landmark(N0[r], cams[c][1]) for r in range(len(idx)) for c in pool}
    base = read("alltracker", cap); raft = {(r["frame_id"], r["group"]): {p["index"]: p for p in r["payload"]["points"]} for r in read("raft", cap)}
    tc = {}
    def track2d(cam, seg, f, r):
        if cam not in src: return None
        k = (cam, seg)
        if k not in tc:
            z = src[cam]
            tc[k] = (z[f"{cam}|{seg}"], {str(x): i for i, x in enumerate(z[f"{cam}|{seg}|frames"])}, {int(x): i for i, x in enumerate(z[f"{cam}|lm"])}) if f"{cam}|{seg}" in z.files else None
        if tc[k] is None: return None
        tr, fi, li = tc[k]
        return tr[fi[f], li[r]] if (f in fi and r in li) else None
    for rec in base:
        f = rec["frame_id"]; g = rec["group"]; seg = fr_seg.get(f)
        pays = {n: json.loads(json.dumps(rec["payload"])) for n in Ns}
        for pi, p in enumerate(rec["payload"]["points"]):
            i = p["index"]; r = row_of.get(i); other = raft.get((f, g), {}).get(i)
            tracked = r is not None and other is not None and np.linalg.norm(np.array([p["x"], p["y"], p["z"]]) - np.array([other["x"], other["y"], other["z"]])) > 1e-6
            if not tracked or seg is None: continue
            cand = [c for c in p["cameras_used"] if track2d(c, seg, f, r) is not None]
            for c in full["assign_full"][r]:
                if c in evalc: continue
                xy = track2d(c, seg, f, r)
                if xy is not None and rn.is_in_bounds_px(float(xy[0]), float(xy[1]), *res[c]): cand.append(c)
            if mode == "check":   # does the in-bounds rule reproduce the original cameras_used for the eval cameras?
                ev = {c for c in full["assign_full"][r] if c in evalc and track2d(c, seg, f, r) is not None and rn.is_in_bounds_px(float(track2d(c, seg, f, r)[0]), float(track2d(c, seg, f, r)[1]), *res[c])}
                agree.append(ev == set(p["cameras_used"])); continue
            if len(cand) < 2: continue
            cand.sort(key=lambda c: score[(r, c)])
            for n in Ns:
                sub = cand if n == 0 else cand[:n]
                xyz = tri([(q, tuple(map(float, track2d(c, seg, f, r))), True) for q, c in enumerate(sub)], np.array([cams[c][0] for c in sub]), [cams[c][1] for c in sub])
                if xyz is None: continue
                q = pays[n]["points"][pi]; q["x"], q["y"], q["z"] = (float(v) for v in xyz); q["cameras_used"] = sub; ncams[n].append(len(sub))
        for n in Ns: out_by_n[n][cap].append(dict(frame_id=f, group=g, payload=pays[n]))
    print(cap[-6:], "done", flush=True)
if mode == "check":
    print("in-bounds rule reproduces original cameras_used on %.1f%% of tracked points (%d)" % (100 * np.mean(agree), len(agree))); sys.exit()
for n in Ns:
    for cap in CAPS:
        d = W / f"lm_ss_alltracker_c{tag(n)}" / cap; d.mkdir(parents=True, exist_ok=True)
        with open(d / "landmarks.jsonl", "w") as fo:
            for o in out_by_n[n][cap]: fo.write(json.dumps(o, separators=(",", ":")) + "\n")
        for fn in ("neutral_frame.json", "ear_tops.json"): shutil.copy2(W / "lm_ss_alltracker" / cap / fn, d / fn)
    with open(W / "ss" / f"wrap_tasks_c{tag(n)}.tsv", "w") as fo:
        for l in open(W / "ss" / "wrap_tasks_ss.tsv"):
            v, c, f, nf_ = l.split()
            if v == "ss_alltracker": fo.write(f"ss_alltracker_c{tag(n)}\t{c}\t{f}\t{nf_}\n")
    a = np.array(ncams[n]); print("N", tag(n), "cameras used per tracked point: mean %.2f median %d max %d" % (a.mean(), np.median(a), a.max()))
