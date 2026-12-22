"""Landmark roots for the SSME N-camera study: AllTracker stride-1 tracks (5 eval cameras), each tracked landmark re-triangulated from only its best-N cameras.
Best = lowest camera_selection.score_camera_for_landmark (surface normal at the neutral GT vertex vs camera axis), among the cameras the original wrap input used (cameras_used).
Rows with <= N cameras, and the keypoints_3d-direct rows (identical for every model), are copied unchanged from lm_ss_alltracker.
usage: build_lm_ncam.py check            -> reproduce lm_ss_alltracker from all cameras (sanity)
       build_lm_ncam.py build N [N ...]  -> lm_ss_alltracker_n<N>/<cap>/{landmarks.jsonl, neutral_frame.json, ear_tops.json} + ss/wrap_tasks_ncam.tsv"""
import os, sys, json, shutil
os.environ["AVA256_INNER_LIP"] = "1"; os.environ["AVA256_EXTRA_SKIN"] = "1"
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp"); sys.path.insert(0, "/scratch/niwri/tracker_eval")
from gt_lib import *
from ava_triptych import camera_utils, DATA
import run_neutral_skin_propagation as rn, trimesh
import camera_selection as cs_

W = Path("/scratch/niwri/alltracker_prod/wrapexp"); E = Path("/scratch/niwri/tracker_eval/data_s1")
CAPS = ["20230718--1434--YYA788", "20230407--1229--UMQ592", "20221213--1425--VBY735"]
mode = sys.argv[1]; Ns = [int(n) for n in sys.argv[2:]]
tri = rn.load_triangulate_point(rn.DEFAULTS["triangulate_script_path"])


def read(m, cap):
    recs = [json.loads(l) for l in open(W / f"lm_ss_{m}" / cap / "landmarks.jsonl")]
    return recs


tasks = []; stats = {}
for cap in CAPS:
    meta = json.load(open(E / cap / "meta.json")); P = np.load(E / cap / "prep.npz"); P = {k: P[k] for k in P.files}
    idx = [int(i) for i in P["idx"]]; row_of = {i: k for k, i in enumerate(idx)}; nf = meta["neutral"]
    actor = mesh_utils.resolve_capture_dir(DATA, cap)
    cams = {c: camera_utils.load_camera(actor, c) for c in meta["cams"]}
    Z = np.load(E / cap / "tracks_alltracker.npz"); fr_seg = {f: s for s, fr in meta["segments"].items() for f in fr}
    V0 = world_verts(actor, nf); vid, _ = neutral_vertex_map(actor, nf, P["xyz0"])
    N0 = trimesh.Trimesh(vertices=V0, faces=gt_faces(), process=False).vertex_normals[vid]
    score = {(r, c): cs_.score_camera_for_landmark(N0[r], cams[c][1]) for r in range(len(idx)) for c in cams}
    base = read("alltracker", cap); raft = {(r["frame_id"], r["group"]): {p["index"]: p for p in r["payload"]["points"]} for r in read("raft", cap)}
    tcache = {}
    def track2d(cam, seg, f, r):
        k = (cam, seg)
        if k not in tcache:
            tcache[k] = (Z[f"{cam}|{seg}"], {str(x): i for i, x in enumerate(Z[f"{cam}|{seg}|frames"])}, {int(x): i for i, x in enumerate(Z[f"{cam}|lm"])})
        tr, fi, li = tcache[k]
        return tr[fi[f], li[r]] if (f in fi and r in li) else None
    for N in (Ns if mode == "build" else [99]):
        out = []; n_re = n_same = n_max = 0; errs = []
        for rec in base:
            f = rec["frame_id"]; g = rec["group"]; pay = json.loads(json.dumps(rec["payload"])); seg = fr_seg.get(f)
            for p in pay["points"]:
                i = p["index"]; r = row_of.get(i)
                other = raft.get((f, g), {}).get(i)
                tracked = r is not None and other is not None and np.linalg.norm(np.array([p["x"], p["y"], p["z"]]) - np.array([other["x"], other["y"], other["z"]])) > 1e-6
                if not tracked or seg is None: n_same += 1; continue
                cand = [c for c in p["cameras_used"] if track2d(c, seg, f, r) is not None]
                if len(cand) < 2: n_same += 1; continue
                if mode == "build" and len(cand) <= N: n_same += 1; continue
                cand.sort(key=lambda c: score[(r, c)]); sub = cand if mode == "check" else cand[:N]
                xyz = tri([(q, tuple(map(float, track2d(c, seg, f, r))), True) for q, c in enumerate(sub)], np.array([cams[c][0] for c in sub]), [cams[c][1] for c in sub])
                if xyz is None: n_same += 1; continue
                if mode == "check": errs.append(float(np.linalg.norm(np.asarray(xyz) - [p["x"], p["y"], p["z"]]))); n_max = max(n_max, len(cand)); continue
                p["x"], p["y"], p["z"] = (float(v) for v in xyz); p["cameras_used"] = sub; n_re += 1
            out.append(dict(frame_id=f, group=g, payload=pay))
        if mode == "check":
            e = np.array(errs); print(cap[-6:], "reproduce", len(e), "points: |new-orig| median %.2e p99 %.2e max %.2e (mm); max cams %d, unchanged rows %d" % (np.median(e), np.percentile(e, 99), e.max(), n_max, n_same), flush=True); continue
        d = W / f"lm_ss_alltracker_n{N}" / cap; d.mkdir(parents=True, exist_ok=True)
        with open(d / "landmarks.jsonl", "w") as fo:
            for o in out: fo.write(json.dumps(o, separators=(",", ":")) + "\n")
        for n in ("neutral_frame.json", "ear_tops.json"): shutil.copy2(W / "lm_ss_alltracker" / cap / n, d / n)
        print(cap[-6:], "N", N, "re-triangulated", n_re, "unchanged", n_same, flush=True)
if mode == "build":
    for N in Ns:
        with open(W / "ss" / f"wrap_tasks_n{N}.tsv", "w") as fo:
            for l in open(W / "ss" / "wrap_tasks_ss.tsv"):
                v, c, f, nf_ = l.split()
                if v == "ss_alltracker": fo.write(f"ss_alltracker_n{N}\t{c}\t{f}\t{nf_}\n")
