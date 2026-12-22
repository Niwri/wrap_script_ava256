"""Shared setup for the Multiface scoring scripts: production code copy (flags OFF), Multiface roots, GT helpers."""
import os, sys, json, glob
CODE = "/scratch/niwri/multiface_run_x/code_prod"
for k in ("AVA256_INNER_LIP", "AVA256_EXTRA_SKIN"): os.environ.pop(k, None)
sys.path.insert(0, CODE)
import numpy as np
from pathlib import Path
import camera_utils, mesh_utils, render_wrapped_landmarks, extract_obj as X
for m in (camera_utils, mesh_utils, render_wrapped_landmarks): assert m.__file__.startswith(CODE), m.__file__
DATA = Path("/scratch/niwri/multiface_ava_x"); RUN = Path("/scratch/niwri/multiface_run_x")
VARIANT = os.environ.get("MF_VARIANT", "prod")      # prod = RAFT+CoTracker3 production pipeline, at = AllTracker pipeline
AT_DIR = RUN / ("alltracker_l2" if VARIANT in ("l2", "l2fix") else "alltracker")      # l2 = AllTracker pipeline with the adaptive L=2 frame plan
OUT, LM = (RUN / "output", RUN / "landmarks") if VARIANT == "prod" else ((RUN / "variants" / "fix4", AT_DIR / "landmarks") if VARIANT == "l2fix" else (AT_DIR / "output", AT_DIR / "landmarks"))
ONL2 = bool(os.environ.get("MF_ONL2"))      # score prod/at wraps on exactly the L=2 plan frames (time-matched comparison)
REG_FF = os.environ.get("MF_REGIONS") == "ff"      # FlowFace-style regions (eyes, nose, mouth, ears) built from the paper's mask figure
SUF = {"prod": "", "at": "_at", "l2": "_l2", "l2fix": "_l2fix"}[VARIANT] + ("_onl2" if ONL2 else "") + ("_ff" if REG_FF else "")
PROD_LM = RUN / "landmarks"
IMG_W, IMG_H = 667, 1024                     # converted image size (true size; production's resolution_from_K would give a K-derived canvas)
def caps(): return sorted(p.name for p in DATA.iterdir() if (p / "decoder").is_dir())
def gt_world(actor, f): return X.load_mesh_vertices(actor, f) @ X.load_head_pose(actor, f)[:3, :3].T + X.load_head_pose(actor, f)[:3, 3]
def mf_faces():
    p = sorted(glob.glob("/scratch/niwri/multiface/*/m--*/tracked_mesh/E001_Neutral_Eyes_Open/*.obj"))[0]
    return np.array([[int(t.split("/")[0]) - 1 for t in l.split()[1:4]] for l in open(p) if l.startswith("f ")], np.int64)
def mf_regions():
    R = np.load("/scratch/niwri/multiface_run_x/eval/ff_regions/regions_ff.npz" if REG_FF else "/scratch/niwri/alltracker_prod/wrapexp/ss/regions_gt.npz"); vl = R["vert_label"]; F = mf_faces(); L = vl[F]            # vertex labels carry over (same template)
    fl = np.full(len(F), -1, np.int64)
    for i, l in enumerate(L):
        u, c = np.unique(l, return_counts=True)
        if c.max() >= 2 and u[c.argmax()] >= 0: fl[i] = u[c.argmax()]
    return [str(n) for n in R["names"]], fl
def neutral_id(cap): return json.load(open(LM / cap / "neutral_frame.json"))["frame_id"]
def segments(cap):
    import csv; s = {}
    for r in csv.DictReader(open(DATA / cap / "decoder" / "frame_list.csv")): s.setdefault(r["seg_id"], []).append(r["frame_id"].strip().zfill(6))
    return s
