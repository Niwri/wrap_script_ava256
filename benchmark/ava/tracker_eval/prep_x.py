"""Extra-camera AllTracker tracking setup for the SSME N-camera study (3 SSME-window segments only; cameras = production-assigned pool minus the 5 eval cameras).
usage: prep_x.py CAPTURE [GROUP_SIZE] -> data_s1x/<cap>__gNN/<cap>/{meta.json,prep.npz} (one track.py call each), data_s1x/<cap>/meta_full.json (full assignment)"""
import os, sys, json
os.environ["AVA256_INNER_LIP"] = "1"; os.environ["AVA256_EXTRA_SKIN"] = "1"
from gt_lib import *
from ava_triptych import rwl, DATA, LM
cap = sys.argv[1]; GS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
S1 = Path("/scratch/niwri/tracker_eval/data_s1") / cap; SX = Path("/scratch/niwri/tracker_eval/data_s1x"); (SX / cap).mkdir(parents=True, exist_ok=True)
m = json.load(open(S1 / "meta.json")); P = np.load(S1 / "prep.npz"); nfid = m["neutral"]
pts = sorted([p for p in rwl.load_frame_points(LM, cap, nfid) if str(p.get("method", "")).startswith(("cotracker", "raft"))], key=lambda p: p["index"])
assert [int(p["index"]) for p in pts] == [int(i) for i in P["idx"]], "row order differs from data_s1"
full = [list(p["cameras_attempted"]) for p in pts]
pool = sorted({c for a in full for c in a}); extra = [c for c in pool if c not in m["cams"]]
wins = json.load(open(S1 / "ss_windows.json")); segs = {w["seg"]: m["segments"][w["seg"]] for w in wins}
json.dump(dict(capture=cap, neutral=nfid, eval_cams=m["cams"], extra_cams=extra, assign_full=full, idx=[int(i) for i in P["idx"]]), open(SX / cap / "meta_full.json", "w"))
for k in range(0, len(extra), GS):
    cams = extra[k:k + GS]; gd = SX / f"{cap}__g{k // GS:02d}" / cap; gd.mkdir(parents=True, exist_ok=True)
    np.savez(gd / "prep.npz", idx=P["idx"], xyz0=P["xyz0"])
    json.dump(dict(capture=cap, neutral=nfid, cams=cams, groups=m["groups"], assign=[[c for c in a if c in cams] for a in full], segments=segs, frames=[f for v in segs.values() for f in v]), open(gd / "meta.json", "w"))
    print(gd.parent.name, cams)
