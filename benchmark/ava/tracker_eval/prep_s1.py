"""Per capture: propagated landmarks (same set the pipeline propagates), their camera assignment, neutral 3D seed, closest mesh vertex, per-frame GT.
usage: prep.py CAPTURE CAM [CAM ...]   -> data/<capture>/prep.npz + meta.json"""
import os, sys, json, csv, collections
os.environ["AVA256_INNER_LIP"]="1"; os.environ["AVA256_EXTRA_SKIN"]="1"
from gt_lib import *
from ava_triptych import rwl, DATA, OUT, LM, camera_utils
import run_neutral_skin_propagation as rn
cap=sys.argv[1]; cams=sys.argv[2:]; actor=mesh_utils.resolve_capture_dir(DATA,cap)
D=Path("/scratch/niwri/tracker_eval/data_s1")/cap; D.mkdir(parents=True,exist_ok=True)
nfid=json.load(open(LM/cap/"neutral_frame.json"))["frame_id"]
pts=[p for p in rwl.load_frame_points(LM,cap,nfid) if str(p.get("method","")).startswith(("cotracker","raft"))]
pts.sort(key=lambda p:p["index"]); idx=np.array([p["index"] for p in pts]); xyz0=np.array([[p[k] for k in "xyz"] for p in pts])
groups=[rn.group_for_index(int(i)) for i in idx]
assign=[[c for c in p["cameras_attempted"] if c in cams] for p in pts]
keep=[k for k,a in enumerate(assign) if len(a)>=1]
print("landmarks:",len(idx),"with >=1 eval cam:",len(keep),"with >=2:",sum(len(a)>=2 for a in assign))
vid,dist=neutral_vertex_map(actor,nfid,xyz0)
seg={s:list(fr) for s,fr in rn.read_segments(actor).items()}   # the pipeline's --frame-stride 10 selection
def has_mesh(f):
    try: world_verts(actor,f); return True
    except FileNotFoundError: return False
seg={s:[f for f in fr if has_mesh(f)] for s,fr in seg.items()}; seg={s:fr for s,fr in seg.items() if fr}
frames=[f for fr in seg.values() for f in fr]
V0=world_verts(actor,nfid)
GTV=np.zeros((len(frames),len(idx),3)); 
for t,f in enumerate(frames):
    Vt=world_verts(actor,f); GTV[t]=Vt[vid]
GTD=xyz0[None]+GTV-V0[vid][None]    # offset-corrected: seed + motion of its closest vertex
np.savez(D/"prep.npz",idx=idx,xyz0=xyz0,vid=vid,dist=dist,GTV=GTV,GTD=GTD)
json.dump(dict(capture=cap,neutral=nfid,cams=cams,groups=groups,assign=assign,segments=seg,frames=frames),open(D/"meta.json","w"))
print("frames",len(frames),"segments",len(seg),"nearest-vertex dist mean %.2f"%dist.mean())
