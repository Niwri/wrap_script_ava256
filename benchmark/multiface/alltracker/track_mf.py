"""Run one point tracker on a capture: per (camera, segment) clip [neutral frame, segment frames...], seeds = neutral 3D seed projected into that camera.
usage: track.py CAPTURE MODEL [--max-seg N] [--tag T]   MODEL in pipeline raft cotracker3 alltracker cowtracker tapnext trackon2 trackon_r
writes data/<capture>/tracks_<MODEL>.npz  (key "cam|seg" -> (T_seg, N_cam, 2) px, order = meta lm list of that cam)"""
import os, sys, json, time, argparse
sys.path.insert(0, "/scratch/niwri/tracker_eval")
os.environ["AVA256_INNER_LIP"]="1"; os.environ["AVA256_EXTRA_SKIN"]="1"
T_ROOT="/project/6108553/niwri/trackers"
ap=argparse.ArgumentParser(); ap.add_argument("capture"); ap.add_argument("model"); ap.add_argument("--max-seg",type=int,default=0); ap.add_argument("--segs",nargs="*"); ap.add_argument("--tag",default="")
a=ap.parse_args(); M=a.model
if M.startswith("alltracker"): sys.path.insert(0,f"{T_ROOT}/alltracker")
if M=="cowtracker": sys.path[:0]=[f"{T_ROOT}/cowtracker", f"{T_ROOT}/cowtracker/cowtracker/thirdparty"]
if M=="tapnext": sys.path.insert(0,f"{T_ROOT}/tapnet")
if M.startswith("trackon"): sys.path[:0]=[f"{T_ROOT}/shims", f"{T_ROOT}/track_on"]
sys.path.insert(0,f"{T_ROOT}/site")   # extra deps (timm, transformers, xformers, ...), appended after the repo roots above
from gt_lib import *
import torch, cv2, torch.nn.functional as F
import camera_utils
DATA = Path('/scratch/niwri/multiface_ava_x')
import run_neutral_skin_propagation as rn
dev="cuda"
cap=a.capture; actor=mesh_utils.resolve_capture_dir(DATA,cap); D=Path(os.environ.get("TRACK_DATA","/scratch/niwri/tracker_eval/data"))/cap
meta=json.load(open(D/"meta.json")); P=np.load(D/"prep.npz"); nfid=meta["neutral"]; MODELS="/datasets/nersemble-data/models"

def resize_clip(frames, h, w): return [cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA if f.shape[0]>h else cv2.INTER_LINEAR) for f in frames]
def sample_dense(maps, seeds, H, W):
    """maps (T,C,H,W) cuda, seeds (N,2) px in that frame size -> (T,N,C)"""
    g=torch.tensor(seeds,dtype=torch.float32,device=maps.device); g=torch.stack([g[:,0]/(W-1)*2-1,g[:,1]/(H-1)*2-1],-1)[None,None].expand(maps.shape[0],-1,-1,-1)
    return F.grid_sample(maps.float(),g,mode="bilinear",padding_mode="border",align_corners=True)[:,:,0].permute(0,2,1)

class Tracker:
    mode="direct"
    def track(self, clip, seeds):  # clip list of HxWx3 uint8 (clip[0]=neutral), seeds (N,2) -> (T,N,2), frame 0 = query
        raise NotImplementedError

class CoTracker3(Tracker):
    def __init__(s): s.m=rn.load_cotracker_model(rn.DEFAULTS["cotracker_root"], f"{MODELS}/scaled_offline.pth")
    def track(s, clip, seeds):
        r=rn.cotracker_track_clip(s.m, clip, 0, {i:tuple(x) for i,x in enumerate(seeds)}); return np.array([[r[t][i][0] for i in range(len(seeds))] for t in range(len(clip))])
class Raft(Tracker):
    def __init__(s): s.m=rn.load_raft_model(f"{MODELS}/raft_large_C_T_SKHT_V2-ff5fadd5.pth")
    def track(s, clip, seeds):
        sd={i:tuple(x) for i,x in enumerate(seeds)}; out=[np.array(seeds)]
        for im in clip[1:]: h=rn.raft_hop(s.m, clip[0], im, sd); out.append(np.array([h[i][0] for i in range(len(seeds))]))
        return np.array(out)
class Pipeline(Tracker):
    """the production method: RAFT hop neutral -> first frame of the segment, then CoTracker3 chain over the segment (neutral segment: CoTracker3 with query at the neutral frame)."""
    mode="pipeline"
    def __init__(s): s.c=rn.load_cotracker_model(rn.DEFAULTS["cotracker_root"], f"{MODELS}/scaled_offline.pth"); s.r=rn.load_raft_model(f"{MODELS}/raft_large_C_T_SKHT_V2-ff5fadd5.pth")
    def track_seg(s, neutral, seg_imgs, seg_frames, seeds):
        sd={i:tuple(x) for i,x in enumerate(seeds)}
        if nfid in seg_frames:
            r=rn.cotracker_track_clip(s.c, seg_imgs, seg_frames.index(nfid), sd)
        else:
            h=rn.raft_hop(s.r, neutral, seg_imgs[0], sd); r=rn.cotracker_track_clip(s.c, seg_imgs, 0, {i:tuple(h[i][0]) for i in range(len(seeds))})
        return np.array([[r[t][i][0] for i in range(len(seeds))] for t in range(len(seg_imgs))])
class AllTracker(Tracker):
    def __init__(s):
        from nets.alltracker import Net
        s.m=Net(seqlen=16); sd=torch.load(f"{T_ROOT}/weights/alltracker.pth",map_location="cpu"); s.m.load_state_dict(sd["model"],strict=True); s.m.to(dev).eval()
    def track(s, clip, seeds):
        H0,W0=clip[0].shape[:2]; h,w=H0//8*8, W0//8*8; sc=np.array([w/W0,h/H0]); x=resize_clip(clip,h,w)
        rg=torch.from_numpy(np.stack(x)).permute(0,3,1,2)[None].float().to(dev)
        with torch.no_grad(): fl,_,_,_=s.m.forward_sliding(rg,iters=4,sw=None,is_training=False)
        fl=fl[0].to(dev)  # T,2,H,W displacement of query-frame pixels
        if fl.dim()==3: fl=torch.stack([torch.zeros_like(fl),fl],0)  # 2-frame clip: forward_sliding drops the time axis -> (2,2,H,W), row 0 = query frame
        sd=np.array(seeds)*sc; d=sample_dense(fl,sd,h,w).cpu().numpy(); return (sd[None]+d)/sc
class AllTrackerLong(AllTracker):
    """Same AllTracker sliding-window model, frames resized so the long side = AT_LONG px (default 512, the paper's fast 'realtime' resolution); tracks scaled back to full res."""
    def track(s, clip, seeds):
        H0,W0=clip[0].shape[:2]; k=int(os.environ.get("AT_LONG","512"))/max(H0,W0); h,w=max(8,int(round(H0*k/8))*8),max(8,int(round(W0*k/8))*8); sc=np.array([w/W0,h/H0]); x=resize_clip(clip,h,w)
        rg=torch.from_numpy(np.stack(x)).permute(0,3,1,2)[None].float().to(dev)
        with torch.no_grad(): fl,_,_,_=s.m.forward_sliding(rg,iters=4,sw=None,is_training=False)
        fl=fl[0].to(dev)
        if fl.dim()==3: fl=torch.stack([torch.zeros_like(fl),fl],0)
        sd=np.array(seeds)*sc; d=sample_dense(fl,sd,h,w).cpu().numpy(); return (sd[None]+d)/sc
class CoW(Tracker):
    def __init__(s, long_side=672):
        from cowtracker import CoWTracker
        s.m=CoWTracker.from_checkpoint(f"{T_ROOT}/weights/cowtracker_model.pth",device=dev,dtype=torch.bfloat16); s.ls=long_side
    def track(s, clip, seeds):
        H0,W0=clip[0].shape[:2]; k=s.ls/max(H0,W0); h,w=max(56,int(round(H0*k/56))*56),max(56,int(round(W0*k/56))*56); sc=np.array([w/W0,h/H0]); x=resize_clip(clip,h,w)
        C=int(os.environ.get("COW_CHUNK","0")); sd=np.array(seeds)*sc
        if C and len(x)>C+1:   # long clips (stride 1): [neutral + C frames] per call, memory grows with T
            outs=[]
            for i in range(1,len(x),C):
                v=torch.from_numpy(np.stack([x[0]]+x[i:i+C])).permute(0,3,1,2).float().to(dev).to(torch.bfloat16)
                with torch.no_grad(): pr=s.m(v)
                tr=pr["track"][0].permute(0,3,1,2); o=sample_dense(tr,sd,h,w).cpu().numpy()
                outs.append(o if i==1 else o[1:]); del v,pr,tr; torch.cuda.empty_cache()
            return np.concatenate(outs)/sc
        v=torch.from_numpy(np.stack(x)).permute(0,3,1,2).float().to(dev).to(torch.bfloat16)
        with torch.no_grad(): pr=s.m(v)
        tr=pr["track"][0].permute(0,3,1,2)   # T,2,H,W absolute px of the query-frame pixel in frame t
        out=sample_dense(tr,sd,h,w).cpu().numpy(); return out/sc
class TapNext(Tracker):
    def __init__(s):
        from tapnet.tapnext.tapnext_torch import TAPNext
        from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
        s.m=restore_model_from_jax_checkpoint(TAPNext(image_size=(256,256)), f"{T_ROOT}/weights/bootstapnext_ckpt.npz").to(dev).eval()
    def track(s, clip, seeds):
        H0,W0=clip[0].shape[:2]; sc=np.array([256/W0,256/H0]); x=resize_clip(clip,256,256)
        v=torch.from_numpy(np.stack(x)).float().to(dev)[None]/255*2-1   # b t h w c, [-1,1]
        sd=np.array(seeds)*sc; q=torch.tensor([[0.,y,x_] for x_,y in sd],dtype=torch.float32,device=dev)[None]   # (t, y, x)
        outs=[]
        with torch.no_grad(), torch.amp.autocast("cuda",dtype=torch.float16):
            tr,_,vis,state=s.m(video=v[:,:1],query_points=q); outs.append(tr.float())
            for t in range(1,v.shape[1]):
                tr,_,vis,state=s.m(video=v[:,t:t+1],state=state); outs.append(tr.float())
        o=torch.cat(outs,1)[0].cpu().numpy()[...,::-1]   # T,Q,2; TAPNext returns (y,x) like its (t,y,x) queries
        return o/sc
class TrackOn(Tracker):
    def __init__(s, ckpt):
        from model.trackon_predictor import Predictor
        s.m=Predictor(checkpoint_path=f"{T_ROOT}/weights/{ckpt}").to(dev).eval()
    def track(s, clip, seeds):
        v=torch.from_numpy(np.stack(clip)).permute(0,3,1,2)[None].float().to(dev); q=torch.tensor([[0.,x,y] for x,y in seeds],dtype=torch.float32,device=dev)[None]
        with torch.no_grad(): tr,vis=s.m(v,q)
        return tr[0].float().cpu().numpy()   # T,N,2

class Nersemble(Tracker):
    """NeRSemble's propagation strategy (nersemble-stuff/wrap_script/run_neutral_cotracker_propagation.py), functions copied verbatim:
    RAFT points (cheek/below-nostril skin vertices + eyebrow/undernose/chin) -> _run_model_batch_raft (anchor-frame search + bidirectional chaining with fwd-bwd checks);
    every other point -> CoTracker queried at the RAFT-chosen anchor frame at its RAFT-flowed position.  Runs at NeRSemble's delegation height (802 px)."""
    def __init__(s):
        import re, io, contextlib
        from torchvision.models.optical_flow import Raft_Large_Weights, RAFT as RaftModel
        import skin_landmarks
        src=open("/project/6108553/niwri/nersemble-stuff/wrap_script/run_neutral_cotracker_propagation.py").read().split("\n")
        code="from __future__ import annotations\n"+"\n".join(src[742:785])+"\n"+"\n".join(src[820:1067])
        ns=dict(np=np,torch=torch,device=dev,RAFT_WEIGHTS=Raft_Large_Weights.DEFAULT,RaftModel=RaftModel,CoTrackerPredictor=object,RAFT_REQUIRED_MB=0,COTRACKER_REQUIRED_MB=0,wait_for_gpu_memory=lambda *a,**k:None)
        exec(compile(code,"nersemble_verbatim","exec"),ns); s.ns=ns
        s.raft=rn.load_raft_model(f"{MODELS}/raft_large_C_T_SKHT_V2-ff5fadd5.pth"); s.cot=rn.load_cotracker_model(rn.DEFAULTS["cotracker_root"], f"{MODELS}/scaled_offline.pth")
        RAFT_V={2080,1575,3737,3670,3662,3726,3588,3582,2711,3115,3484,3471,3438,3432,3386,3390,3490,3801,3762}
        with contextlib.redirect_stdout(io.StringIO()): asg=skin_landmarks.assign_global_indices()
        rs={g for g,_r,v in asg if v in RAFT_V}
        s.isB=np.array([(int(i) in rs) or rn.group_for_index(int(i)) in {"eyebrow","undernose","chin"} for i in P["idx"]]); s.anchor={}
    def track(s, clip, seeds):
        H0,W0=clip[0].shape[:2]; h=802; w=int(round(W0*h/H0)); sc=np.array([w/W0,h/H0]); fr=np.stack(resize_clip(clip,h,w)); sd=np.array(seeds)*sc
        B=s.isB[s.lm]; out=np.zeros((len(clip),len(seeds),2),np.float32); key=(s.seg,len(clip))
        if key not in s.anchor:   # global anchor: computed once per segment from the first camera's full point set (NeRSemble: once per sequence from a reference camera)
            with torch.no_grad(): s.anchor[key]=s.ns["_find_anchor_frame"](s.raft,fr,sd.astype(np.float64))[0]
        at=s.anchor[key]
        with torch.no_grad():
            if B.any(): out[:,B]=s.ns["_run_model_batch_raft"](s.raft,fr,[tuple(x) for x in sd[B]],known_anchor_t=at)[0]
            if (~B).any(): out[:,~B]=s.ns["_run_model_batch_cotracker"](s.cot,fr,[tuple(x) for x in sd[~B]],raft_model_for_anchor=s.raft,known_anchor_t=at)[0]
        return out/sc

class CoAnchor(Nersemble):
    """CoTracker3 with NeRSemble's RAFT re-anchoring only: every point goes through the CoTracker path (never the RAFT-points path); the query frame is the RAFT-chosen
    anchor frame (_find_anchor_frame), queried at its RAFT-flowed position, tracked bidirectionally from there.  Same code as Nersemble.track, isB forced to False."""
    def __init__(s): super().__init__(); s.isB[:]=False

trk={"pipeline":Pipeline,"raft":Raft,"cotracker3":CoTracker3,"alltracker":AllTracker,"alltracker512":AllTrackerLong,"cowtracker":CoW,"tapnext":TapNext,"nersemble":Nersemble,"cot_anchor":CoAnchor,"trackon2":lambda:TrackOn("trackon2_dinov3_checkpoint.pt"),"trackon_r":lambda:TrackOn("track_on_r.pt")}[M]()
segs=meta["segments"]; names=list(segs); 
if a.segs: names=a.segs
if a.max_seg: names=names[:a.max_seg]
out={}; t0=time.time(); neutral_cache={}; TIMES=[]; torch.cuda.reset_peak_memory_stats()
for cam in meta["cams"]:
    lm=[k for k,asg in enumerate(meta["assign"]) if cam in asg]
    if not lm: continue
    K,Rt=camera_utils.load_camera(actor,cam); seeds=camera_utils.project_points(P["xyz0"][lm],K,Rt)[:,:2]
    try: neutral=camera_utils.load_image(actor,cam,nfid)
    except Exception as e: print(cam,"SKIPPED: no neutral-frame image",repr(e)[:80],flush=True); continue
    for s in names:
        fr=segs[s]; ims=[]; ok=[]
        for f in fr:
            try: ims.append(camera_utils.load_image(actor,cam,f)); ok.append(f)
            except Exception as e: pass
        if not ims: continue
        trk.lm=lm; trk.seg=s
        torch.cuda.synchronize(); tc=time.perf_counter()
        if trk.mode=="pipeline": tr=trk.track_seg(neutral,ims,ok,seeds)
        else: tr=trk.track([neutral]+ims,seeds)[1:]
        torch.cuda.synchronize(); TIMES.append(dict(cam=cam,seg=s,T=len(ok),N=len(seeds),sec=time.perf_counter()-tc))
        out[f"{cam}|{s}"]=tr.astype(np.float32); out[f"{cam}|{s}|frames"]=np.array(ok); out[f"{cam}|lm"]=np.array(lm)
    print(M,cam,"done",f"{time.time()-t0:.0f}s",flush=True)
json.dump(dict(model=M,gpu=torch.cuda.get_device_name(0),peak_mem_gb=torch.cuda.max_memory_allocated()/2**30,calls=TIMES),open(D/f"times_{M}{a.tag}.json","w"))
np.savez_compressed(D/f"tracks_{M}{a.tag}.npz",**out); print("saved",len(out),"entries",f"{time.time()-t0:.0f}s")
