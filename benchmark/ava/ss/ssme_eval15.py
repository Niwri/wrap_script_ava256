"""SSME (FlowFace Sec 3.3) + masked-region chamfer for wrapped meshes vs the Ava-256 GT mesh.
usage: ssme_eval.py CAPTURE MODEL [MODEL ...]   -> ss/results/<cap>_<model>.json
GT   : Ava-256 kinematic_tracking mesh (7306 verts, face_topology.obj), world space (gt_lib.world_verts).
Pred : wrapped_mesh.obj of wraps/ss_<model>/<frame>/<cap>/<frame>, undone to world space (render_wrapped_landmarks.load_wrapped_mesh_world).
Region (V): the wrap's own per-segment face_ray_mask_<seg>_included.json faces (FLAME topology); GT region = GT neutral vertices lying on that neutral wrapped surface (<3 units).
SSME_h = mean over t of EPE_{t:t+h}; EPE = mean over region pixels of ||flow_pred - flow_gt||_2 (px); flow = screen-space displacement of the surface point seen at pixel p in frame t,
         obtained by barycentric interpolation of projected-vertex displacements (rasterised at frame t, both meshes with the same camera/resolution); mask = pixels whose visible triangle lies in the region for BOTH meshes.
Chamfer: GT region vertices -> pred region surface (as in FlowFace/NoW: GT vertex to predicted mesh), and the reverse, per frame, world units (~mm); no alignment (same world frame)."""
import os, sys, json, time
sys.path.insert(0, "/scratch/niwri/alltracker_prod/wrapexp"); sys.path.insert(0, "/scratch/niwri/tracker_eval")
from common import *
import numpy as np, torch, trimesh, nvdiffrast.torch as dr
import gt_lib
cap = sys.argv[1]; models = sys.argv[2:]
W = Path("/scratch/niwri/alltracker_prod/wrapexp"); actor = mesh_utils.resolve_capture_dir(DATA, cap)
meta = json.load(open(f"/scratch/niwri/tracker_eval/data_n15/{cap}/meta.json")); wins = json.load(open(f"/scratch/niwri/tracker_eval/data_n15/{cap}/ss_windows.json"))
nfid = meta["neutral"]; cams = {c: camera_utils.load_camera(actor, c) for c in meta["cams"]}
dev = "cuda"; ctx = dr.RasterizeCudaContext()
gt_faces = gt_lib.gt_faces()
RG = np.load("/scratch/niwri/alltracker_prod/wrapexp/ss/regions_gt.npz"); RNAMES = [str(n) for n in RG["names"]]
# neutral wrapped mesh (world) + GT neutral
nv, nf = render_wrapped_landmarks.load_wrapped_mesh_world(OUT, cap, nfid)
gt_n = gt_lib.world_verts(actor, nfid)
from scipy.spatial import cKDTree
def region_for(seg):
    inc = np.array(json.load(open(OUT / cap / nfid / f"face_ray_mask_{seg}_included.json")), dtype=np.int64)
    sub = trimesh.Trimesh(nv, nf[inc], process=False)
    _, d, _ = trimesh.proximity.closest_point(sub, gt_n)
    gv = d < 3.0                                   # GT vertices on the wrap's masked region
    gf = gv[gt_faces].all(1)                       # GT triangles inside the region
    return inc, gv, gf
def clip(V, c, H, Wd):
    K, Rt = cams[c]; X = V @ Rt[:3, :3].T + Rt[:3, 3]; z = X[:, 2]
    px = X[:, 0] / z * K[0, 0] + K[0, 2]; py = X[:, 1] / z * K[1, 1] + K[1, 2]
    return px, py, z
def raster(px, py, z, faces_t, H, Wd):
    zn, zf = max(z.min() - 1, 1e-3), z.max() + 1
    px, py, z = (tens(np.asarray(a, dtype=np.float32)) for a in (px, py, z))
    pos = torch.stack([(2 * px / Wd - 1) * z, (2 * py / H - 1) * z, ((z - zn) / (zf - zn) * 2 - 1) * z, z], -1).float()[None]
    rast, _ = dr.rasterize(ctx, pos.contiguous(), faces_t, (H, Wd))
    return rast[0]                                  # (H,W,4): u,v,zbuf,tri_id+1
def tens(a): return torch.as_tensor(a, device=dev)
gtf_t = tens(gt_faces.astype(np.int32)); rlab_t = tens(RG["face_label"])
out = {m: dict(windows=[]) for m in models}
GTcache = {}
for wi, w in enumerate(wins):
    frames = w["frames"]; seg = w["seg"]; inc, gvmask, gfmask = region_for(seg); T = len(frames)
    GTV = [gt_lib.world_verts(actor, f) for f in frames]
    gfm_t = tens(gfmask)
    for m in models:
        root0 = lambda f: W / "wraps" / f"ss_{m}" / f
        P = []; ok = []
        for f in frames:
            try: v, fc = render_wrapped_landmarks.load_wrapped_mesh_world(root0(f), cap, f); P.append(v); ok.append(True)
            except FileNotFoundError: P.append(None); ok.append(False)
        okidx = [i for i in range(T) if ok[i]]
        res = dict(kind=w["kind"], seg=seg, frames=frames, wrapped=int(sum(ok)), ssme_h={}, ssme_cam={}, chamfer=[])
        if not okidx: out[m]["windows"].append(res); continue
        pf = fc.astype(np.int32); pfm_t = tens(np.isin(np.arange(len(fc)), inc)); pf_t = tens(pf)
        # chamfer (per wrapped frame)
        for i in okidx:
            sub = trimesh.Trimesh(P[i], fc[inc], process=False)
            _, d1, _ = trimesh.proximity.closest_point(sub, GTV[i][gvmask])               # GT region vertex -> predicted region surface
            gsub = trimesh.Trimesh(GTV[i], gt_faces[gfmask], process=False)
            pv = np.unique(fc[inc]); _, d2, _ = trimesh.proximity.closest_point(gsub, P[i][pv])   # predicted region vertex -> GT region surface
            res["chamfer"].append(dict(frame=frames[i], gt2pred_mean=float(d1.mean()), gt2pred_med=float(np.median(d1)), pred2gt_mean=float(d2.mean()), pred2gt_med=float(np.median(d2))))
        # SSME
        H_ = {h: [] for h in range(1, 31)}; Hc = {}
        HR = {r: {h: [] for h in range(1, 31)} for r in RNAMES}; PX = {r: [] for r in RNAMES}
        for c in cams:
            K, Rt = cams[c]; Wd, H = rn.resolution_from_K(K)
            gs = [tens(np.stack(clip(GTV[i], c, H, Wd)[:2], -1)).float() for i in range(T)]
            ps = {i: tens(np.stack(clip(P[i], c, H, Wd)[:2], -1)).float() for i in okidx}
            for i in okidx:
                px, py, z = clip(GTV[i], c, H, Wd); rg = raster(px, py, z, gtf_t, H, Wd)
                px2, py2, z2 = clip(P[i], c, H, Wd); rp = raster(px2, py2, z2, pf_t, H, Wd)
                tg = rg[..., 3].long() - 1; tp = rp[..., 3].long() - 1
                msk = (tg >= 0) & (tp >= 0); msk &= gfm_t[tg.clamp(min=0)] & pfm_t[tp.clamp(min=0)]
                if msk.sum() < 50: continue
                ys, xs = torch.nonzero(msk, as_tuple=True)
                # region SSME: face mask (msk) * region of the GT triangle seen at the pixel (same region definition for every model)
                lab = rlab_t[tg[ys, xs]]; rsel = [lab == k for k in range(len(RNAMES))]
                for k, r in enumerate(RNAMES): PX[r].append(int(rsel[k].sum()))
                bg = torch.stack([rg[ys, xs, 0], rg[ys, xs, 1], 1 - rg[ys, xs, 0] - rg[ys, xs, 1]], -1); ig = gtf_t[tg[ys, xs]].long()
                bp = torch.stack([rp[ys, xs, 0], rp[ys, xs, 1], 1 - rp[ys, xs, 0] - rp[ys, xs, 1]], -1); ip = pf_t[tp[ys, xs]].long()
                for h in range(1, 31):
                    j = i + h
                    if j >= T or j not in ps: continue
                    fg = (bg[..., None] * (gs[j][ig] - gs[i][ig])).sum(1); fp = (bp[..., None] * (ps[j][ip] - ps[i][ip])).sum(1)
                    epe = (fg - fp).norm(dim=-1); e = epe.mean().item(); H_[h].append(e); Hc.setdefault((c, h), []).append(e)
                    for k, r in enumerate(RNAMES):
                        if PX[r][-1] >= 20: HR[r][h].append(epe[rsel[k]].mean().item())
        res["ssme_h"] = {h: (float(np.mean(v)) if v else None) for h, v in H_.items()}
        res["ssme_h_n"] = {h: len(v) for h, v in H_.items()}
        res["region_ssme_h"] = {r: {h: (float(np.mean(v)) if v else None) for h, v in d.items()} for r, d in HR.items()}
        res["region_px"] = {r: (float(np.mean(v)) if v else 0.0) for r, v in PX.items()}
        res["ssme_cam"] = {c: float(np.mean([np.mean(Hc[(c, h)]) for h in range(1, 31) if (c, h) in Hc])) for c in cams if any((c, h) in Hc for h in range(1, 31))}
        out[m]["windows"].append(res)
        print(cap, m, w["kind"], "wrapped", res["wrapped"], "/", T, "SSME h=1 %.3f h=10 %.3f h=30 %.3f" % tuple((res["ssme_h"][h] or float("nan")) for h in (1, 10, 30)),
              "chamfer gt2pred %.3f" % (np.mean([c["gt2pred_mean"] for c in res["chamfer"]]) if res["chamfer"] else float("nan")), flush=True)
(W / "ss" / "results15").mkdir(exist_ok=True)
for m in models: json.dump(out[m], open(W / "ss" / "results15" / f"{cap}_{m}.json", "w"))
