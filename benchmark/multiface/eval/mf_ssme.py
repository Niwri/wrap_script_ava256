"""SSME (FlowFace Sec 3.3, mean over h=1..30) + masked-region chamfer, production-pipeline wraps vs the Multiface tracked mesh. Same method as ssme_eval.py (Ava);
differences: GT topology = Multiface's face list (10936 tris), region triangle labels derived from Ava's vertex labels, image canvas = true 667x1024, windows = consecutive
31-frame chunks of the sentence (every listed frame is tracked + wrapped).
usage: mf_ssme.py CAP [CAP ...] -> eval/ssme_<cap>.json"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, json, time
from mf_common import *
import torch, trimesh, nvdiffrast.torch as dr
from scipy.spatial import cKDTree
dev = "cuda"; ctx = dr.RasterizeCudaContext(); RNAMES, FL = mf_regions(); GF = mf_faces(); WIN = 31
def tens(a): return torch.as_tensor(a, device=dev)
def clip(V, K, Rt):
    Xc = V @ Rt[:3, :3].T + Rt[:3, 3]; z = Xc[:, 2]; return Xc[:, 0] / z * K[0, 0] + K[0, 2], Xc[:, 1] / z * K[1, 1] + K[1, 2], z
def raster(px, py, z, faces_t):
    zn, zf = max(z.min() - 1, 1e-3), z.max() + 1; px, py, z = (tens(np.asarray(a, np.float32)) for a in (px, py, z))
    pos = torch.stack([(2 * px / IMG_W - 1) * z, (2 * py / IMG_H - 1) * z, ((z - zn) / (zf - zn) * 2 - 1) * z, z], -1).float()[None]
    return dr.rasterize(ctx, pos.contiguous(), faces_t, (IMG_H, IMG_W))[0][0]
gtf_t = tens(GF.astype(np.int32)); rlab_t = tens(FL)
for cap in sys.argv[1:]:
    actor = DATA / cap; nf = neutral_id(cap); cams = {c: camera_utils.load_camera(actor, c) for c in camera_utils.load_all_camera_ids(actor)}
    nv, nfc = render_wrapped_landmarks.load_wrapped_mesh_world(OUT, cap, nf); gt_n = gt_world(actor, nf)
    seg = [s for s in segments(cap) if s != "EXP_neutral_peak"][0]; frames_all = segments(cap)[seg]
    pack = {l[l.find('"frame_id":"') + 12:l.find('"frame_id":"') + 18] for l in open(LM / cap / "landmarks.jsonl")}
    if ONL2: pack = {l[l.find('"frame_id":"') + 12:l.find('"frame_id":"') + 18] for l in open(RUN / "alltracker_l2" / "landmarks" / cap / "landmarks.jsonl")}
    if VARIANT in ("l2", "l2fix") or ONL2:      # adaptive plan: only the planned frames were tracked + wrapped; windows are consecutive planned frames (h counts plan steps, not frame ids)
        fa = sorted(f for f in frames_all if f in pack); wins = [fa[i:i + WIN] for i in range(0, len(fa), WIN) if len(fa[i:i + WIN]) >= 12]
    else: wins = [frames_all[i:i + WIN] for i in range(0, len(frames_all) - WIN + 1, WIN)]
    inc = np.array(json.load(open(OUT / cap / nf / f"face_ray_mask_{seg}_included.json")), np.int64)
    sub = trimesh.Trimesh(nv, nfc[inc], process=False); _, d, _ = trimesh.proximity.closest_point(sub, gt_n)
    gv = d < 3.0; gfm = gv[GF].all(1); gfm_t = tens(gfm)
    res = dict(cap=cap, seg=seg, windows=[], region_names=RNAMES)
    for w in wins:
        T = len(w); GTV = [gt_world(actor, f) for f in w]; P = []; ok = []
        for f in w:
            try: v, fc = render_wrapped_landmarks.load_wrapped_mesh_world(OUT, cap, f); P.append(v); ok.append(True)
            except Exception: P.append(None); ok.append(False)
        okidx = [i for i in range(T) if ok[i]]; r = dict(frames=w, wrapped=len(okidx), chamfer=[], ssme_h={}, region_ssme_h={})
        if len(okidx) < 2: res["windows"].append(r); continue
        pf_t = tens(fc.astype(np.int32)); pfm_t = tens(np.isin(np.arange(len(fc)), inc))
        for i in okidx:
            sb = trimesh.Trimesh(P[i], fc[inc], process=False); _, d1, _ = trimesh.proximity.closest_point(sb, GTV[i][gv])
            gs = trimesh.Trimesh(GTV[i], GF[gfm], process=False); pv = np.unique(fc[inc]); _, d2, _ = trimesh.proximity.closest_point(gs, P[i][pv])
            r["chamfer"].append(dict(frame=w[i], gt2pred_mean=float(d1.mean()), gt2pred_med=float(np.median(d1)), pred2gt_mean=float(d2.mean()), pred2gt_med=float(np.median(d2))))
        H_ = {h: [] for h in range(1, 31)}; HR = {n: {h: [] for h in range(1, 31)} for n in RNAMES}
        for c, (K, Rt) in cams.items():
            gs_ = [tens(np.stack(clip(GTV[i], K, Rt)[:2], -1)).float() for i in range(T)]; ps_ = {i: tens(np.stack(clip(P[i], K, Rt)[:2], -1)).float() for i in okidx}
            for i in okidx:
                rg = raster(*clip(GTV[i], K, Rt), gtf_t); rp = raster(*clip(P[i], K, Rt), pf_t); tg = rg[..., 3].long() - 1; tp = rp[..., 3].long() - 1
                msk = (tg >= 0) & (tp >= 0); msk &= gfm_t[tg.clamp(min=0)] & pfm_t[tp.clamp(min=0)]
                if msk.sum() < 50: continue
                ys, xs = torch.nonzero(msk, as_tuple=True); lab = rlab_t[tg[ys, xs]]
                bg = torch.stack([rg[ys, xs, 0], rg[ys, xs, 1], 1 - rg[ys, xs, 0] - rg[ys, xs, 1]], -1); ig = gtf_t[tg[ys, xs]].long()
                bp = torch.stack([rp[ys, xs, 0], rp[ys, xs, 1], 1 - rp[ys, xs, 0] - rp[ys, xs, 1]], -1); ip = pf_t[tp[ys, xs]].long()
                for h in range(1, 31):
                    j = i + h
                    if j >= T or j not in ps_: continue
                    fg = (bg[..., None] * (gs_[j][ig] - gs_[i][ig])).sum(1); fp = (bp[..., None] * (ps_[j][ip] - ps_[i][ip])).sum(1)
                    epe = (fg - fp).norm(dim=-1); H_[h].append(epe.mean().item())
                    for k, n in enumerate(RNAMES):
                        s = lab == k
                        if s.sum() >= 20: HR[n][h].append(epe[s].mean().item())
        r["ssme_h"] = {h: (float(np.mean(v)) if v else None) for h, v in H_.items()}
        r["region_ssme_h"] = {n: {h: (float(np.mean(v)) if v else None) for h, v in d.items()} for n, d in HR.items()}
        res["windows"].append(r)
        print(cap[-9:], "window wrapped %d/%d" % (len(okidx), T), "SSME h=1 %.3f h=10 %.3f h=30 %.3f" % tuple((r["ssme_h"][h] or float("nan")) for h in (1, 10, 30)),
              "chamfer gt2pred %.3f mm" % np.mean([c["gt2pred_mean"] for c in r["chamfer"]]), flush=True)
    json.dump(res, open(Path(__file__).parent / f"ssme{SUF}_{cap}.json", "w"))
