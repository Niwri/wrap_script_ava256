#!/usr/bin/env python
"""AllTracker adaptive (L=3) point propagation of Ava-256 captures, with the 27 extra skin rows (181-202 eye area, 203-207 chin) on top of the production rows.
A worker (one 3 h Slurm job) walks queue.txt and does as much work as its time budget allows; every step is cached on disk so the next worker resumes.
  per capture:  prep (rows, seeds, cameras, full segments) -> flow pass on the front camera -> adaptive frame plan (L=3 px, stride-10 frames always tracked)
                -> AllTracker per camera group (2 cameras / group, track.py unchanged) -> merge + triangulate into OUT3 pack (build_pack_x.py)
usage: l3_worker.py [--budget-min 170] [--only CAP]            never writes to a production root"""
import os, sys, json, time, shutil, subprocess, argparse, traceback
W = "/scratch/niwri/alltracker_prod/wrapexp"; R3 = "/scratch/niwri/alltracker_prod/L3"; OUT3 = "/scratch/niwri/landmarks_ava-256_alltracker_L3"
PY = "/home/niwri/envs/faceview_venv/bin/python"; L_PX = 2.0; GROUP = 2
sys.path.insert(0, W); sys.path.insert(1, W + "/adapt")
from common import *          # isolated code copy with the 27 extra-skin rows, env flags
import numpy as np, cv2
from sampler import select
ap = argparse.ArgumentParser(); ap.add_argument("--budget-min", type=float, default=170); ap.add_argument("--only"); ap.add_argument("--prep-only", action="store_true"); a = ap.parse_args()
import torch
if not torch.cuda.is_available():
    print(time.strftime("%H:%M:%S"), "NO CUDA on", os.uname().nodename, "- exiting without touching any capture", flush=True); sys.exit(3)
T0 = time.time(); BUDGET = a.budget_min * 60; JOB = os.environ.get("SLURM_JOB_ID", "local"); R3p = Path(R3)
def left(): return BUDGET - (time.time() - T0)
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def status(cap, **kw):
    f = R3p / "status" / f"{cap}.json"; d = json.load(open(f)) if f.exists() else {"capture": cap}; d.update(kw, job=JOB, updated=time.strftime("%F %T")); json.dump(d, open(f, "w"), indent=1)
def get_status(cap):
    f = R3p / "status" / f"{cap}.json"; return json.load(open(f)) if f.exists() else {}
def lock(cap):
    d = R3p / "locks" / cap
    try: os.mkdir(d); open(d / "job", "w").write(JOB); return True
    except FileExistsError:
        other = open(d / "job").read().strip() if (d / "job").exists() else ""
        alive = other and subprocess.run(["squeue", "-h", "-j", other], capture_output=True, text=True).stdout.strip()
        if other == JOB or not alive: open(d / "job", "w").write(JOB); return True
        return False
def unlock(cap): shutil.rmtree(R3p / "locks" / cap, ignore_errors=True)

def zips(cap): return sorted(str(p) for p in (DATA / cap / "decoder" / "image").glob("*.zip"))
def clean_zips(cap):
    f = R3p / "work" / cap / "zips_pre.json"; pre = set(json.load(open(f)))
    for z in zips(cap):
        if z not in pre: os.remove(z)

def prep(cap):
    d = R3p / "work" / cap; d.mkdir(parents=True, exist_ok=True); (DATA / cap / "decoder" / "image").mkdir(parents=True, exist_ok=True)
    if not (d / "zips_pre.json").exists(): json.dump(zips(cap), open(d / "zips_pre.json", "w"))
    actor = mesh_utils.resolve_capture_dir(DATA, cap); nfid = json.load(open(LM / cap / "neutral_frame.json"))["frame_id"]
    pts = sorted([p for p in landmark_store.LandmarkStore(LM, cap).frame_points(nfid) if str(p.get("method", "")).startswith(("cotracker", "raft"))], key=lambda p: p["index"])
    idx = [int(p["index"]) for p in pts]; xyz0 = [[p[k] for k in "xyz"] for p in pts]; assign = [list(p["cameras_attempted"]) for p in pts]; groups = [rn.group_for_index(i) for i in idx]
    pool = sorted({c for x in assign for c in x})
    new_idx = extra_skin_landmarks.indices(); assert new_idx == list(range(181, 208)), new_idx
    pot = json.load(open(mesh_utils.build_live_extended_pot(mesh_utils.SCRIPT_DIR / "neutral_correspondence_without_eyes_POT.json", mesh_utils.SCRIPT_DIR / "neutral.obj"))); assert len(pot) == 208
    V, F = render_wrapped_landmarks.load_wrapped_mesh_world(OUT, cap, nfid)
    xyz_new = [mesh_utils.pot_row_world_xyz(V, F, pot[i]) for i in new_idx]
    params = {c: camera_utils.load_camera(actor, c) for c in pool}
    asg = camera_selection.select_cameras_for_landmarks(new_idx, {i: pot[i] for i in new_idx}, V, F, pool, params)
    few = [i for i in new_idx if len(asg.get(i, [])) < 2]
    idx += new_idx; xyz0 += [list(map(float, x)) for x in xyz_new]; assign += [list(asg.get(i, [])) for i in new_idx]; groups += [rn.group_for_index(i) for i in new_idx]
    cams = sorted({c for x in assign for c in x}); xyz0 = np.array(xyz0)
    segs_all = rn.read_segments(actor); segs_all = {s: list(segs_all[s]) for s in sorted(segs_all, key=lambda s: -len(segs_all[s]))}
    # ---- adaptive plan: optical flow on the front camera (128x128 face crop), stride-10 frames always tracked, extra frame when accumulated flow >= L px
    cam = point_overlay.front_camera_id(cap, ava256_data_root=DATA, ava256_output_root=OUT, ava256_landmark_root=LM); K, Rt = camera_utils.load_camera(actor, cam)
    p0 = camera_utils.project_points(xyz0, K, Rt)[:, :2]; c = np.median(p0, 0); sz = max(250., float(np.ptp(p0, 0).max()) * 1.4)
    FL = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    def crop(im):
        x0, y0 = int(c[0] - sz / 2), int(c[1] - sz / 2); pad = cv2.copyMakeBorder(im, int(sz), int(sz), int(sz), int(sz), cv2.BORDER_CONSTANT)
        return cv2.cvtColor(cv2.resize(pad[y0 + int(sz):y0 + int(2 * sz), x0 + int(sz):x0 + int(2 * sz)], (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    t1 = time.time(); plan = {}; MAG = {}; total = 0
    for seg, fr in segs_all.items():
        g = []
        for f in fr:
            try: g.append(crop(camera_utils.load_image(actor, cam, f)))
            except Exception: g.append(None)
        m = np.zeros(len(fr), np.float32)
        for i in range(1, len(fr)):
            if g[i] is not None and g[i - 1] is not None: m[i] = np.linalg.norm(cv2.calcOpticalFlowFarneback(g[i - 1], g[i], None, **FL), axis=2).mean() * (sz / 128.)
        MAG[seg] = m; plan[seg] = [fr[i] for i in select(m, L_PX)]; total += len(fr)
    tflow = time.time() - t1; ntr = sum(len(v) for v in plan.values())
    np.savez(d / "mag.npz", **MAG); json.dump(plan, open(d / "plan.json", "w"))
    meta = dict(capture=cap, neutral=nfid, cams=cams, groups=groups, assign=assign, segments=plan, frames=[f for v in plan.values() for f in v])
    np.savez(d / "prep.npz", idx=np.array(idx), xyz0=xyz0); json.dump(meta, open(d / "meta.json", "w"))
    for k in range(0, len(cams), GROUP):                      # camera groups: one track.py call each
        gd = d / f"g{k // GROUP:02d}" / cap; gd.mkdir(parents=True, exist_ok=True); shutil.copy(d / "prep.npz", gd / "prep.npz")
        json.dump(dict(meta, cams=cams[k:k + GROUP]), open(gd / "meta.json", "w"))
    info = dict(rows=len(idx), cams=len(cams), groups=(len(cams) + GROUP - 1) // GROUP, frames_total=total, frames_tracked=ntr, frac=ntr / total, flow_s=tflow, front_cam=cam, new_rows_lt2_cams=few)
    status(cap, state="prepped", **info); log(cap, "prepped", info)

def track_groups(cap):
    d = R3p / "work" / cap; est = 0.0
    for gd in sorted(d.glob("g[0-9][0-9]")):
        if (gd / cap / "tracks_alltracker.npz").exists(): continue
        if left() < max(est * 1.25, 12 * 60): return "out_of_time"
        env = dict(os.environ, TRACK_DATA=str(gd), OMP_NUM_THREADS="2", PATH="/cvmfs/soft.computecanada.ca/gentoo/2020/usr/bin:" + os.environ["PATH"])
        t = time.time(); log(cap, gd.name, "tracking", json.load(open(gd / cap / "meta.json"))["cams"])
        try: r = subprocess.run([PY, "track.py", cap, "alltracker"], cwd="/scratch/niwri/tracker_eval", env=env, timeout=max(left() - 60, 60), stdout=open(gd / "track.log", "a"), stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired: log(cap, gd.name, "timeout"); (gd / cap / "tracks_alltracker.npz").unlink(missing_ok=True); return "out_of_time"
        clean_zips(cap)
        if r.returncode != 0 or not (gd / cap / "tracks_alltracker.npz").exists():
            n = get_status(cap).get("group_failures", 0) + 1; status(cap, group_failures=n, last_failed_group=gd.name)
            log(cap, gd.name, "FAILED, failure", n); return "failed" if n >= 3 else "retry"
        est = max(est, time.time() - t); status(cap, track_s=get_status(cap).get("track_s", 0) + time.time() - t)
    return "ok"

def finalize(cap):
    d = R3p / "work" / cap; fin = d / "final" / cap; fin.mkdir(parents=True, exist_ok=True); meta = json.load(open(d / "meta.json")); out = {}
    for gd in sorted(d.glob("g[0-9][0-9]")):
        z = np.load(gd / cap / "tracks_alltracker.npz")
        for k in z.files: out[k] = z[k]
    np.savez_compressed(fin / "tracks_alltracker.npz", **out); shutil.copy(d / "meta.json", fin / "meta.json"); shutil.copy(d / "prep.npz", fin / "prep.npz")
    env = dict(os.environ, TRACK_DATA=str(d / "final"))
    r = subprocess.run([PY, W + "/build_pack_x.py", cap, "alltracker", OUT3, "--compare-pack"], cwd=W, env=env, capture_output=True, text=True)
    log(cap, "pack:", r.stdout.strip().splitlines()[-2:] if r.stdout else r.stderr[-300:])
    if r.returncode != 0: status(cap, state="failed_pack", err=r.stderr[-500:]); return False
    status(cap, state="done", pack_log=r.stdout.strip().splitlines()[-2:]); return True

def work(cap):
    st = get_status(cap).get("state")
    if st in ("done", "failed_prep", "failed_track", "failed_pack"): return
    if not lock(cap): return
    try:
        if st is None or st == "started" or not (R3p / "work" / cap / "meta.json").exists():
            if left() < 20 * 60: return
            status(cap, state="started", t_start=time.strftime("%F %T")); t = time.time()
            try: prep(cap)
            except Exception: traceback.print_exc(); status(cap, state="failed_prep", err=traceback.format_exc()[-600:]); clean_zips(cap); return
            status(cap, prep_s=time.time() - t); clean_zips(cap)
        if a.prep_only: return
        for _ in range(3):
            r = track_groups(cap)
            if r != "retry": break
        if r == "failed": status(cap, state="failed_track"); return
        if r == "out_of_time": status(cap, state="tracking"); return
        if r == "retry": return
        t = time.time(); ok = finalize(cap)
        if ok: status(cap, pack_s=time.time() - t, total_wall_note="see track_s/prep_s")
    finally: unlock(cap)

caps = [l.strip() for l in open(R3p / "queue.txt") if l.strip()]
if a.only: caps = [a.only]
log(f"worker job {JOB}: budget {a.budget_min} min, {len(caps)} captures in queue")
for cap in caps:
    if (R3p / "STOP").exists(): log("STOP file"); break
    if left() < 20 * 60: log("budget used up"); break
    if os.popen("df -BG --output=avail /scratch/niwri | tail -1 | tr -dc 0-9").read() and int(os.popen("df -BG --output=avail /scratch/niwri | tail -1 | tr -dc 0-9").read()) < 8: log("disk low, stopping"); break
    work(cap)
nd = sum(1 for c in caps if get_status(c).get("state") == "done"); log(f"worker finished: {nd}/{len(caps)} done, {left()/60:.0f} min left")
