#!/usr/bin/env python3
"""Batch driver: runs the SSME/CD benchmark on extra Multiface expressions (plan.json), stage by stage, with per-pair state + manifest.
Stages: fetch -> (convert || sapiens) -> triangulate -> delete raw PNGs -> prop (RAFT+CoTracker3) -> AllTracker L=2 -> wraps (AT + production on the plan frames) -> eval.
Idempotent: every stage is detected from files on disk, so the driver can be restarted. Only writes to /scratch/niwri/multiface{,_x,_ava_x,_run_x}."""
import sys, os, json, time, subprocess, shutil, datetime, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
LIVE_MAX = int(os.environ.get("LIVE_MAX", "10")); FETCH_MAX = 3; POLL = 45; MAXTRY = 3
SB = X / "sb"; STATE = X / "state"; LOGS = X / "logs"; L2 = RUN / "alltracker_l2"; PY = "/home/niwri/envs/faceview_venv/bin/python"
def sh(cmd): return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True).stdout.strip()
def squeue(): return set(sh("squeue -u niwri -h -o %i").split())
def alive(jid, q): return bool(jid) and any(x == jid or x.startswith(jid + "_") for x in q)
def sbatch(args): out = sh(f"sbatch --parsable {args}").split(";")[0]; return out if out.isdigit() else None
def log(*a): print(datetime.datetime.now().strftime("%m-%d %H:%M:%S"), *a, flush=True)
def load(tid): p = STATE / f"{tid}.json"; return json.load(open(p)) if p.exists() else {"stage": "new", "jobs": {}, "tries": {}}
def save(tid, s):
    p = STATE / f"{tid}.json"; tmp = p.with_suffix(".tmp"); json.dump(s, open(tmp, "w"), indent=1); os.replace(tmp, p)
tasks_ = tasks(); fetch_procs = {}
def nframes(t):
    m = X / "state" / f"fetched_{t['id']}.ok"
    return int(m.read_text()) if m.is_file() else t["frames"]
def fetched(t):
    if (X / "state" / f"fetched_{t['id']}.ok").is_file(): return True
    sd = subject_dir(t["entity"]); ex = t["expression"]
    if len(list((sd / "tracked_mesh" / ex).glob("[0-9]*.obj"))) < nframes(t): return False
    return all(len(list((sd / "images" / ex / c).glob("*.png"))) >= nframes(t) for c in t["images"])
def converted(t): return (DST / t["capture"] / "multiface_meta.json").is_file()
def sapiens_done(t): return (X / "sapiens" / f"{t['capture']}.npz").is_file()
def tri_done(t): return len(list((DST / t["capture"] / "decoder" / "keypoints_3d").glob("*.npy"))) >= nframes(t)
def raw_gone(t): return not (subject_dir(t["entity"]) / "images" / t["expression"]).exists()
def prop_done(t):
    c = t["capture"]; nfj = RUN / "landmarks" / c / "neutral_frame.json"
    if not nfj.is_file() or not (RUN / "landmarks" / c / "landmarks.jsonl").is_file(): return False
    nf = json.load(open(nfj))["frame_id"]; return (RUN / "output" / c / nf / "wrapped_mesh.obj").is_file()
def at_done(t): return (L2 / "landmarks" / t["capture"] / "landmarks.jsonl").is_file()
def plan_frames(t):
    c = t["capture"]; nf = json.load(open(L2 / "landmarks" / c / "neutral_frame.json"))["frame_id"]; fr = []
    for l in open(L2 / "landmarks" / c / "landmarks.jsonl"):
        i = l.find('"frame_id":"'); f = l[i + 12:i + 18]
        if f not in fr: fr.append(f)
    return nf, [f for f in fr if f != nf]
def wrap_missing(t):
    c = t["capture"]; nf, fr = plan_frames(t); a = [f for f in fr if not (L2 / "output" / c / f / "wrapped_mesh.obj").is_file()]; p = [f for f in fr if not (RUN / "output" / c / f / "wrapped_mesh.obj").is_file()]; return a, p
def eval_done(t): return (X / "state" / f"eval_{t['capture']}.done").is_file()
def link_neutral(t):
    c = t["capture"]; nf, _ = plan_frames(t); d = L2 / "output" / c; d.mkdir(parents=True, exist_ok=True)
    for src, nm in ((RUN / "output" / c / nf, nf), (RUN / "output" / c / "dynamic_transform_params.npz", "dynamic_transform_params.npz")):
        if not (d / nm).exists() and not (d / nm).is_symlink(): os.symlink(src, d / nm)
def write_tasks(name, cap, frames): p = X / "tasks" / f"{name}_{cap}.tsv"; p.parent.mkdir(exist_ok=True); p.write_text("".join(f"{cap} {f}\n" for f in frames)); return p
def label(c):
    p = RUN / "label_tracker.json"; d = json.load(open(p)); 
    if c not in d["Ava256"]: d["Ava256"][c] = "unlabeled"; json.dump(d, open(p, "w"), indent=1)
def step(t, s, q, nfetch_running, live):
    tid, c = t["id"], t["capture"]; J = s["jobs"]; T = s["tries"]
    def run(stage, cmd_fn, ok_fn, key=None):
        key = key or stage; jid = J.get(key)
        if alive(jid, q): return "wait"
        if ok_fn(): J.pop(key, None); s.get("grace", {}).pop(key, None); return "ok"
        if jid and T.get(key, 0) >= MAXTRY: s["failed"] = stage; log(tid, "FAILED at", stage); return "failed"
        if jid:
            g = s.setdefault("grace", {})
            if key not in g: g[key] = time.time(); return "wait"          # NFS may lag behind the finished job: look again before retrying
            if time.time() - g[key] < 150: return "wait"
            g.pop(key); T[key] = T.get(key, 0) + 1; log(tid, stage, "job", jid, "ended without result, retry", T[key])
        nj = cmd_fn(); 
        if nj: J[key] = nj; T.setdefault(key, 0); log(tid, "submitted", stage, nj)
        return "wait"
    if s["stage"].startswith("FAILED") or s["stage"] == "done": return
    s.pop("failed", None)
    if not s.get("raw_deleted") and not fetched(t):
        if tid in fetch_procs and fetch_procs[tid].poll() is None: s["stage"] = "fetching"; return
        if tid in fetch_procs and fetch_procs[tid].poll() not in (None, 0):
            T["fetch"] = T.get("fetch", 0) + 1; del fetch_procs[tid]
            if T["fetch"] >= MAXTRY: s["stage"] = "FAILED:fetch"; return
        if tid in sh("ps -eo args | grep 'mfx/fetch.py' | grep -v grep"): s["stage"] = "fetching"; return
        if live < LIVE_MAX and nfetch_running < FETCH_MAX:
            fetch_procs[tid] = subprocess.Popen([PY, "-I", str(X / "mfx" / "fetch.py"), tid], stdout=open(LOGS / f"fetch_{tid}.log", "a"), stderr=subprocess.STDOUT); s["stage"] = "fetching"; log(tid, "fetch started", t["expression"], "%.1f GB" % t["gb"])
        else: s["stage"] = "queued"
        return
    if not s.get("raw_deleted"):
        r1 = run("convert", lambda: sbatch(f"--job-name=cv_{tid} {SB}/convert.sbatch {tid}"), lambda: converted(t))
        r2 = run("sapiens", lambda: sbatch(f"--job-name=sp_{tid} {SB}/sapiens.sbatch {c}") if converted(t) else None, lambda: sapiens_done(t))   # needs frame_list.csv from convert
        s["stage"] = f"convert:{r1} sapiens:{r2}"
        if r1 == "ok" and r2 == "ok":
            sd = subject_dir(t["entity"]); shutil.rmtree(sd / "images" / t["expression"], ignore_errors=True); log(tid, "raw PNG videos deleted"); s["stage"] = "raw_deleted"; s["raw_deleted"] = True
        return
    r = run("tri", lambda: sbatch(f"--job-name=tr_{tid} {SB}/tri.sbatch {c}"), lambda: tri_done(t))
    if r != "ok": s["stage"] = "tri:" + r; return
    label(c)
    r = run("prop", lambda: sbatch(f"--job-name=pr_{tid} --chdir={RUN} {RUN}/prop.sbatch {c} --frame-stride 1"), lambda: prop_done(t))
    if r != "ok": s["stage"] = "prop:" + r; return
    (L2 / "logs").mkdir(parents=True, exist_ok=True)
    r = run("at", lambda: sbatch(f"--export=ALL,MF_PLAN=adaptive,MF_AT_RUN={L2} --output={L2}/logs/%x_%j.log --job-name=at_{tid} {RUN}/alltracker/at_worker.sbatch {c}"), lambda: at_done(t))
    if r != "ok": s["stage"] = "at:" + r; return
    link_neutral(t); a, p = wrap_missing(t)
    ra = run("wrap_at", lambda: sbatch(f"--export=ALL,MF_AT_RUN={L2},CHUNK=6,TASKS={write_tasks('at', c, a)} --job-name=aw_{tid} --output={L2}/logs/wrap_%x_%A_%a.log --array=0-{(len(wrap_missing(t)[0]) + 5) // 6 - 1} {RUN}/alltracker/wrap_at.sbatch") if a else None, lambda: not wrap_missing(t)[0], "wrap_at")
    rp = run("wrap_prod", lambda: sbatch(f"--export=ALL,CHUNK=6,TASKS={write_tasks('prod', c, p)} --job-name=pw_{tid} --output={RUN}/logs/wrap_%x_%A_%a.log --array=0-{(len(wrap_missing(t)[1]) + 5) // 6 - 1} {RUN}/wrap_mf.sbatch") if p else None, lambda: not wrap_missing(t)[1], "wrap_prod")
    if not (ra == "ok" and rp == "ok"): s["stage"] = f"wraps:at {ra} prod {rp}"; return
    r = run("eval", lambda: sbatch(f"--job-name=ev_{tid} {SB}/eval.sbatch {c}"), lambda: eval_done(t))
    if r != "ok": s["stage"] = "eval:" + r; return
    s["stage"] = "done"; log(tid, "DONE", t["expression"])
def manifest(states):
    rows = []
    for t in tasks_:
        s = states[t["id"]]; rows.append(dict(subject=t["entity"], expression=t["expression"], capture=t["capture"], round=t["round"], frames=t["frames"], download_gb=t["gb"], stage=s["stage"]))
    m = json.load(open(SRC / "manifest.json")); m["extra_expressions"] = dict(updated=str(datetime.datetime.now())[:16], planned=len(rows), done=sum(r["stage"] == "done" for r in rows), failed=sum(r["stage"].startswith("FAILED") for r in rows), pairs=rows)
    json.dump(m, open(SRC / "manifest.json", "w"), indent=1)
if __name__ == "__main__":
    (X / "tasks").mkdir(exist_ok=True); log("driver start", len(tasks_), "pairs; LIVE_MAX", LIVE_MAX)
    while True:
        q = squeue(); states = {t["id"]: load(t["id"]) for t in tasks_}
        nfr = sum(1 for p in fetch_procs.values() if p.poll() is None)
        live = sum(1 for t in tasks_ if states[t["id"]]["stage"] not in ("new", "queued", "done") and not states[t["id"]]["stage"].startswith("FAILED"))
        for t in tasks_:
            s = states[t["id"]]; before = s["stage"]
            try: step(t, s, q, nfr, live)
            except Exception as e: log(t["id"], "driver error", repr(e)[:200])
            if s.get("failed"): s["stage"] = "FAILED:" + s["failed"]
            if before in ("new", "queued") and s["stage"] not in ("new", "queued"): live += 1
            if s["stage"] == "done" and before != "done": live -= 1
            nfr = sum(1 for p in fetch_procs.values() if p.poll() is None); save(t["id"], s)
        manifest(states)
        if all(states[t["id"]]["stage"] in ("done",) or states[t["id"]]["stage"].startswith("FAILED") for t in tasks_): log("all finished"); break
        if os.path.exists(X / "STOP"): log("STOP file found, exiting"); break
        time.sleep(POLL)
