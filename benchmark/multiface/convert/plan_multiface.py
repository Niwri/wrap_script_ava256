#!/usr/bin/env python3
"""Plan + (optionally) download a diverse ~48 GB Multiface subset into /scratch/niwri/multiface/<entity>/m--...--GHS/ (official layout).
  python plan_multiface.py plan      # fetch indexes, metadata.tar + neutral meshes (small), choose sequences/cameras, write plan.json + print sizes
  python plan_multiface.py download  # download + md5-check + extract + delete the archives listed in plan.json (resumable)
Per subject: neutral mesh (E001), one sentence (SEN, per-camera images), one expression (E0xx, per-camera images), K cameras spread over the frontal hemisphere."""
import sys, os, re, json, subprocess, hashlib, urllib.request, tarfile, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path("/scratch/niwri/multiface"); B = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/MugsyDataRelease/v0.0/identities/"
SUBJ = ["6795937","002643814","002539136","7889059","002757580","2183941","5372021","8870559","6674443","002914589"]   # the 10 v1 (~40 camera) subjects
BUDGET = float(os.environ.get("BUDGET_GB", 47.5)) * 1e9
K_SEN, K_EXP = int(os.environ.get("K_SEN", 8)), int(os.environ.get("K_EXP", 4))
EXP_PREF = ["E009_Smile_Mouth_Open","E017_Jaw_Open_Mouth_Corners_Down_Nose_Wrinkled","E026_Oooo","E029_Show_All_Teeth","E012_Jaw_Open_Huge_Smile","E031_Jaw_Open_Lips_Together","E019_Frown","E028_Scream_Eyebrows_Up","E018_Raise_Cheeks","E010_Smile_Stretched","E014_Open_Mouth_Stretch_Nose_Wrinkled","E005_Eyes_Wide_Open"]
def get(u, t=60):
    for a in range(4):
        try: return urllib.request.urlopen(u, timeout=t).read()
        except Exception as e:
            if a == 3: raise
def head(u):
    r = urllib.request.Request(u, method="HEAD"); return int(urllib.request.urlopen(r, timeout=60).headers["Content-Length"])
def names(s):
    p = ROOT / "tools" / f"index_{s}.html"
    if not p.exists(): p.write_bytes(get(f"{B}{s}/index.html", 120))
    return sorted(set(re.findall(r'identities/%s/([^"]+\.tar)"' % s, p.read_text())))
def krt(path):
    L = [l.split() for l in open(path)]; i = 0; cams = {}
    while i < len(L):
        if len(L[i]) == 1:
            cid = L[i][0]; K = np.array(L[i+1:i+4], float); Rt = np.array(L[i+5:i+8], float); cams[cid] = (K, Rt); i += 9
        else: i += 1
    return cams
def faceinfo(obj):
    V, F = [], []
    for l in open(obj):
        if l.startswith("v "): V.append(l.split()[1:4])
        elif l.startswith("f "): F.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    V = np.array(V, float); F = np.array(F)
    n = np.cross(V[F[:,1]] - V[F[:,0]], V[F[:,2]] - V[F[:,0]]); n = n.sum(0); return V.mean(0), n / np.linalg.norm(n)
def pick_cams(cams, avail, k, c0, n0):
    cand = []
    for c in avail:
        if c not in cams: continue
        R, t = cams[c][1][:, :3], cams[c][1][:, 3]; C = -R.T @ t
        d = C - c0; ang = np.degrees(np.arccos(np.clip(d @ n0 / np.linalg.norm(d), -1, 1))); cand.append((c, C, ang))
    cand = [x for x in cand if x[2] <= 75] or cand
    cand.sort(key=lambda x: x[2]); sel = [cand[0]]
    while len(sel) < min(k, len(cand)):
        best = max((x for x in cand if x not in sel), key=lambda x: min(np.linalg.norm(x[1] - s[1]) for s in sel)); sel.append(best)
    return [(c, round(a, 1)) for c, _, a in sel]
def plan():
    out = {}; sizes_cache = {}
    ex = ThreadPoolExecutor(16)
    for si, s in enumerate(SUBJ):
        nm = names(s); d = ROOT / s; d.mkdir(parents=True, exist_ok=True)
        for f in ("metadata.tar", "tracked_mesh--E001_Neutral_Eyes_Open.tar"):
            if f in nm and not any(d.glob("m--*--GHS/tracked_mesh/E001_Neutral_Eyes_Open/*.obj")) or (f == "metadata.tar" and not list(d.glob("m--*--GHS/KRT"))):
                (d / f).write_bytes(get(B + f"{s}/{f}", 600)); tarfile.open(d / f).extractall(d); (d / f).unlink()
        sd = next(d.glob("m--*--GHS")); cams = krt(sd / "KRT")
        obj = sorted((sd / "tracked_mesh" / "E001_Neutral_Eyes_Open").glob("*.obj"))[0]; c0, n0 = faceinfo(obj)
        percam = {}  # sequence -> list of cams that have an image archive
        for x in nm:
            m = re.match(r"images--(.+)_cam(\d+)\.tar$", x)
            if m: percam.setdefault(m.group(1), []).append(m.group(2))
        meshes = {x[len("tracked_mesh--"):-4] for x in nm if x.startswith("tracked_mesh--")}
        sens = sorted(q for q in percam if q.startswith("SEN_") and q in meshes and len(percam[q]) >= K_SEN)
        exps = [q for q in EXP_PREF if q in percam and q in meshes and len(percam[q]) >= K_EXP] or sorted(q for q in percam if q.startswith("E0") and q in meshes and len(percam[q]) >= K_EXP)
        if not sens or not exps: print("skip", s, len(sens), len(exps)); continue
        sen = sens[(si * 7) % len(sens)]; exp = [q for q in exps][(si * 5) % len(exps)] if exps[0] != EXP_PREF[0] else exps[si % len(exps)]
        arch = ["metadata.tar"] if False else []
        item = {"entity": s, "dir": sd.name, "sequences": {}, "archives": []}
        for q, k in ((sen, K_SEN), (exp, K_EXP)):
            cs = pick_cams(cams, percam[q], k, c0, n0); item["sequences"][q] = cs
            item["archives"] += [f"tracked_mesh--{q}.tar"] + [f"images--{q}_cam{c}.tar" for c, _ in cs]
        out[s] = item
    allarch = [(s, a) for s, it in out.items() for a in it["archives"]]
    sz = list(ex.map(lambda sa: head(f"{B}{sa[0]}/{sa[1]}"), allarch))
    for (s, a), z in zip(allarch, sz): sizes_cache[f"{s}/{a}"] = z
    tot = sum(sz); print(f"planned {len(allarch)} archives, {tot/1e9:.1f} GB (budget {BUDGET/1e9:.1f})")
    # drop cameras (last chosen first, round-robin over subjects) until within budget
    while tot > BUDGET:
        for s, it in out.items():
            for q in list(it["sequences"])[::-1]:
                if len(it["sequences"][q]) > 5:
                    c, _ = it["sequences"][q].pop(); a = f"images--{q}_cam{c}.tar"; it["archives"].remove(a); tot -= sizes_cache[f"{s}/{a}"]
                    if tot <= BUDGET: break
            if tot <= BUDGET: break
        else:
            if tot > BUDGET: print("cannot fit"); break
    for s, it in out.items(): print(s, {q: [c for c, _ in v] for q, v in it["sequences"].items()})
    print(f"final {tot/1e9:.1f} GB"); json.dump({"sizes": sizes_cache, "plan": out, "total": tot}, open(ROOT / "plan.json", "w"), indent=1)
def download():
    P = json.load(open(ROOT / "plan.json")); jobs = [(s, a) for s, it in P["plan"].items() for a in it["archives"]]
    def one(sa):
        s, a = sa; d = ROOT / s; mark = d / f".done.{a}"
        if mark.exists(): return a, "skip"
        tmp = d / (a + ".part")
        if "md5" not in P: P["md5"] = {}
        if s not in P["md5"]:
            P["md5"][s] = {l.split()[1]: l.split()[0] for l in get(f"{B}{s}/CHECKSUM").decode().splitlines() if len(l.split()) == 2}
        subprocess.run(["curl", "-s", "-f", "-C", "-", "--retry", "5", "-o", str(tmp), f"{B}{s}/{a}"], check=True)
        h = hashlib.md5()
        with open(tmp, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""): h.update(blk)
        if h.hexdigest() != P["md5"][s].get(a): tmp.unlink(); return a, "MD5 MISMATCH"
        with tarfile.open(tmp) as t: t.extractall(d, filter="data")
        tmp.unlink(); mark.touch(); return a, "ok"
    with ThreadPoolExecutor(4) as ex:
        for i, (a, r) in enumerate(ex.map(one, jobs), 1): print(f"[{i}/{len(jobs)}] {a} {r}", flush=True)
if __name__ == "__main__": {"plan": plan, "download": download}[sys.argv[1]]()
