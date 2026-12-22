#!/usr/bin/env python3
"""Aggregate the extra-expression Multiface benchmark (captures with id suffix NNNN>0000 in multiface_run_x).  Writes results.json + results.md next to plan.json.
SSME = mean over h=1..30 of per-window SSME (windows ≥12 consecutive plan frames); CD = Chamfer vs Multiface GT mesh. 'AT' = AllTracker L=2 plan + wrap, 'prod' = RAFT+CoTracker3 wraps on the same plan frames."""
import sys, os, json, glob, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
E = RUN / "eval"; REG = ("eyes", "nose", "mouth", "ears")
def ssme(f, region=None):
    v = []; wt = []
    for w in json.load(open(f))["windows"]:
        d = w["ssme_h"] if region is None else (w.get("region_ssme_h") or {}).get(region)
        if d: v.append(np.mean([d[str(h)] for h in range(1, 31) if d.get(str(h)) is not None])); wt.append(w["wrapped"])
    return v, wt
def cd_face(f):
    a = []; b = []
    for w in json.load(open(f))["windows"]:
        for c in w["chamfer"]: a.append(c["gt2pred_mean"]); b.append(c["pred2gt_mean"])
    return a, b
def cd_reg(f, reg):
    d = json.load(open(f))["regions"]["ff"].get(reg); return (d["gt2pred"], d["frames"]) if d else None
rows = []; man = json.load(open(SRC / "manifest.json"))
for t in tasks():
    c = t["capture"]; fa, fp = E / f"ssme_l2_ff_{c}.json", E / f"ssme_onl2_ff_{c}.json"
    if not (fa.is_file() and fp.is_file() and (E / f"cdreg_l2_ff_{c}.json").is_file() and (E / f"cdreg_onl2_ff_{c}.json").is_file() and (E / f"ssme_l2_{c}.json").is_file() and (E / f"ssme_onl2_{c}.json").is_file()): continue
    r = dict(subject=t["entity"], expression=t["expression"], capture=c, windows=len(ssme(E / f"ssme_l2_{c}.json")[0]))
    if not r["windows"]: r["note"] = "no ≥12-frame window"; rows.append(r); continue
    for nm, pre in (("at", "l2"), ("prod", "onl2")):
        v, w = ssme(E / f"ssme_{pre}_{c}.json"); r[f"ssme_{nm}"] = float(np.mean(v)); r[f"w_{nm}"] = float(sum(w))
        for reg in REG: vv, ww = ssme(E / f"ssme_{pre}_ff_{c}.json", reg); r[f"ssme_{nm}_{reg}"] = float(np.mean(vv)) if vv else None
        a, b = cd_face(E / f"ssme_{pre}_{c}.json"); r[f"cd_{nm}"] = float(np.mean(a)); r[f"cd_{nm}_p2g"] = float(np.mean(b))
        for reg in REG: x = cd_reg(E / f"cdreg_{pre}_ff_{c}.json", reg); r[f"cd_{nm}_{reg}"] = x[0] if x else None
    rows.append(r)
ok = [r for r in rows if "ssme_at" in r]
def mean(k, rs): v = [r[k] for r in rs if r.get(k) is not None]; return float(np.mean(v)) if v else float("nan")
out = dict(n_pairs_done=len(ok), n_planned=len(tasks()), rows=rows, overall={k: mean(k, ok) for k in ok[0] if k.startswith(("ssme_", "cd_"))} if ok else {})
by = collections.defaultdict(list)
for r in ok: by[r["subject"]].append(r)
out["by_subject"] = {s: dict(n=len(v), **{k: mean(k, v) for k in ("ssme_at", "ssme_prod", "cd_at", "cd_prod")}) for s, v in sorted(by.items())}
json.dump(out, open(X / "results.json", "w"), indent=1)
L = [f"# Multiface extra-expression benchmark — {len(ok)}/{len(tasks())} (subject, expression) pairs scored", "", "SSME (px, mean over h=1..30, per window, then per pair) and Chamfer GT→pred (mm). AT = AllTracker L=2 + wrap, prod = RAFT+CoTracker3 wrap, same plan frames.", "",
     "| | SSME AT | SSME prod | CD AT | CD prod |", "|---|---|---|---|---|"]
if ok: L.append("| **all pairs (mean of pairs)** | %.3f | %.3f | %.3f | %.3f |" % tuple(out["overall"][k] for k in ("ssme_at", "ssme_prod", "cd_at", "cd_prod")))
L += ["| subject (n) | | | | |"] + ["| %s (%d) | %.3f | %.3f | %.3f | %.3f |" % (s, v["n"], v["ssme_at"], v["ssme_prod"], v["cd_at"], v["cd_prod"]) for s, v in out["by_subject"].items()]
if ok:
    L += ["", "| region | SSME AT | SSME prod | CD AT | CD prod |", "|---|---|---|---|---|"] + ["| %s | %.2f | %.2f | %.2f | %.2f |" % (g, mean(f"ssme_at_{g}", ok), mean(f"ssme_prod_{g}", ok), mean(f"cd_at_{g}", ok), mean(f"cd_prod_{g}", ok)) for g in REG]
    L += ["", "AT better than prod on SSME in %d/%d pairs, on CD in %d/%d pairs." % (sum(r["ssme_at"] < r["ssme_prod"] for r in ok), len(ok), sum(r["cd_at"] < r["cd_prod"] for r in ok), len(ok))]
L += ["", "| subject | expression | windows | SSME AT | SSME prod | CD AT | CD prod |", "|---|---|---|---|---|---|---|"] + ["| %s | %s | %d | %s |" % (r["subject"], r["expression"], r["windows"], " | ".join("%.2f" % r[k] for k in ("ssme_at", "ssme_prod", "cd_at", "cd_prod")) if "ssme_at" in r else r.get("note", "")) for r in rows]
open(X / "results.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[:22]))
