import json, glob, sys, numpy as np
def ssme(pat, region=None):
    v = []; wt = []
    for f in sorted(glob.glob(pat)):
        for w in json.load(open(f))["windows"]:
            d = w["ssme_h"] if region is None else (w.get("region_ssme_h") or {}).get(region)
            if not d: continue
            v.append(np.mean([d[str(h)] for h in range(1, 31) if d.get(str(h)) is not None])); wt.append(w["wrapped"])
    return np.mean(v), np.average(v, weights=wt), len(v)
def cd(pat):
    a = []; b = []
    for f in sorted(glob.glob(pat)):
        for w in json.load(open(f))["windows"]:
            for c in w["chamfer"]: a.append(c["gt2pred_mean"]); b.append(c["pred2gt_mean"])
    return np.mean(a), np.mean(b)
def pts(pat):
    m = []; md = []
    for f in sorted(glob.glob(pat)): d = json.load(open(f))["all"]; m.append(d["mean"]); md.append(d["median"])
    return np.mean(md), np.mean(m)
if __name__ == "__main__":
    for nm, pre in (("AllTracker L=2 original", "ssme_l2_ff_2"), ("production on L=2 frames", "ssme_onl2_ff_2"), ("fix3", "fix3_scores/ssme_l2fix_ff_2"), ("fix4", "ssme_l2fix_ff_2")):
        r = {k: ssme(pre + "*.json", None if k == "face" else k) for k in ("face", "eyes", "nose", "mouth", "ears")}
        print("%-26s" % nm, "  ".join("%s %.2f (w %.2f, n=%d)" % (k, *v) for k, v in r.items()))
