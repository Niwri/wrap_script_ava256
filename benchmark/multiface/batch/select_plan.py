"""Choose up to 25 extra expressions per Multiface subject (the 10 already benchmarked), ordered round-robin so every prefix of the plan is balanced.
Eligible: tracked_mesh + all of the subject's selected cameras downloadable, 80-250 frames, not already used, not GAZ_ (gaze-only) / EXP_ (1000+ frame free-form).
Order within a subject: alternate E0xx facial-expression sequences and SEN_ sentences (seeded shuffle). Writes plan.json; never touches existing files."""
import re, json, glob, collections, random
from pathlib import Path
SRC = Path("/scratch/niwri/multiface"); N = 25
meta = {m["entity"]: m for m in (json.load(open(p)) for p in glob.glob("/scratch/niwri/multiface_ava_sap/*/multiface_meta.json"))}
per = {}
for e in sorted(meta):
    fl = glob.glob(f"{SRC}/{e}/m--*/frame_list.txt")[0]; fr = collections.defaultdict(list)
    for l in open(fl):
        t = l.split()
        if len(t) >= 2: fr[t[0]].append(t[1])
    h = open(f"{SRC}/tools/index_{e}.html").read(); tars = re.findall(r'<td>(\d+)</td><td><a href="([^"]+)">([^<]+)</a>', h)
    mesh = {n[len("tracked_mesh--"):-4]: (int(sz), u) for sz, u, n in tars if n.startswith("tracked_mesh--")}; img = collections.defaultdict(dict)
    for sz, u, n in tars:
        m = re.match(r"images--(.+)_cam(\d+)\.tar$", n)
        if m: img[m.group(1)][m.group(2)] = (int(sz), u)
    cams = set(meta[e]["cameras"]); elig = {"E": [], "SEN": []}
    for ex, c in sorted(img.items()):
        nf = len(fr.get(ex, []))
        if ex == meta[e]["sentence"] or ex not in mesh or not cams <= set(c) or not (80 <= nf <= 250): continue
        kind = "SEN" if ex.startswith("SEN_") else ("E" if re.match(r"E\d{3}_", ex) else None)
        if kind: elig[kind].append(dict(expression=ex, frames=nf, gb=round((sum(c[k][0] for k in cams) + mesh[ex][0]) / 1e9, 2), mesh=mesh[ex], images={k: c[k] for k in sorted(cams)}))
    rnd = random.Random(e)
    for k in elig: rnd.shuffle(elig[k])
    order = []
    while (elig["E"] or elig["SEN"]) and len(order) < N:
        for k in ("E", "SEN"):
            if elig[k] and len(order) < N: order.append(elig[k].pop())
    per[e] = order
date = {e: m["capture_id"].split("--")[0] for e, m in meta.items()}; tasks = []
for r in range(N):
    for e in sorted(per):
        if r < len(per[e]): x = per[e][r]; tasks.append(dict(id=f"{e}_{r+1:02d}", entity=e, round=r + 1, capture=f"{date[e]}--{r+1:04d}--MF{e}", cameras=meta[e]["cameras"], base_capture=meta[e]["capture_id"], **x))
json.dump(dict(tasks=tasks), open("/scratch/niwri/multiface_x/plan.json", "w"), indent=1)
print(len(tasks), "(subject, expression) pairs;", "total download %.0f GB" % sum(t["gb"] for t in tasks)); print({e: len(v) for e, v in per.items()})
print("kinds:", collections.Counter("SEN" if t["expression"].startswith("SEN_") else "E0xx" for t in tasks))
