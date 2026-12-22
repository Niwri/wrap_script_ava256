"""usage: merge_cam_tracks.py CAPTURE -> s1all/<cap>/tracks_alltracker.npz from every s1all_cam/<cap>/cam_*/<cap>/tracks_alltracker.npz (all cameras must be present)"""
import sys, json, numpy as np
from pathlib import Path
cap = sys.argv[1]; W = Path("/scratch/niwri/alltracker_prod/wrapexp"); m = json.load(open(W / "s1all" / cap / "meta.json")); out = {}
for c in m["cams"]:
    f = W / "s1all_cam" / cap / f"cam_{c}" / cap / "tracks_alltracker.npz"
    if not f.exists(): raise SystemExit(f"missing {f}")
    z = np.load(f)
    for k in z.files: out[k] = z[k]
np.savez_compressed(W / "s1all" / cap / "tracks_alltracker.npz", **out); print(cap, "merged", len(m["cams"]), "cameras,", len(out), "entries")
