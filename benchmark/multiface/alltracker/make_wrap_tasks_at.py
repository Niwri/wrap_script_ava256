#!/usr/bin/env python3
"""tasks_wrap_at.tsv for the AllTracker packs; also links each capture's neutral wrap (read-only use) into the AllTracker output root."""
import json, os, sys
from pathlib import Path
A = Path(os.environ.get("MF_AT_RUN", "/scratch/niwri/multiface_run_x/alltracker")); R = Path("/scratch/niwri/multiface_run_x"); out = []
for cp in sorted((A / "landmarks").iterdir()):
    if not (cp / "landmarks.jsonl").is_file(): continue
    nf = json.load(open(cp / "neutral_frame.json"))["frame_id"]; d = A / "output" / cp.name; d.mkdir(parents=True, exist_ok=True)
    for src, name in ((R / "output" / cp.name / nf, nf), (R / "output" / cp.name / "dynamic_transform_params.npz", "dynamic_transform_params.npz")):
        if not (d / name).exists(): os.symlink(src, d / name)
    fr = []
    for l in open(cp / "landmarks.jsonl"):
        i = l.find('"frame_id":"'); f = l[i + 12:i + 18]
        if f not in fr: fr.append(f)
    out += [f"{cp.name} {f}" for f in fr if f != nf and not (d / f / "wrapped_mesh.obj").is_file()]
sys.argv[1:] and None
open(A / (sys.argv[1] if len(sys.argv) > 1 else "tasks_wrap_at.tsv"), "w").write("\n".join(out) + "\n"); print(len(out), "frames to wrap")
