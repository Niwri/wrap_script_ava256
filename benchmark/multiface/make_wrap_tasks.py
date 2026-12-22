#!/usr/bin/env python3
"""tasks_wrap.tsv: 'cap frame' for every tracked frame of every Multiface capture (from its landmark pack) that has no wrapped_mesh.obj yet."""
import json, sys
from pathlib import Path
R = Path("/scratch/niwri/multiface_run_x"); out = []
for cp in sorted((R / "landmarks").iterdir()):
    if not (cp / "landmarks.jsonl").is_file(): continue
    nf = json.load(open(cp / "neutral_frame.json"))["frame_id"]; fr = []
    for l in open(cp / "landmarks.jsonl"):
        i = l.find('"frame_id":"'); f = l[i + 12:i + 18]
        if f not in fr: fr.append(f)
    out += [f"{cp.name} {f}" for f in fr if f != nf and not (R / "output" / cp.name / f / "wrapped_mesh.obj").is_file()]
open(R / "tasks_wrap.tsv", "w").write("\n".join(out) + "\n"); print(len(out), "frames to wrap")
