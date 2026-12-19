#!/usr/bin/env python3
"""(Trillium, stdlib only) one line per frame still to wrap: 'capture frame neutral'. Frames = every STRIDE-th frame of each segment of
decoder/frame_list.csv (what run_pipeline_batch.py --frame-stride 10 wraps) minus the neutral frame, that has L=2 landmarks and no wrapped_mesh.obj yet.
  python3 make_tasks.py --dest /scratch/niwri > tasks.tsv
Captures come from $DEST/ava256_alltracker_captures.txt (written by transfer.sh) unless --captures is given."""
import argparse, csv, json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--dest", default="/scratch/niwri")
ap.add_argument("--stride", type=int, default=10)
ap.add_argument("--captures", nargs="*", default=None)
a = ap.parse_args(); D = Path(a.dest)
caps = a.captures or [l.strip() for l in open(D / "ava256_alltracker_captures.txt") if l.strip()]
per_cap = []
for c in caps:
    pk = D / "landmarks_ava-256_alltracker_L3" / c
    if not (pk / "landmarks.jsonl").is_file(): continue
    nf = json.load(open(pk / "neutral_frame.json"))["frame_id"]
    have = set()
    for l in open(pk / "landmarks.jsonl"):
        i = l.find('"frame_id":"'); have.add(l[i + 12:i + 18])
    seg = {}
    for r in csv.DictReader(open(D / "ava-256" / c / "decoder" / "frame_list.csv")):
        seg.setdefault(r["seg_id"], []).append(r["frame_id"].strip().zfill(6))
    fr = [f for v in seg.values() for f in v[::a.stride] if f != nf and f in have
          and not (D / "ava256_alltracker_output" / c / f / "wrapped_mesh.obj").is_file()]
    per_cap.append([(c, f, nf) for f in fr])
# interleave captures so every array task / node touches many captures (balances disk + load)
i = 0
while any(per_cap):
    for q in per_cap:
        if q: c, f, nf = q.pop(0); print(c, f, nf)
