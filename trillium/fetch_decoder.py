#!/usr/bin/env python3
"""Fetch the per-frame decoder files that Killarney had already cleaned up (zips deleted after extraction), into a staging
tree (NOT the production data root): download each zip from the Ava-256 S3 URL, extract only the frames the wrap needs, delete the zip.
  python fetch_decoder.py [--workers 4]      (needs internet: login node or a Killarney job; re-runnable, skips what is staged)
Run make_lists.py first (writes lists/wanted_frames.json); afterwards run it again so decoder_stage.txt is rebuilt."""
import json, os, sys, zipfile, argparse, urllib.request, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser()
ap.add_argument("--lists", default=str(Path(__file__).resolve().parent / "lists"))
ap.add_argument("--data", default="/scratch/niwri/ava-256")
ap.add_argument("--stage", default="/scratch/niwri/ava256_trillium/decoder_stage")
ap.add_argument("--url", default="https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/4TB/")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--max-captures", type=int, default=None)
ap.add_argument("--captures", nargs="*", default=None)
a = ap.parse_args()
KINDS = (("head_pose", "txt", "head_pose.zip"), ("keypoints_3d", "npy", "keypoints_3d.zip"), ("kinematic_tracking", "ply", "registration_vertices.zip"))
wanted = json.load(open(Path(a.lists) / "wanted_frames.json"))
def job(c):
    frames = wanted[c]
    for kind, ext, zn in KINDS:
        need = [f for f in frames if not (Path(a.data) / c / "decoder" / kind / f"{f}.{ext}").is_file()
                and not (Path(a.stage) / c / "decoder" / kind / f"{f}.{ext}").is_file()]
        if not need: continue
        local_zip = Path(a.data) / c / "decoder" / kind / zn
        tmp = None
        try:
            if local_zip.is_file(): src = local_zip
            else:
                outd = Path(a.stage) / c / "decoder" / kind; outd.mkdir(parents=True, exist_ok=True)
                tmp = outd / (zn + ".part"); src = tmp
                for attempt in range(4):
                    try:
                        urllib.request.urlretrieve(f"{a.url}{c}/decoder/{kind}/{zn}", tmp); break
                    except Exception as e:
                        if attempt == 3: raise
                        time.sleep(2 ** attempt)
            with zipfile.ZipFile(src) as z:
                names = set(z.namelist()); outd = Path(a.stage) / c / "decoder" / kind; outd.mkdir(parents=True, exist_ok=True)
                for f in need:
                    n = f"{f}.{ext}"
                    if n in names: (outd / n).write_bytes(z.read(n))
        except Exception as e:
            print(f"FAIL {c} {kind}: {e}", flush=True)
        finally:
            if tmp is not None and tmp.exists(): tmp.unlink()
    return c
caps = [c for c in wanted if not a.captures or c in a.captures][: a.max_captures]
with ThreadPoolExecutor(a.workers) as ex:
    for i, c in enumerate(ex.map(job, caps), 1):
        print(f"[{i}/{len(caps)}] {c}", flush=True)
