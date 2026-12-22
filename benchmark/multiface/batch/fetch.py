"""Download + extract one (subject, expression): tracked_mesh tar and the subject's selected-camera image tars, streamed straight into tar (no tar files kept).  usage: fetch.py TASK_ID"""
import sys, os, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from concurrent.futures import ThreadPoolExecutor
t = task(sys.argv[1]); ent, ex = t["entity"], t["expression"]; sd = subject_dir(ent); urls = [t["mesh"][1]] + [v[1] for v in t["images"].values()]
def get(u):
    for a in range(6):
        r = subprocess.run(f"set -o pipefail; curl -sf --retry 3 --retry-delay 5 '{u}' | tar xf - -C {SRC / ent}", shell=True, executable="/bin/bash").returncode
        if r == 0: return True
        time.sleep(10 * (a + 1))
    return False
with ThreadPoolExecutor(4) as pool: ok = list(pool.map(get, urls))
frames = [l.split()[1] for l in open(sd / "frame_list.txt") if l.split()[0] == ex]
have = {p.stem for p in (sd / "tracked_mesh" / ex).glob("[0-9]*.obj")}; frames = [x for x in frames if x in have]   # a few expressions list frames that have no tracked mesh: keep only frames with a GT mesh
bad = [c for c in t["images"] if len(list((sd / "images" / ex / c).glob("*.png"))) < len(frames)]
nm = len(frames)
if not all(ok) or bad or nm < len(frames): print("FETCH FAILED", sys.argv[1], "downloads ok:", sum(ok), "/", len(ok), "cams short:", bad, "meshes", nm, "/", len(frames)); sys.exit(1)
(X / "state" / f"fetched_{sys.argv[1]}.ok").write_text(str(len(frames)))
print("FETCHED", sys.argv[1], ex, len(frames), "frames", len(t["images"]), "cams")
