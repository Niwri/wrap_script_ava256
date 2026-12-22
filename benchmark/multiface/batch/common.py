import json
from pathlib import Path
X = Path("/scratch/niwri/multiface_x"); SRC = Path("/scratch/niwri/multiface"); DST = Path("/scratch/niwri/multiface_ava_x"); RUN = Path("/scratch/niwri/multiface_run_x"); BASE = Path("/scratch/niwri/multiface_ava_sap")
def tasks(): return json.load(open(X / "plan.json"))["tasks"]
def task(tid): return next(t for t in tasks() if t["id"] == tid)
def subject_dir(ent): return sorted((SRC / ent).glob("m--*"))[0]
