# Ava-256 AllTracker L=2 point tracking (the code that produced the 256 landmark packs)

Code only, copied unchanged from `/scratch/niwri/alltracker_prod` on Killarney; never writes to a production root. The wraps (Trillium) only read the resulting packs; this is how they were made, and how to redo or extend them.

## What it does (per capture, `L3/l3_worker.py`)
1. **prep**: landmark rows (production rows + the 27 extra skin rows 181-207: eye area 181-202, chin 203-207), seeds from the neutral wrap, per-landmark camera assignment, full segments.
2. **flow pass** on the capture's front camera: Farneback optical flow on a 128x128 face crop.
3. **adaptive frame plan**: every 10th frame of a segment is always tracked; an extra frame is added whenever the flow accumulated since the last tracked frame reaches `L_PX = 2.0` px (the comments and the file docstring still say "L=3": historical, the value in the code is 2.0).
4. **AllTracker** per camera group (`GROUP = 2` cameras per group, up to about 19 cameras per capture): standard (non-512) AllTracker, `Net(seqlen=16)`, `forward_sliding(iters=4)`, input = the full 667x1024 frame floored to a multiple of 8 (664x1024), clip = [neutral frame + planned frames]. The tracker call is `tracker_eval/track.py CAP alltracker` (copy in `benchmark/ava/tracker_eval/track.py`; model code and weights live in `/project/6108553/niwri/trackers`, not in git).
5. **merge + triangulate** into the pack with `wrapexp/build_pack_x.py` (same cameras, same `triangulate_point`, same in-bounds flags and group names as `run_neutral_skin_propagation.py`): `OUT3/<cap>/{landmarks.jsonl, neutral_frame.json, ear_tops.json}` with `OUT3 = /scratch/niwri/landmarks_ava-256_alltracker_L3`.

## Running (Killarney, GPU needed; the worker exits with code 3 without CUDA and touches nothing)
- `L3/worker.sbatch`: one 3 h Slurm job (`--budget-min 172`) walks `L3/queue.txt` (one capture id per line) and does as much as its budget allows; every step is cached under `L3/work/<cap>/` and logged in `L3/status/<cap>.json` (`"state": "done"` when finished), so the next job resumes. Locks in `L3/locks/` stop two workers taking the same capture.
- The 256-capture run used 4 chains of singleton jobs (`--dependency=singleton`, names `ap_L3`, `ap_L3b`, `ap_L3c`, `ap_L3d`) on `gpubase_l40s_b1`, excluding a few bad nodes.
- One capture: `l3_worker.py --only CAP`; `--prep-only` stops after prep.
- `wrapexp/common.py` imports the isolated code copy (`/scratch/niwri/alltracker_prod/wrapexp/code`: this repo's code with `AVA256_INNER_LIP=1`, `AVA256_EXTRA_SKIN=1`); `wrapexp/adapt/sampler.py` + `plan.py` are the plan code.
- Multiface uses a re-implementation of the same worker: `benchmark/multiface/alltracker/mf_at_worker.py`.
