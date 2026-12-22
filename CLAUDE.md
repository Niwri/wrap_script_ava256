# Ava-256 AllTracker L=2 wrapping — notes for Claude (Trillium side)

Read `trillium/README.md` (in the repo) and `HANDOFF.md` first. This checkout is `wrap_script_ava256`, branch `alltracker-l2-wrapping`.

## What this is
- Wraps the FLAME template onto Ava-256 captures with R3DS/Faceform `WrapCmd`, from **AllTracker L=2 landmark packs** that were tracked on Killarney GPUs
  (`landmarks_ava-256_alltracker_L3/<cap>/{landmarks.jsonl,neutral_frame.json,ear_tops.json}`; "L3" in names is historical, the plan is L=2 px).
- Wrapping is CPU-only. Tracking is NOT redone at Trillium. No images are needed.
- Per frame: `trillium/wrap_one.sh CAPTURE FRAME NEUTRAL` -> `run_wrapping.sh` with `AVA256_INNER_LIP=1 AVA256_EXTRA_SKIN=1` (these two flags are required for the AllTracker packs).
- Batch: `trillium/make_tasks.py` (frames still to wrap) + `trillium/wrap_trillium.sbatch` (array of whole-node jobs, 90 wraps at once per node).

## Paths (all from `.env`, written from `trillium/trillium.env.template`)
- data `$DEST/ava-256`, packs `$DEST/landmarks_ava-256_alltracker_L3/`, output `$DEST/ava256_alltracker_output/` (neutral wraps are pre-placed here), WrapCmd + license `$DEST/faceform/`.
- Never hard-code paths; a shell variable overrides `.env`. `AVA256_AUTO_DOWNLOAD=0` (compute nodes have no internet: missing input must fail fast).
- Production roots at Killarney (`landmarks_ava-256`, `ava_256_output`, shared `wrap_script_ava256`) are never written; at Trillium everything goes to the `alltracker` roots above.

## Eyelid setting (decide before the full run)
- `run_pipeline.py` drops the landmark rows for keypoint 51 (right upper-lash outer end) from the wrap targets by default (`AVA256_DROP_KEYPOINTS`, default `51`); extra opt-in knobs: `AVA256_DROP_KEYPOINTS="27 32 51 56"`, `AVA256_DROP_ROWS="185 186 187 196 197 198"`.
  Reason: with the extra eyelid rows, vertices 2437 and 2447 (1.1 mm apart) are pinned to conflicting targets and the right upper lid folds. Verified on Multiface; NOT yet verified on Ava.
- `AVA256_DROP_KEYPOINTS=""` reproduces the previous behaviour (no row dropped). Set it in `wrap_one.sh` / the sbatch environment, not in code.

## Working rules (from the user)
- Don't commit or push unless asked. Confirm before anything destructive; back up before deleting.
- Kill processes by PID, never `pkill -f`. Use `set -o pipefail` with pipes.
- Shared scratch is slow for many small files: avoid `du`/`find` over the landmark/output trees; sample one capture.
- Test in a sandbox (separate output root) before touching real outputs; leave the user's running jobs alone.

## SSME + Chamfer benchmark (code in `benchmark/`, read `benchmark/README.md`)
- Purpose: compare point-propagation methods (production RAFT+CoTracker3 vs AllTracker, L=2 frame plan) by the quality of the wrapped meshes, against the GT registered mesh (Ava-256 `kinematic_tracking`; Multiface `tracked_mesh`).
- **SSME** (FlowFace Sec 3.3): per-pixel screen-space flow of the surface point (nvdiffrast, barycentric), pred vs GT, EPE over the masked pixels, SSME_h = mean over t of EPE(t,t+h), reported as the mean over h=1..30. **CD**: Chamfer GT->pred (and pred->GT) of the masked regions in world mm, no alignment.
- Mask = region (Ava: own regions eyes/nose/mouth/ears/jaw/cheeks inside the wrap's `face_ray_mask_<seg>_included.json`; Multiface: FlowFace regions eyes/nose/mouth/ears). A pixel counts only if the visible triangle of BOTH meshes is in the mask (depth test = self-occlusion only; hair in front of skin is handled only through the segmentation-based ray mask, which is static per segment).
- Windows: Ava = 31 frames every 12th frame, 3 per capture (SEN, EXP, head); **head-rotation windows are excluded from all reported Ava numbers** (production SSME 62 px there). Multiface = runs of >=12 consecutive L=2-plan frames.
- Results so far: Multiface 226 extra pairs (277 windows): SSME AllTracker L=2 1.07 px vs production 1.42 px (better in 223/226 pairs); CD 0.68 vs 0.66 mm (production slightly better, median 0.02 mm). Ava 5-camera comparison (3 captures, speech+expression, 6 windows): SSME 1.73 vs 2.45 px; CD 0.67 vs 0.72 mm (the "production" row is the production METHOD on the same 5 cameras, not the real production outputs, which used up to ~19 cameras). Ava 15-camera AllTracker runs (other 3 captures): SSME ~1.16 px, CD ~0.57 mm. Evidence is small (few windows): do not over-read differences of a few tenths of a px.
- Mouth is the hardest region for every method (~2.2 px on Multiface, ~2.3 px on Ava); error is mostly tangential sliding of the lip and bounded by the keypoint bias.
- The Ava L=2 wraps made at Trillium have NOT been benchmarked yet; the benchmark needs the Killarney GPU env (nvdiffrast) and the GT meshes, so run it at Killarney after the wraps are brought back.
- Do not change the metric definitions or windows between runs: the numbers above are only comparable under the same windows / cameras / masks.

## AllTracker L=2 point tracking (code in `tracking/ava_l2/`, read its README)
- How the 256 packs in `landmarks_ava-256_alltracker_L3/` were made (Killarney GPU only, never redone at Trillium): `tracking/ava_l2/L3/l3_worker.py` per capture = prep (production rows + 27 extra skin rows 181-207) -> Farneback flow on the front camera (128x128 face crop) -> adaptive frame plan (every 10th frame always tracked, extra frame when accumulated flow >= `L_PX = 2.0` px; comments saying "L=3" are historical) -> AllTracker per camera group (`GROUP = 2`) -> triangulate into the pack with `wrapexp/build_pack_x.py`.
- AllTracker setting: standard (non-512) model, `Net(seqlen=16)`, `forward_sliding(iters=4)`, input = full 667x1024 frame floored to a multiple of 8 (664x1024), clip = [neutral frame + planned frames]; no fps parameter (temporal spacing comes from the plan). Model code + weights are in `/project/6108553/niwri/trackers` (not in git).
- Running it: `L3/worker.sbatch` (3 h jobs, `--budget-min 172`) walks `L3/queue.txt`, resumes from the on-disk cache, status in `L3/status/<cap>.json` (`"state": "done"`), 4 singleton chains (`ap_L3*`). Done for all 256 captures on Dec 20. The worker exits with code 3 without CUDA and touches nothing.
- Multiface uses a re-implementation of the same worker (`benchmark/multiface/alltracker/mf_at_worker.py`); same plan and settings.
- Keep the plan threshold, group size and AllTracker settings fixed when adding captures, so new packs match the 256 existing ones.
