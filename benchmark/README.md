# SSME + Chamfer-distance benchmark code (Ava-256 and Multiface)

Code only (no data, results or images). Paths inside the scripts are the Killarney paths they were run with (`/scratch/niwri/...`); change them (or set the env vars the scripts read) to rerun elsewhere.
GPU libraries needed: PyTorch + nvdiffrast (rasteriser), trimesh, scipy; Sapiens2 + DETR for the Multiface keypoints.

## Metrics
- **SSME** (FlowFace Sec 3.3): per pixel, the screen-space displacement of the surface point seen at pixel p in frame t (barycentric interpolation of projected-vertex displacements, both meshes rasterised with the same camera), compared with the GT mesh; EPE = mean over the masked pixels of ||flow_pred - flow_gt||; SSME_h = mean over t of EPE(t, t+h); the reported number is the mean over h = 1..30. Mask = pixels where the visible triangle of BOTH meshes lies in the region.
- **CD**: Chamfer distance GT -> predicted (and predicted -> GT) between the masked regions, per frame, in world mm, without any alignment (both meshes are in the same world frame).
- **Windows**: a window is a run of consecutive frames of one sequence. Ava: 31 frames, every 12th frame, 3 windows per capture (`SEN` speech, `EXP` expression, `head` rotation); the reported Ava numbers leave out `head`. Multiface: runs of >= 12 consecutive frames of the adaptive L=2 frame plan.
- **Regions**: Ava = own regions (`ava/ss/regions_gt.npz`: eyes, nose, mouth, ears, jaw, cheeks). Multiface = FlowFace-style (`multiface/eval/ff_regions/regions_ff.npz`: eyes, nose, mouth, ears) built on the GT template.
- **Mask used by Ava**: the wrap's own `face_ray_mask_<seg>_included.json` (segmentation + ray casting on the neutral wrap; static per segment).

## ava/
- `ss/ssme_eval.py CAPTURE MODEL...` (5-camera tracker comparison, windows from `tracker_eval/data_s1/<cap>/ss_windows.json`), `ss/ssme_eval15.py` (15-camera runs), `ss/regions.py`, `ss/*.sbatch`.
- `tracker_eval/`: `track.py` (tracker wrappers: production = RAFT hop + CoTracker3 chain, AllTracker (full frame, floor to /8, `Net(seqlen=16)`, `forward_sliding(iters=4)`), AllTracker 512, ...), `gt_lib.py` (Ava GT = kinematic_tracking mesh), `prep_x.py`/`prep_s1.py` (windows + seeds).
- `ncam15/`: 15-camera variant prep / build / score.

## multiface/
- `convert/convert_to_ava_layout.py`: Multiface identity -> Ava folder layout (neutral = 3 most neutral frames).
- `sapiens/`: Sapiens2 keypoints308 on the native images, then triangulation into `keypoints_3d` (gate 0.3).
- `alltracker/`, `prop.sbatch`, `wrap_mf.sbatch`, `make_wrap_tasks*.py`: AllTracker L=2 (adaptive plan `MF_PLAN=adaptive`) and production propagation/wraps on the same plan frames.
- `eval/`: `mf_ssme.py`, `mf_cd_regions.py`, `mf_points.py`, `agg.py` (variants via `MF_VARIANT=prod|at|l2|l2fix`, `MF_ONL2=1` scores production on the L=2 plan frames, `MF_REGIONS=ff`).
- `batch/`: the driver that ran 226 extra (subject, expression) pairs end to end (`select_plan.py` -> `fetch.py` -> `convert_x.py` -> Sapiens -> triangulation -> propagation -> AllTracker -> wraps -> eval -> `aggregate.py`), with a restartable per-pair state.

## Results (for reference; not in the repo)
Multiface, 226 extra pairs (277 windows): SSME AllTracker L=2 1.07 px vs production 1.42 px; CD 0.68 vs 0.66 mm.
Ava, 5 cameras, speech + expression windows of 3 captures: SSME 1.73 vs 2.45 px (AllTracker vs production method on the same 5 cameras); CD 0.67 vs 0.72 mm.
