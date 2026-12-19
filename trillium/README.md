# Ava-256 AllTracker (L=2) wraps on Trillium

Killarney is down Dec 23 – Jan 4. Tracking (needs Killarney GPUs) writes one landmark **pack** per capture; wrapping is CPU-only and
runs on Trillium from those packs. This folder (`trillium/` in the branch `alltracker-l2-wrapping`) moves the inputs and runs the wraps.

What one wrap actually reads was traced with `strace` (one real wrap), so the transfer is exactly that, no more:

| kind | from (Killarney) | to (Trillium `$DEST`, default /scratch/niwri) | size (180 captures) |
|---|---|---|---|
| packs | `landmarks_ava-256_alltracker_L3/<cap>/{landmarks.jsonl,neutral_frame.json,ear_tops.json}` | `landmarks_ava-256_alltracker_L3/` | 17 GB |
| neutral | `ava_256_output/<cap>/<neutral frame>/` + `dynamic_transform_params.npz` (production, only read) | `ava256_alltracker_output/` | 0.8 GB |
| decoder | `ava-256/<cap>/decoder/{camera_calibration.json,frame_list.csv}` + per wrapped frame `head_pose/*.txt keypoints_3d/*.npy kinematic_tracking/*.ply` | `ava-256/` | ~13 GB + staging |
| code | git branch `alltracker-l2-wrapping` (this repo) | `$DEST/wrap_script_ava256` | small |

No images are needed. The "calibration" is only each capture's `camera_calibration.json` (a few hundred KB); nothing about the camera
calibration changed. What changed for AllTracker is the correspondence map: 5 chin skin rows (vertices 3395, 3598, 3426, 3487, 3654)
in `extra_skin_landmarks.py` and the `*_xskin.json` correspondence files. That is **code**, so it comes with the branch, and the L=2 packs need it.

## At Killarney (login node; internet needed for the first run)
```
cd trillium
./transfer.sh push niwri@trillium.alliancecan.ca                 # dry run
GO=1 ./transfer.sh push niwri@trillium.alliancecan.ca            # copy (re-run while tracking finishes: only new captures/files are sent)
GO=1 ./transfer.sh push niwri@trillium.alliancecan.ca faceform   # only if $DEST/faceform is not already there from the NeRSemble transfer
```
`transfer.sh` rebuilds the file lists from the captures whose L=2 tracking is `done`. 113 of the 180 had already had their per-frame decoder files
(and zips) deleted by the cleanup; `fetch_decoder.py` re-downloads those from the Ava-256 S3 URL into `trillium/decoder_stage/`
(extracting only the needed frames) and the transfer sends them from there. Nothing is written to the production data/output roots.
Captures whose neutral wrap folder is missing at Killarney are listed in `lists/missing.txt`.

## At Trillium (once)
1. `git clone -b alltracker-l2-wrapping git@github.com:Niwri/wrap_script_ava256.git $DEST/wrap_script_ava256`
2. Python venv: reuse `wrap_transfer/build_wrap_env.sh` (CPU torch + numpy/scipy/trimesh/opencv…). Not verified for this code: the smoke test below checks it.
3. `sed "s#@DEST@#/scratch/niwri#; s#@VENV@#<venv>#" trillium/trillium.env.template > $DEST/wrap_script_ava256/.env`
4. WrapCmd + license under `$DEST/faceform/` (license validity at Trillium was never confirmed; the smoke test also checks that).
5. `trillium/smoke_test.sh` wraps one frame (login node is OK, ~1 min). Prints `SMOKE TEST OK`.

## Run
```
python3 trillium/make_tasks.py --dest /scratch/niwri > /scratch/niwri/ava256_alltracker_tasks.tsv   # frames still to wrap (every 10th frame per segment, as in production)
wc -l /scratch/niwri/ava256_alltracker_tasks.tsv                                                   # ~527 frames per capture
sbatch --account=<trillium-account> --array=0-9 trillium/wrap_trillium.sbatch                      # NARRAY=10 nodes; each runs 90 wraps at once
```
Re-run `make_tasks.py` after each transfer; finished frames (`wrapped_mesh.obj` present) are skipped. Failures are appended to
`$DEST/ava256_alltracker_logs/FAILED.<jobid>.txt` (log per failed frame kept next to it). Compute nodes have no internet, so
`AVA256_AUTO_DOWNLOAD=0`: a missing input fails fast instead of hanging.

Output: `$DEST/ava256_alltracker_output/<cap>/<frame>/wrapped_mesh.obj` (+ the usual files). Bring it back with `wrap_transfer/return_wraps.sh`-style
rsync (only `wrapped_mesh.obj` and `wrap_landmark_indices.json` are needed for renders).
Trillium keeps its own throw-away label tracker (`ava256_alltracker_label_tracker.json`); no statuses are synced.
