"""Multiface variant of common.py (roots point at the converted Multiface captures + the production-method neutral wraps/landmarks). Experiment environment: imports the ISOLATED code copy (27 extra-skin rows) before anything can pull in the shared /project copy."""
import os, sys
CODE = "/scratch/niwri/alltracker_prod/wrapexp/code"; W = "/scratch/niwri/alltracker_prod/wrapexp"
os.environ["AVA256_INNER_LIP"] = "1"; os.environ["AVA256_EXTRA_SKIN"] = "1"
sys.path.insert(0, CODE)
import camera_utils, mesh_utils, inner_lip_landmarks, extra_skin_landmarks, landmark_map, landmark_store, neutral_frame, point_overlay, render_wrapped_landmarks, dynamic_transform, camera_selection
import run_neutral_skin_propagation as rn
for m in (camera_utils, mesh_utils, extra_skin_landmarks, rn, landmark_store, render_wrapped_landmarks): assert m.__file__.startswith(CODE), m.__file__
from pathlib import Path
DATA = Path("/scratch/niwri/multiface_ava_x"); OUT = Path("/scratch/niwri/multiface_run_x/output"); LM = Path("/scratch/niwri/multiface_run_x/landmarks")
CAPS = ["20210818--1332--CDR970", "20210819--0903--DOT682", "20210827--0906--KDA058"]
