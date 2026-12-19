#!/usr/bin/env python3
"""Checks the sapiens2 -> keypoints_3d id correspondence (keypoints_3d = sapiens2 - 70 for ids in [70, 220)) for every landmark in
inner_lip_landmarks.LANDMARKS: reprojects the frame's keypoints_3d into a camera and compares with the Sapiens2 detection in the same image.

Usage: check_extra_landmark_correspondence.py <capture> <frame> <camera> <image>.sapiens.json   (JSON from review_renders/scripts/sapiens_run_one.py)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_utils, mesh_utils, inner_lip_landmarks as il

cap, frame, cam, sap_json = sys.argv[1:5]
ad = mesh_utils.resolve_capture_dir(Path("/scratch/niwri/ava-256"), cap); K, Rt = camera_utils.load_camera(ad, cam)
kp = mesh_utils.keypoints_3d_by_id(ad, frame); sap = json.load(open(sap_json))["keypoints"]
def err(sid):
    kid = sid - 70
    if kid not in kp: return None
    p = camera_utils.project_points(np.asarray(kp[kid])[None], K, Rt)[0][:2]
    return float(np.linalg.norm(np.array([sap[sid]["x"], sap[sid]["y"]]) - p))
allerr = np.array([e for sid in range(70, 220) if sap[sid]["score"] > 0.5 and (e := err(sid)) is not None])
print(f"all sapiens2 ids 70-219 with score>0.5 (n={len(allerr)}): median {np.median(allerr):.1f} px, 90th pct {np.percentile(allerr, 90):.1f} px, max {allerr.max():.1f} px")
bad = 0
for sid, kid, vtx in il.LANDMARKS:
    assert kid == sid - 70
    e = err(sid); sc = sap[sid]["score"]
    flag = "" if (e is not None and e <= 10 and sc > 0.5) else "  <-- CHECK"; bad += bool(flag)
    print(f"sapiens2 {sid:3d} {sap[sid]['name'][:34]:34s} kp3d {kid:3d} -> vertex {vtx:5d} | sapiens score {sc:.2f} | reprojection gap {'n/a (kp3d missing)' if e is None else f'{e:.1f} px'}{flag}")
print(f"{len(il.LANDMARKS) - bad}/{len(il.LANDMARKS)} extra landmarks agree within 10 px")
