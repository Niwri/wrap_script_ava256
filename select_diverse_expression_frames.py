#!/usr/bin/env python3
"""Pick a diverse set of facial-expression frames for one Ava-256 capture from its existing wraps.

1. Check the capture has wraps (confirmed in the label tracker, dynamic_transform_params.npz, wrapped frames on disk).
2. Candidates = frames with a wrapped_mesh.obj + landmark_error_filter.json, status "Valid" in the capture's label CSV,
   and (optionally) not too many dropped landmarks.
3. Per frame, an *expression offset*: rigidly align (Kabsch, no scale) the wrapped mesh to the neutral frame's wrap using
   vertices that barely move with expression (upper forehead + nose bridge), then subtract the neutral wrap. Only the
   face region is kept, split into brow / eye+nose+cheek / mouth+jaw; each region's offsets are divided by its RMS
   over the capture so the large jaw motion does not drown out the brows.
4. PCA (keeps `--variance` of the energy) -> farthest-point sampling seeded with the neutral frame. Selection stops when
   every remaining candidate is within `--coverage` x (largest distance to the neutral frame) of a selected one, or at
   `--max-frames`. Busy sequences therefore get more frames than static ones.

Wrapped meshes are the 3931-vertex FLAME (no eyes) topology in the small FLAME-like frame (x lateral, y up, z forward,
nose at +z); `neutral.obj` next to this file is the template in that frame.

Usage: python3 select_diverse_expression_frames.py CAPTURE [--out DIR] [--coverage 0.3] [--max-frames 60] [--stride 1] [--regions lines|coords]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_ROOT = Path("/scratch/niwri/ava_256_output")
LABELS = Path("/scratch/niwri/ava256-labels")
LM_ROOT = Path("/scratch/niwri/landmarks_ava-256")
TRACKER = Path("/project/6108553/niwri/label_tracker.json")


def read_obj_vertices(path: Path) -> np.ndarray:
    with open(path, "r") as f:
        return np.array([[float(x) for x in ln.split()[1:4]] for ln in f if ln.startswith("v ")], dtype=np.float64)


def region_masks(neutral: np.ndarray) -> dict[str, np.ndarray]:
    x, y, z = neutral.T
    face = (z > 0.0) & (y > -0.135) & (y < 0.075)  # front of the head: no scalp / ears / neck
    return {
        "stable": ((y > 0.045) & (z > -0.03) & (np.abs(x) < 0.08)) | ((np.abs(x) < 0.012) & (y > -0.01) & (y < 0.045) & (z > 0.04)),
        "brow": face & (y >= 0.03),
        "eye_nose_cheek": face & (y < 0.03) & (y >= -0.03),
        "mouth_jaw": face & (y < -0.03),
    }


def region_masks_lines(neutral: np.ndarray) -> dict[str, np.ndarray]:
    """Same buckets, but the feature vertices are the landmark_lines.npy vertices grouped by ring (landmark_line_regions.json,
    hand-assigned). The 'stable' vertices used only for removing head pose are still the coordinate-based set above."""
    spec = json.loads((HERE / "landmark_line_regions.json").read_text())["regions"]
    masks = region_masks(neutral)
    out = {"stable": masks["stable"]}
    for name, key in (("brow", "upper"), ("eye_nose_cheek", "mid"), ("mouth_jaw", "lower")):
        m = np.zeros(len(neutral), dtype=bool)
        m[spec[key]] = True
        out[name] = m
    return out


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid R, t minimising |R P + t - Q| over matched rows (proper rotation, no scale)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def check_wraps(capture: str) -> tuple[bool, str]:
    tracker = json.load(open(TRACKER)).get("Ava256", {})
    status = tracker.get(capture)
    if status != "confirmed":
        return False, f"{capture}: label tracker status is {status!r}, not 'confirmed'"
    cap_out = OUT_ROOT / capture
    if not (cap_out / "dynamic_transform_params.npz").exists():
        return False, f"{capture}: no dynamic_transform_params.npz in {cap_out}"
    n = sum(1 for d in os.scandir(cap_out) if d.name.isdigit() and (Path(d.path) / "wrapped_mesh.obj").exists())
    return (n > 0), f"{capture}: confirmed, {n} wrapped frames on disk"


def candidate_frames(capture: str, stride: int, max_dropped: int | None) -> tuple[list[str], dict[str, int]]:
    cap_out = OUT_ROOT / capture
    lab = LABELS / f"{capture}.csv"
    valid = {r["FRAME_ID"] for r in csv.DictReader(open(lab)) if r["STATUS"] == "Valid"} if lab.exists() else None
    frames, dropped = [], {}
    for d in sorted(os.scandir(cap_out), key=lambda e: e.name):
        if not d.name.isdigit():
            continue
        fd = Path(d.path)
        flt = fd / "landmark_error_filter.json"
        if not (fd / "wrapped_mesh.obj").exists() or not flt.exists() or (valid is not None and d.name not in valid):
            continue
        dropped[d.name] = len(json.loads(flt.read_text()).get("dropped", []))
        frames.append(d.name)
    frames = frames[:: max(1, stride)]
    if max_dropped is not None:
        frames = [f for f in frames if dropped[f] <= max_dropped]
    return frames, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--out", type=Path, default=Path("/scratch/niwri/review_renders/diverse_frames"))
    ap.add_argument("--coverage", type=float, default=0.3, help="stop once every candidate is within this fraction of the max neutral distance of a pick")
    ap.add_argument("--max-frames", type=int, default=60)
    ap.add_argument("--stride", type=int, default=1, help="only consider every Nth valid frame (neighbouring frames are near-duplicates)")
    ap.add_argument("--max-dropped", type=int, default=None, help="skip frames with more than this many dropped landmarks")
    ap.add_argument("--regions", choices=("lines", "coords"), default="lines",
                    help="feature vertices: the hand-grouped landmark_lines.npy vertices (default) or the old hardcoded face-region coordinate cuts")
    ap.add_argument("--variance", type=float, default=0.95, help="PCA energy to keep")
    a = ap.parse_args()

    ok, msg = check_wraps(a.capture)
    print(msg)
    if not ok:
        return 2
    nf = json.loads((LM_ROOT / a.capture / "neutral_frame.json").read_text())["frame_id"]
    neutral_path = OUT_ROOT / a.capture / nf / "wrapped_mesh.obj"
    if not neutral_path.exists():
        print(f"neutral frame {nf} has no wrap at {neutral_path}")
        return 2
    frames, dropped = candidate_frames(a.capture, a.stride, a.max_dropped)
    if nf not in frames:
        frames = sorted(frames + [nf])
    print(f"{len(frames)} candidate frames (neutral = {nf})")
    if len(frames) < 3:
        print("too few candidate frames")
        return 2

    Vn = read_obj_vertices(neutral_path)
    tmpl = read_obj_vertices(HERE / "neutral.obj")
    masks = region_masks_lines(tmpl) if a.regions == "lines" else region_masks(tmpl)
    print({k: int(m.sum()) for k, m in masks.items()})
    st = masks["stable"]

    offs = {k: [] for k in ("brow", "eye_nose_cheek", "mouth_jaw")}
    resid = []
    for f in frames:
        V = read_obj_vertices(OUT_ROOT / a.capture / f / "wrapped_mesh.obj")
        R, t = kabsch(V[st], Vn[st])
        D = (V @ R.T + t) - Vn
        resid.append(np.sqrt(((D[st]) ** 2).sum(1).mean()))
        for k in offs:
            offs[k].append(D[masks[k]].ravel())
    feats = []
    for k in offs:
        M = np.stack(offs[k])
        feats.append(M / (np.sqrt((M ** 2).mean()) + 1e-12))  # equal weight per region
    X = np.hstack(feats)
    Xc = X - X.mean(0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    keep = int(np.searchsorted(np.cumsum(S ** 2) / (S ** 2).sum(), a.variance) + 1)
    Z = U[:, :keep] * S[:keep]
    print(f"PCA: {keep} components keep {a.variance:.0%} of the offset variance; stable-vertex alignment residual median {np.median(resid) * 1000:.2f} mm-units")

    d_neutral = np.linalg.norm(Z - Z[frames.index(nf)], axis=1)
    tau = a.coverage * d_neutral.max()
    sel = [frames.index(nf)]
    mind = d_neutral.copy()
    curve = [(1, float(mind.max()))]
    added_at = {nf: 0.0}
    while len(sel) < min(a.max_frames, len(frames)):
        i = int(mind.argmax())
        if mind[i] <= tau:
            break
        added_at[frames[i]] = float(mind[i])
        sel.append(i)
        mind = np.minimum(mind, np.linalg.norm(Z - Z[i], axis=1))
        curve.append((len(sel), float(mind.max())))
    stop = "coverage reached" if mind.max() <= tau else "max-frames reached"
    print(f"selected {len(sel)} of {len(frames)} frames ({stop}); coverage radius {mind.max():.3f} (tau {tau:.3f}, max neutral distance {d_neutral.max():.3f})")

    outd = a.out / a.capture
    outd.mkdir(parents=True, exist_ok=True)
    selected = [frames[i] for i in sel]
    (outd / "selection.json").write_text(json.dumps({
        "capture": a.capture, "neutral_frame": nf, "n_candidates": len(frames), "n_selected": len(selected), "stop_reason": stop,
        "coverage": a.coverage, "regions": a.regions, "tau": tau, "max_neutral_distance": float(d_neutral.max()), "pca_components": keep,
        "selected_in_pick_order": selected, "selected_sorted": sorted(selected),
        "distance_to_nearest_previous_pick": added_at, "coverage_radius_curve": curve,
        "dropped_landmarks": {f: dropped.get(f) for f in selected},
    }, indent=1))
    print("wrote", outd / "selection.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
