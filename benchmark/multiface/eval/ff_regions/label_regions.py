"""Label the Multiface template vertices with the FlowFace (eyes, nose, mouth, ears) regions using the fitted camera and the paper's colour masks."""
import sys, os, json, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
src = open(D + "/fit_regions.py").read()
exec(src[:src.index("img = cv2.imread")])      # reuse obj(), meshes, F, mean (no refit)
fit = json.load(open(D + "/camera_fit.json")); p = np.array(fit["p"]); sgn = fit["sgn"]
ZS = np.ptp(mean, 0).max()
def project(V, p, S=2.0):
    rv = cv2.Rodrigues(p[:3])[0]; X = V @ rv.T; w = 1 + p[6] * (X[:, 2] - X[:, 2].mean()) / ZS
    return np.stack([S * (p[3] * X[:, 0] / w + p[4]), S * (-p[3] * X[:, 1] / w + p[5])], 1), X[:, 2] * sgn           # larger value = nearer to camera if sgn matches the culling test
# --- colour masks from the figure (512x512), tile order: face, ears, eyes, mouth, nose
def mask(name, hue, tol=12, smin=110):
    hsv = cv2.cvtColor(cv2.imread(f"{D}/{name}.jpg"), cv2.COLOR_BGR2HSV); h = hsv[..., 0].astype(int)
    return ((abs(h - hue) <= tol) & (hsv[..., 1] > smin) & (hsv[..., 2] > 150)).astype(np.uint8)
M = {"ears": mask("mask_1", 60), "eyes": mask("mask_2", 120, 12, 90), "mouth": mask("mask_3", 28, 10), "nose": mask("mask_4", 90, 10)}
for k, v in M.items(): v[:] = cv2.morphologyEx(v, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); print(k, int(v.sum()), "px")
# --- visible-triangle id buffer (painter's algorithm)
xy, z = project(mean, p); nrm = np.cross(mean[F[:, 1]] - mean[F[:, 0]], mean[F[:, 2]] - mean[F[:, 0]]) @ cv2.Rodrigues(p[:3])[0].T
front = sgn * nrm[:, 2] > 0; order = np.argsort(z[F].mean(1))                    # far -> near
ids = np.full((512, 512), -1, np.int32); pts = np.round(xy).astype(np.int32)
for t in order:
    if front[t]: cv2.fillConvexPoly(ids, pts[F[t]], int(t))
names = ["eyes", "nose", "mouth", "ears"]; cnt = np.zeros((len(F), len(names))); tot = np.bincount(ids[ids >= 0], minlength=len(F)).astype(float)
for k, n in enumerate(names):
    sel = ids[(M[n] > 0) & (ids >= 0)]; cnt[:, k] = np.bincount(sel, minlength=len(F))
frac = cnt / np.maximum(tot, 1)[:, None]; tri_lab = np.where((tot >= 3) & (frac.max(1) >= 0.5), frac.argmax(1), -1)
seen_t = tot >= 3
# --- vertex labels = majority of seen adjacent triangles
nl = len(names); votes = np.zeros((len(mean), nl + 1)); seen_v = np.zeros(len(mean), bool)
for t in np.nonzero(seen_t)[0]:
    for v in F[t]: votes[v, tri_lab[t] if tri_lab[t] >= 0 else nl] += 1; seen_v[v] = True
vl = np.where(seen_v & (votes[:, :nl].sum(1) >= 0.5 * votes.sum(1)) & (votes[:, :nl].sum(1) > 0), votes[:, :nl].argmax(1), -1)
# --- left/right symmetry (reflect about the plane through the centroid, pick the axis with the smallest nearest-neighbour residual, refine by ICP)
from scipy.spatial import cKDTree
c = mean.mean(0); best = None
for ax in range(3):
    Rf = np.eye(3); Rf[ax, ax] = -1; Q = (mean - c) @ Rf.T + c; tr = cKDTree(mean)
    for _ in range(15):
        d, j = tr.query(Q); A = Q - Q.mean(0); B = mean[j] - mean[j].mean(0); U, S, Vt = np.linalg.svd(A.T @ B); R = U @ Vt
        if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
        Q = (Q - Q.mean(0)) @ R + mean[j].mean(0)
    d, j = tr.query(Q); r = np.median(d)
    if best is None or r < best[0]: best = (r, ax, j)
print("symmetry axis", best[1], "median residual %.2f (mesh units; face width %.1f)" % (best[0], np.ptp(mean[:, best[1]])))
mir = best[2]; vl2 = vl.copy()
for k in range(nl):
    a = (vl == k); b = np.zeros_like(a); b[mir[a]] = True; vl2[(vl2 < 0) & b] = k              # mirrored fill-in only where unlabeled
vl2[vl == -1] = np.where(vl[mir][vl == -1] >= 0, vl[mir][vl == -1], -1)
np.savez(D + "/regions_ff.npz", names=np.array(names), vert_label=vl2.astype(np.int64), seen_v=seen_v, mirror=mir)
for k, n in enumerate(names): print("%-6s verts %4d (seen-only %4d)" % (n, (vl2 == k).sum(), (vl == k).sum()))
# --- check image: figure photo with projected labelled vertices
img = cv2.imread(D + "/mask_0.jpg"); cols = {0: (255, 90, 90), 1: (255, 255, 60), 2: (60, 230, 255), 3: (60, 255, 60)}
for v in np.nonzero(seen_v)[0]:
    q = tuple(np.round(xy[v]).astype(int))
    if 0 <= q[0] < 512 and 0 <= q[1] < 512: cv2.circle(img, q, 2, cols.get(int(vl[v]), (200, 200, 200)) if vl[v] >= 0 else (128, 128, 128), -1)
cv2.imwrite(D + "/labels_check.png", np.hstack([img, cv2.imread(D + "/gt_render.jpg")]))
