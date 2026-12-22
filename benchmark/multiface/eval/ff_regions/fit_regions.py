"""Build FlowFace-style face regions (eyes, nose, mouth, ears) on the Multiface template from the paper's supplementary mask figure:
fit a weak-perspective camera of the mean template to the figure's GT render silhouette, then label vertices by the figure's colour masks."""
import sys, os, glob, json, numpy as np, cv2
from scipy.optimize import minimize
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
def obj(p):
    V = []; F = []
    for l in open(p):
        if l.startswith("v "): V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "): F.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(V), np.array(F)
paths = sorted(glob.glob("/scratch/niwri/multiface/*/m--*/tracked_mesh/E001_Neutral_Eyes_Open/*.obj"))
meshes = [obj(p)[0] for p in paths]; F = obj(paths[0])[1]
# mean template: similarity-align every neutral to the first, average
def procrustes(A, B):
    ca, cb = A.mean(0), B.mean(0); a, b = A - ca, B - cb; U, S, Vt = np.linalg.svd(b.T @ a); R = U @ Vt
    if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
    s = S.sum() / (b ** 2).sum(); return s, R, ca, cb
ref = meshes[0]; al = []
for M in meshes:
    s, R, ca, cb = procrustes(ref, M); al.append(s * (M - cb) @ R.T + ca)
mean = np.mean(al, 0); np.save(D + "/mean_template.npy", mean)
img = cv2.imread(D + "/gt_render.jpg"); b, g, r = [img[..., i].astype(int) for i in range(3)]
sil = ((r < 235) | (g < 235) | (b < 235)).astype(np.uint8)        # blue mesh on white background
sil = cv2.morphologyEx(sil, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); sil = cv2.resize(sil, (256, 256), interpolation=cv2.INTER_NEAREST)
print("render silhouette px", int(sil.sum()))
H, W = sil.shape
ZS = np.ptp(mean, 0).max()
def project(V, p):
    rv = cv2.Rodrigues(p[:3])[0]; X = V @ rv.T; k = p[6] if len(p) > 6 else 0.0; w = 1 + k * (X[:, 2] - X[:, 2].mean()) / ZS    # k>0: points with larger z are further
    return np.stack([p[3] * X[:, 0] / w + p[4], -p[3] * X[:, 1] / w + p[5]], 1), X[:, 2]
def raster(p):
    xy, z = project(mean, p); tri = F; n = np.cross(mean[tri[:, 1]] - mean[tri[:, 0]], mean[tri[:, 2]] - mean[tri[:, 0]]); rv = cv2.Rodrigues(p[:3])[0]
    nz = (n @ rv.T)[:, 2]; front = nz > 0                                                       # camera looks down -z? decided by trying both signs below
    return xy, z, nz
best = None
com = np.array([np.nonzero(sil)[1].mean(), np.nonzero(sil)[0].mean()])
def mask_of(p, sgn):
    xy, z = project(mean, p); rv = cv2.Rodrigues(p[:3])[0]
    n = np.cross(mean[F[:, 1]] - mean[F[:, 0]], mean[F[:, 2]] - mean[F[:, 0]]) @ rv.T; vis = sgn * n[:, 2] > 0
    m = np.zeros((H, W), np.uint8); pts = np.round(xy).astype(np.int32)
    for t in F[vis]: cv2.fillConvexPoly(m, pts[t], 1)
    return m
HULL = np.zeros_like(sil); cv2.fillConvexPoly(HULL, cv2.convexHull(np.stack(np.nonzero(sil)[::-1], 1).astype(np.int32)), 1); HULL = cv2.dilate(HULL, np.ones((9, 9), np.uint8))
def loss(p, sgn):
    p = np.asarray(p); m = mask_of(p, sgn); i = (m & sil).sum(); u = ((m & HULL) | sil).sum(); return 1 - i / max(u, 1) + 0.5 * abs(p[6]) * (abs(p[6]) > 1.5)
import itertools
def cube_rots():
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3)); 
            for i, (pi, si) in enumerate(zip(perm, sg)): R[i, pi] = si
            if np.linalg.det(R) > 0: out.append(R)
    return out
cands = []
for sgn in (1, -1):
    for R in cube_rots():
        for yaw in np.deg2rad([-30, 0, 30]):
            R1 = cv2.Rodrigues(np.array([0, yaw, 0.0]))[0] @ R; r0 = cv2.Rodrigues(R1)[0].ravel()
            xy, _ = project(mean, np.r_[r0, 1, 0, 0]); s0 = np.ptp(np.nonzero(sil)[1]) / max(np.ptp(xy[:, 0]), 1e-6)
            xy, _ = project(mean, np.r_[r0, s0, 0, 0]); p0 = np.r_[r0, s0, com - xy.mean(0)]; p0 = np.r_[p0, 0.0]; cands.append((loss(p0, sgn), p0, sgn))
cands.sort(key=lambda c: c[0]); print("best initial losses", [round(c[0], 3) for c in cands[:6]], flush=True)
best = None
for L0, p0, sgn in cands[:6]:
    res = minimize(loss, p0, args=(sgn,), method="Powell", options=dict(maxiter=3000, xtol=1e-3, ftol=1e-4))
    print("start %.3f -> %.3f" % (L0, res.fun), flush=True)
    if best is None or res.fun < best[0]: best = (res.fun, res.x, sgn)
json.dump(dict(loss=best[0], p=best[1].tolist(), sgn=best[2]), open(D + "/camera_fit.json", "w"))
m = mask_of(best[1], best[2]); vis = np.zeros((H, W, 3), np.uint8); vis[..., 1] = sil * 255; vis[..., 2] = m * 255; cv2.imwrite(D + "/fit_overlay.png", vis)
print("final hull-IoU %.3f" % (1 - best[0]))
