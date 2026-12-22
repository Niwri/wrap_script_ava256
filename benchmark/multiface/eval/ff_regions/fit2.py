"""Refine the camera fit with semantic region centroids: the figure's eye/nose/mouth/ear colour-mask blobs vs the template's Ava-labelled region centroids (prior only; final labels come from the figure)."""
import sys, os, json, numpy as np, cv2
from scipy.optimize import minimize
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
src = open(D + "/fit_regions.py").read(); exec(src[:src.index("img = cv2.imread")])
fit = json.load(open(D + "/camera_fit_silhouette_only.json")); p0 = np.array(fit["p"]); sgn = fit["sgn"]; ZS = np.ptp(mean, 0).max()
img = cv2.imread(D + "/gt_render.jpg"); b, g, r = [img[..., i].astype(int) for i in range(3)]
sil = ((r < 235) | (g < 235) | (b < 235)).astype(np.uint8); sil = cv2.morphologyEx(sil, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); sil = cv2.resize(sil, (256, 256), interpolation=cv2.INTER_NEAREST)
def cmask(name, hue, tol=12, smin=110):
    hsv = cv2.cvtColor(cv2.imread(f"{D}/{name}.jpg"), cv2.COLOR_BGR2HSV); h = hsv[..., 0].astype(int)
    m = ((abs(h - hue) <= tol) & (hsv[..., 1] > smin) & (hsv[..., 2] > 150)).astype(np.uint8); return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
def blobs(m, k):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m); idx = np.argsort(-st[1:, 4])[:k] + 1; return [cen[i] / 2 for i in idx], [st[i, 4] / 4 for i in idx]      # 256-scale
eyes2d, _ = blobs(cmask("mask_2", 120, 12, 90), 2); mouth2d, _ = blobs(cmask("mask_3", 28, 10), 1); nose2d, _ = blobs(cmask("mask_4", 90, 10), 1); ear2d, ea = blobs(cmask("mask_1", 60), 2)
print("image-space targets (256 scale): eyes", np.round(eyes2d, 0).tolist(), "mouth", np.round(mouth2d, 0).tolist(), "nose", np.round(nose2d, 0).tolist(), "ears", np.round(ear2d, 0).tolist(), "areas", ea)
R = np.load("/scratch/niwri/alltracker_prod/wrapexp/ss/regions_gt.npz"); names = [str(n) for n in R["names"]]; vl = R["vert_label"]; print(names)
pt = lambda n: mean[vl == names.index(n)]
# split eyes / ears into the two sides along the head's left-right axis (symmetry axis: the axis with the largest extent among the two non-vertical ones is guessed by the eye-pair separation)
E = pt("eyes"); ax = int(np.argmax(np.ptp(E, 0))); xs = E[:, ax]; thr = np.median(xs); eyeA, eyeB = E[xs > thr].mean(0), E[xs <= thr].mean(0)
Ear = pt("ears"); earA, earB = Ear[Ear[:, ax] > mean[:, ax].mean()].mean(0), Ear[Ear[:, ax] <= mean[:, ax].mean()].mean(0)
T3 = {"eyeA": eyeA, "eyeB": eyeB, "nose": pt("nose").mean(0), "mouth": pt("mouth").mean(0), "earA": earA, "earB": earB}; print("axis", ax, {k: np.round(v, 0).tolist() for k, v in T3.items()})
def project(V, p):
    rv = cv2.Rodrigues(p[:3])[0]; X = V @ rv.T; w = 1 + p[6] * (X[:, 2] - X[:, 2].mean()) / ZS
    return np.stack([p[3] * X[:, 0] / w + p[4], -p[3] * X[:, 1] / w + p[5]], 1)
HULL = np.zeros_like(sil); cv2.fillConvexPoly(HULL, cv2.convexHull(np.stack(np.nonzero(sil)[::-1], 1).astype(np.int32)), 1); HULL = cv2.dilate(HULL, np.ones((9, 9), np.uint8))
def mask_of(p):
    xy = project(mean, p); rv = cv2.Rodrigues(p[:3])[0]; n = np.cross(mean[F[:, 1]] - mean[F[:, 0]], mean[F[:, 2]] - mean[F[:, 0]]) @ rv.T; vis = sgn * n[:, 2] > 0
    m = np.zeros((256, 256), np.uint8); pts = np.round(xy).astype(np.int32)
    cv2.fillPoly(m, pts[F[vis]], 1)
    return m
def pts_err(p, flip):
    P = project(np.stack([T3[k] for k in ("eyeA", "eyeB", "nose", "mouth", "earA")]), p); ex = sorted(eyes2d, key=lambda c: c[0])
    eA, eB = (ex[1], ex[0]) if flip else (ex[0], ex[1]); earT = max(zip(ear2d, ea), key=lambda t: t[1])[0]
    Q = np.array([eA, eB, nose2d[0], mouth2d[0], earT]); return np.linalg.norm(P - Q, axis=1)
def loss(p, flip, w):
    m = mask_of(p); iou = (m & sil).sum() / max(((m & HULL) | sil).sum(), 1); return (1 - iou) + w * np.mean(np.minimum(pts_err(p, flip), 60) ** 2) / 256 ** 2 * 100
best = None
for flip in (0, 1):
    for yaw in (-0.2, 0.0, 0.2):
        for pitch in (0.0,):
            p = p0.copy(); p[1] += yaw; p[0] += pitch
            for w in (6.0, 3.0):
                p = minimize(loss, p, args=(flip, w), method="Powell", options=dict(maxiter=1500, xtol=1e-3, ftol=1e-5)).x
            l = loss(p, flip, 3.0)
            if best is None or l < best[0]: best = (l, p, flip); print("flip", flip, "yaw", yaw, "pitch", pitch, "loss %.3f" % l, "pt err px", np.round(pts_err(p, flip), 1).tolist(), flush=True)
l, p, flip = best; m = mask_of(p); print("final hull IoU %.3f" % ((m & sil).sum() / ((m & HULL) | sil).sum()), "point errors (256 px)", np.round(pts_err(p, flip), 1).tolist())
json.dump(dict(loss=l, p=p.tolist(), sgn=sgn), open(D + "/camera_fit.json", "w"))
vis = np.zeros((256, 256, 3), np.uint8); vis[..., 1] = sil * 255; vis[..., 2] = m * 255; cv2.imwrite(D + "/fit_overlay.png", cv2.resize(vis, (512, 512), interpolation=cv2.INTER_NEAREST))
