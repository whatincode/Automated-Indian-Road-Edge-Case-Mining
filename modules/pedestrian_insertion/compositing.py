"""Compositing helpers for the pedestrian stage (Member 3).

Alpha blending uses premultiplied colours, so cut-outs get no dark/white halo when they are resized.
Extras that make the person look like he belongs in the scene: lighting match, soft ground shadow,
camera-style softness and grain, horizontal motion blur, and occlusion by nearer vehicles/people."""
import math

import cv2
import numpy as np

def path_state(u, p0, p1, h0, h1):
    """Position and pixel height at time-progress u (0..1). Constant GROUND speed under perspective: the distance
    Z ~ 1/height grows linearly with time, so 1/height is interpolated (not the height itself)."""
    if abs(h1 - h0) < 1e-3 * max(h0, 1):
        s, h = u, h0
    else:
        h = 1.0 / (1.0 / h0 + u * (1.0 / h1 - 1.0 / h0))
        s = (h - h0) / (h1 - h0)
    return p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]), h


def auto_horizon(paths, H, pairs=6, default=0.47):
    """Horizon row (pixels) of a forward-driving dashcam = the focus of expansion of the optical flow (the point all
    static scenery flows away from). Uses `pairs` frame pairs spread over the list `paths`, RANSAC line fit, median.
    Returns default * H when the car is not moving or the estimate is not trustworthy."""
    rng, est = np.random.default_rng(0), []
    n = len(paths)
    gap = max(1, min(4, n // 10))
    for i in np.linspace(0, max(0, n - 1 - gap), pairs).astype(int) if n > gap else []:
        a, b = cv2.imread(str(paths[i]), 0), cv2.imread(str(paths[i + gap]), 0)
        if a is None or b is None:
            continue
        sc = min(1.0, 640.0 / a.shape[1])
        a, b = (cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) for g in (a, b))
        m = np.zeros_like(a)
        m[: int(0.72 * a.shape[0])] = 255                                  # not the bonnet / overlay
        p0 = cv2.goodFeaturesToTrack(a, 500, 0.01, 8, mask=m)
        if p0 is None or len(p0) < 30:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.ravel() == 1
        P, F = p0.reshape(-1, 2)[ok], (p1 - p0).reshape(-1, 2)[ok]
        mv = np.linalg.norm(F, axis=1) > 0.6                               # scenery that really moves
        P, F = P[mv], F[mv]
        if len(P) < 30:
            continue
        # a static point (x,y) with flow (u,v) satisfies  v*fx - u*fy = x*v - y*u   (flow points away from (fx,fy))
        A, r = np.stack([F[:, 1], -F[:, 0]], 1), P[:, 0] * F[:, 1] - P[:, 1] * F[:, 0]
        nrm = np.linalg.norm(F, axis=1)
        best = None
        for _ in range(150):
            j = rng.choice(len(P), 2, replace=False)
            try:
                s = np.linalg.solve(A[j], r[j])
            except np.linalg.LinAlgError:
                continue
            inl = np.abs(A @ s - r) / nrm < 3.0
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is not None and best.sum() >= 0.35 * len(P):
            s = np.linalg.lstsq(A[best], r[best], rcond=None)[0]
            est.append(s[1] / sc)
    if len(est) >= max(2, pairs // 3):
        yh = float(np.median(est))
        if 0.25 * H <= yh <= 0.65 * H:
            return yh
    return default * H


def lab_stats_sprites(sprites):
    vals = []
    for sp in sprites[:: max(1, len(sprites) // 10)]:
        m = sp["alpha"] > 0.6
        if m.sum() < 50:
            continue
        lab = cv2.cvtColor(sp["bgr"].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        vals.append(lab[m])
    v = np.concatenate(vals)
    return v.mean(0), v.std(0)


def lab_stats_bg(frame, pts, hts):
    vals = []
    H, W = frame.shape[:2]
    for (x, y), h in zip(pts, hts):
        x0, x1 = int(max(0, x - h * 0.8)), int(min(W, x + h * 0.8))
        y0, y1 = int(max(0, y - h * 0.9)), int(min(H, y + h * 0.1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        patch = cv2.resize(frame[y0:y1, x0:x1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(patch.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        vals.append(lab.reshape(-1, 3))
    if not vals:
        return None
    v = np.concatenate(vals)
    return v.mean(0), v.std(0)


def make_color_xf(sp_stats, bg_stats, strength):
    """Gain/shift in Lab so the pedestrian's lighting resembles the scene around it (partial, never full)."""
    if bg_stats is None or strength <= 0:
        return None
    (ms, ss), (mb, sb) = sp_stats, bg_stats
    gainL = 1 + strength * (float(np.clip(sb[0] / max(ss[0], 1e-3), 0.75, 1.3)) - 1)
    shiftL = float(np.clip(strength * (mb[0] - ms[0]), -30, 30))
    shiftA = float(np.clip(0.4 * strength * (mb[1] - ms[1]), -8, 8))
    shiftB = float(np.clip(0.4 * strength * (mb[2] - ms[2]), -8, 8))
    return dict(mL=float(ms[0]), gainL=gainL, shiftL=shiftL, shiftA=shiftA, shiftB=shiftB)


def render_sprite(sp, scale, color_xf, blur, noise, speed_px, rng):
    """Return premultiplied BGR (float32), alpha (float32), anchor (ax, ay) in the returned image."""
    h0, w0 = sp["alpha"].shape
    nw, nh = max(2, int(round(w0 * scale))), max(2, int(round(h0 * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    pm = sp["bgr"].astype(np.float32) / 255 * sp["alpha"][..., None]
    pm = cv2.resize(pm, (nw, nh), interpolation=interp)
    a = cv2.resize(sp["alpha"], (nw, nh), interpolation=interp)
    col = np.clip(pm / np.maximum(a[..., None], 1e-3), 0, 1)
    if color_xf:
        lab = cv2.cvtColor(col, cv2.COLOR_BGR2LAB)
        lab[..., 0] = (lab[..., 0] - color_xf["mL"]) * color_xf["gainL"] + color_xf["mL"] + color_xf["shiftL"]
        lab[..., 1] += color_xf["shiftA"]
        lab[..., 2] += color_xf["shiftB"]
        lab[..., 0] = np.clip(lab[..., 0], 0, 100)
        col = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1)
    pm = col * a[..., None]
    pad = 4 + int(speed_px * 0.5)
    pm = cv2.copyMakeBorder(pm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    a = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    L = int(speed_px * 0.5)                                       # ~180 degree shutter horizontal blur
    if L >= 2:
        k = np.ones((1, L), np.float32) / L
        pm = cv2.filter2D(pm, -1, k)
        a = cv2.filter2D(a, -1, k)
    if blur > 0:
        pm = cv2.GaussianBlur(pm, (0, 0), blur)
        a = cv2.GaussianBlur(a, (0, 0), blur)
    if noise > 0:
        pm = pm + rng.normal(0, noise / 255, pm.shape).astype(np.float32) * a[..., None]
    return pm, np.clip(a, 0, 1), sp["ax"] * scale + pad, sp["ay"] * scale + pad


def draw_shadow(frame, px, py, h, strength, dx, occ=None):
    if strength <= 0:
        return
    H, W = frame.shape[:2]
    rx, ry = 0.24 * h + abs(dx) * h * 0.5, 0.05 * h
    cx = px + dx * h * 0.5
    x0, x1 = int(max(0, cx - 2 * rx)), int(min(W, cx + 2 * rx))
    y0, y1 = int(max(0, py - 3 * ry)), int(min(H, py + 3 * ry))
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.ellipse(m, (int(cx - x0), int(py - y0)), (max(1, int(rx)), max(1, int(ry))), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.025 * h))
    if occ is not None:
        m = m * (1 - occ[y0:y1, x0:x1])
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    roi *= (1 - strength * m)[..., None]
    frame[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def composite(frame, pm, a, ax, ay, px, py, occ=None, gain=1.0):
    """Alpha-blend a premultiplied sprite so that its anchor lands on (px, py). Returns (box, visible_fraction)."""
    H, W = frame.shape[:2]
    h, w = a.shape
    x0, y0 = int(round(px - ax)), int(round(py - ay))
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    ys, xs = (a > 0.5), None
    bx, by, bw, bh = cv2.boundingRect(ys.astype(np.uint8))
    full_box = (x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh)
    if fx1 <= fx0 or fy1 <= fy0:
        return None, 0.0
    sub = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
    a_sub, pm_sub = a[sub], pm[sub]
    if occ is not None:                                  # something nearer to the camera is in front of the person
        keep = 1 - occ[fy0:fy1, fx0:fx1]
        a_sub, pm_sub = a_sub * keep, pm_sub * keep[..., None]
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32) / 255
    out = roi * (1 - gain * a_sub[..., None]) + gain * pm_sub
    frame[fy0:fy1, fx0:fx1] = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    vb = cv2.boundingRect((a_sub > 0.5).astype(np.uint8))      # box of what is really visible (after occlusion)
    if vb[2] == 0 or vb[3] == 0:
        return None, 0.0
    vis_box = (fx0 + vb[0], fy0 + vb[1], fx0 + vb[0] + vb[2], fy0 + vb[1] + vb[3])
    full_area = max(1, int((a > 0.5).sum()))
    return vis_box, float((a_sub > 0.5).sum()) / full_area * gain


OCC_CLASSES = [0, 1, 2, 3, 5, 7]      # person, bicycle, car, motorcycle, bus, truck (COCO ids)


def occluder_mask(seg_model, frame, feet_y, h, imgsz, device):
    """Full-frame float mask (0..1) of objects that are nearer than the pedestrian: an object counts as nearer
    when its lowest point (where it touches the road) is lower in the image than the pedestrian's feet."""
    r = seg_model.predict(frame, imgsz=imgsz, conf=0.25, classes=OCC_CLASSES, verbose=False,
                          device=device if device else None)[0]
    if r.masks is None:
        return None
    H, W = frame.shape[:2]
    occ = np.zeros((H, W), np.uint8)
    any_ = False
    for poly in r.masks.xy:
        if len(poly) < 3:
            continue
        if float(poly[:, 1].max()) > feet_y + 0.02 * h:
            cv2.fillPoly(occ, [np.round(poly).astype(np.int32)], 255)
            any_ = True
    if not any_:
        return None
    occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(occ.astype(np.float32) / 255, (0, 0), 1.2)


class CamTracker:
    """Cumulative similarity transform start-frame -> current frame, from tracked background features."""
    def __init__(self, first_bgr):
        H, W = first_bgr.shape[:2]
        self.sc = min(1.0, 960.0 / W)
        self.S = np.diag([self.sc, self.sc, 1.0])
        self.prev = self._gray(first_bgr)
        h, w = self.prev.shape
        self.mask = np.full((h, w), 255, np.uint8)
        self.mask[int(0.72 * h):] = 0                      # bonnet + timestamp/GPS overlay
        self.M = np.eye(3)

    def _gray(self, bgr):
        return cv2.cvtColor(cv2.resize(bgr, None, fx=self.sc, fy=self.sc, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)

    def update(self, bgr):
        g = self._gray(bgr)
        p0 = cv2.goodFeaturesToTrack(self.prev, 400, 0.01, 8, mask=self.mask)
        if p0 is not None and len(p0) >= 20:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            if ok.sum() >= 15:
                A, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None:
                    T = np.vstack([A, [0, 0, 1]])
                    self.M = np.linalg.inv(self.S) @ T @ self.S @ self.M
        self.prev = g
        return self.M


class GroundTracker:
    """Follows the ROAD SURFACE while the car drives.

    It tracks features on the road band (between the horizon and the bonnet) from frame to frame, fits a
    homography (the exact motion of a flat plane) and accumulates it. A point on the ground chosen in the first
    frame of the walk can then be projected into every later frame: position and size follow the car's motion,
    so the pedestrian stays where he is on the road (the car drives towards/past him) instead of being stuck
    to the screen."""

    def __init__(self, first_bgr, horizon_y):
        self.H, self.W = first_bgr.shape[:2]
        self.sc = min(1.0, 960.0 / self.W)
        self.S = np.diag([self.sc, self.sc, 1.0])
        self.prev = self._gray(first_bgr)
        h_s, w_s = self.prev.shape
        self.mask = np.zeros((h_s, w_s), np.uint8)
        top = int((horizon_y + 0.06 * self.H) * self.sc)
        self.mask[top:int(0.78 * self.H * self.sc), :] = 255      # road band: below horizon, above the bonnet
        self.M = np.eye(3)
        self.horizon_y = float(horizon_y)
        self.lost = 0

    def _gray(self, bgr):
        return cv2.cvtColor(cv2.resize(bgr, None, fx=self.sc, fy=self.sc, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)

    def update(self, bgr):
        g = self._gray(bgr)
        p0 = cv2.goodFeaturesToTrack(self.prev, 500, 0.005, 6, mask=self.mask)
        done = False
        if p0 is not None and len(p0) >= 25:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            if ok.sum() >= 25:
                Hs, inl = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 3.0)
                if Hs is not None and inl is not None and int(inl.sum()) >= 20:
                    self.M = np.linalg.inv(self.S) @ Hs @ self.S @ self.M
                    done = True
        self.lost = 0 if done else self.lost + 1
        self.prev = g
        return self.M

    def _pt(self, x, y):
        v = self.M @ np.array([x, y, 1.0])
        if abs(v[2]) < 1e-9:
            return None
        return v[0] / v[2], v[1] / v[2]

    def project(self, x, y, h, M=None):
        """Ground point (x, y) and person height h, given in the FIRST frame, -> (x, y, h) in the current frame,
        or None if he is behind the camera / above the horizon. M: use this accumulated homography instead of
        the tracker's current one (for frames tracked earlier)."""
        saved = self.M
        if M is not None:
            self.M = M
        try:
            return self._project(x, y, h)
        finally:
            self.M = saved

    def _project(self, x, y, h):
        p = self._pt(x, y)
        a, b = self._pt(0.0, self.horizon_y), self._pt(float(self.W), self.horizon_y)
        if p is None or a is None or b is None:
            return None
        xt, yt = p
        yh = a[1] if abs(b[0] - a[0]) < 1e-6 else a[1] + (b[1] - a[1]) * (xt - a[0]) / (b[0] - a[0])
        d0, d1 = y - self.horizon_y, yt - yh
        if d0 < 0.02 * self.H or d1 <= 0:
            return None
        return xt, yt, h * d1 / d0                           # height grows with distance below the horizon


def smooth_track(raw, half=3):
    """Remove frame-to-frame jitter (tracking noise) from the projected path.
    raw: list of (x, y, height) or None per frame. Local straight-line fit over +-half frames, so a steady
    approach is not distorted; None entries stay None."""
    n = len(raw)
    arr = np.full((n, 3), np.nan)
    for i, r in enumerate(raw):
        if r is not None:
            arr[i] = (r[0], r[1], math.log(max(r[2], 1e-3)))
    out = arr.copy()
    for i in range(n):
        if np.isnan(arr[i, 0]):
            continue
        idx = [j for j in range(max(0, i - half), min(n, i + half + 1)) if not np.isnan(arr[j, 0])]
        if len(idx) >= 3:
            t = np.array(idx, float) - i
            A = np.stack([np.ones_like(t), t], 1)
            for c in range(3):
                coef, *_ = np.linalg.lstsq(A, arr[idx, c], rcond=None)
                out[i, c] = coef[0]
    return [None if np.isnan(out[i, 0]) else (float(out[i, 0]), float(out[i, 1]), float(math.exp(out[i, 2])))
            for i in range(n)]


def road_flow(a_bgr, b_bgr, horizon_y):
    """Median motion (in pixels at 960 px width) of road-surface features between two frames.
    About 0 for a parked car, several pixels for a car that is driving."""
    H, W = a_bgr.shape[:2]
    sc = min(1.0, 960.0 / W)

    def gray(im):
        return cv2.cvtColor(cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    ga, gb = gray(a_bgr), gray(b_bgr)
    mask = np.zeros_like(ga)
    mask[int((horizon_y + 0.06 * H) * sc):int(0.78 * H * sc), :] = 255
    p0 = cv2.goodFeaturesToTrack(ga, 300, 0.005, 6, mask=mask)
    if p0 is None or len(p0) < 20:
        return 0.0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 15:
        return 0.0
    return float(np.median(np.linalg.norm((p1 - p0)[ok].reshape(-1, 2), axis=1)))


def estimate_horizon(p0, h0, p1, h1, H, default=0.47):
    """Horizon row (pixels). A person is taller the lower his feet are below the horizon (h ~ y - y_horizon), so two
    different heights at two different rows fix it; otherwise a typical dashcam value is used."""
    if abs(h1 - h0) > 0.05 * h0 and abs(p1[1] - p0[1]) > 0.03 * H:
        yh = (h1 * p0[1] - h0 * p1[1]) / (h1 - h0)
        if 0.15 * H <= yh <= min(p0[1], p1[1]) - 0.02 * H:
            return float(yh)
    return default * H


def paste_sprite(frame, sprite_bgra, x_feet, y_feet, height_px):
    """Blend one BGRA picture onto a BGR frame (kept for the old single-placeholder mode and for other modules).
    The picture's bottom-centre (the feet) lands on (x_feet, y_feet)."""
    height_px = int(round(height_px))
    if height_px < 2:
        return frame
    scale = height_px / sprite_bgra.shape[0]
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    new_w = max(1, int(round(sprite_bgra.shape[1] * scale)))
    alpha = sprite_bgra[..., 3].astype(np.float32) / 255.0
    pm = sprite_bgra[..., :3].astype(np.float32) / 255.0 * alpha[..., None]          # premultiplied: no halo
    pm = cv2.resize(pm, (new_w, height_px), interpolation=interp)
    a = cv2.resize(alpha, (new_w, height_px), interpolation=interp)
    composite(frame, pm, np.clip(a, 0, 1), new_w / 2.0, float(height_px), x_feet, y_feet)
    return frame
