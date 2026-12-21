"""Pedestrian pictures -> a walk-cycle sprite list (Member 3).

Accepts a ZIP or folder of transparent PNGs (from the SAM 2 + YOLO notebook) or of JPG/PNG pictures on a plain
background (the background colour is detected from the picture edges and removed)."""
import re
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from common.errors import PipelineError


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def key_background(bgr, bg=None, tol=(22, 55)):
    """Make an alpha channel for a JPG whose background is one flat colour. Returns None if it is not flat."""
    h, w = bgr.shape[:2]
    k = max(4, min(h, w) // 50)
    if bg is None:
        corners = [bgr[:k, :k], bgr[:k, -k:], bgr[-k:, :k], bgr[-k:, -k:]]
        cols = [np.median(c.reshape(-1, 3), axis=0) for c in corners]
        bg = np.median(cols, axis=0)
        if max(float(np.abs(c - bg).max()) for c in cols) > 25:
            return None
    d = np.sqrt(((bgr.astype(np.float32) - np.asarray(bg, np.float32)) ** 2).sum(axis=2))
    return (np.clip((d - tol[0]) / (tol[1] - tol[0]), 0, 1) * 255).astype(np.uint8)


def fill_holes(m):
    """Fill background-coloured areas that are enclosed by the person (dark clothes on a black background)."""
    inv = (1 - m).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    border = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    holes = (inv == 1) & ~np.isin(lab, list(border))
    m = m.copy()
    m[holes] = 1
    return m


def clean_alpha(a, fill=False):
    """Remove tiny specks, close pin-holes, shave 1 px of halo, then feather the edge."""
    m = (a > 127).astype(np.uint8)
    if fill:
        m = fill_holes(m)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:                                    # drop specks, keep every real body part (head, arm, bag)
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(areas >= 0.02 * areas.max())
        m = np.isin(lab, keep).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=1)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)


def decontaminate(bgr, alpha, px=2):
    """Edge pixels of a cut-out still carry the old background colour (green or black fringe).
    Replace them with colours spread outwards from the solid inside of the person."""
    inner = cv2.erode((alpha > 0.95).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))
    ring = (alpha > 0.01) & (inner == 0)
    if inner.sum() < 50 or not ring.any():
        return bgr
    col = bgr.astype(np.float32)
    known = inner.astype(bool)
    for _ in range(px + 4):
        kn = known.astype(np.float32)
        num = cv2.blur(col * kn[..., None], (3, 3))
        den = cv2.blur(kn, (3, 3))
        new = num / np.maximum(den, 1e-3)[..., None]
        fill = (~known) & (den > 0.05)
        col[fill] = new[fill]
        known |= fill
    out = bgr.copy()
    out[ring] = np.clip(col[ring], 0, 255).astype(np.uint8)
    return out


def load_sprites(src, flip=False, bg_color=None, warn=None):
    warn = warn or (lambda msg: None)
    src = Path(src)
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name).resolve()
        with zipfile.ZipFile(src) as z:
            for mem in z.infolist():
                tgt = (root / mem.filename).resolve()
                if tgt != root and root not in tgt.parents:
                    raise PipelineError("The pedestrian ZIP contains an unsafe file path. Re-create the ZIP.")
            z.extractall(tmp.name)
        folder = Path(tmp.name)
    else:
        folder = src
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    if folder.is_file():                                   # a single picture (the old placeholder mode)
        paths = [folder] if folder.suffix.lower() in exts else []
    else:
        paths = sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts
                        and not p.name.startswith("._") and "__MACOSX" not in p.parts],
                       key=lambda p: natural_key(p.name))
    if not paths:
        raise PipelineError(f"No image files found in {src}")
    raw, bad_bg = [], 0
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if im.shape[2] == 4:
            bgr_full, a_full, keyed = im[..., :3], im[..., 3], False
        else:
            a_full = key_background(im, bg_color)
            if a_full is None:
                bad_bg += 1
                continue
            bgr_full, keyed = im, True
        x, y, w, h = cv2.boundingRect((a_full > 127).astype(np.uint8))
        if w * h < 400:                      # empty / tiny mask
            continue
        pad = 6
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(im.shape[1], x + w + pad), min(im.shape[0], y + h + pad)
        crop = bgr_full[y0:y1, x0:x1]
        alpha = clean_alpha(a_full[y0:y1, x0:x1], fill=keyed)
        bx, by, bw, bh = cv2.boundingRect((alpha > 0.5).astype(np.uint8))
        if bw * bh < 400:
            continue
        rows = alpha[by + int(0.1 * bh): by + int(0.6 * bh)]          # head..waist: stable centre line
        cols = np.arange(alpha.shape[1], dtype=np.float32)
        tx = float((rows.sum(0) * cols).sum() / max(rows.sum(), 1e-3))
        raw.append(dict(bgr=decontaminate(crop, alpha), alpha=alpha, cx0=x0, cy0=y0,
                        top=y0 + by, bottom=y0 + by + bh, tx=x0 + tx, h=bh))
    if tmp:
        tmp.cleanup()
    n = len(raw)
    if n < 1:
        if bad_bg:
            raise PipelineError(
                f"{bad_bg} of the images are JPG/PNG photos without transparency and without a plain one-colour "
                "background, so the person cannot be cut out automatically. Either set the colour with "
                "the bg_color option (black, white, or r,g,b), or use the transparent PNGs from notebook cell 6.")
        raise PipelineError("No usable pedestrian images were found (empty masks?). Check the ZIP / folder.")
    if bad_bg:
        warn(f"{bad_bg} pedestrian image(s) skipped (background not a flat colour)")

    heights = np.array([r["h"] for r in raw], float)
    href = float(np.median(heights))
    # smooth height (people slowly get bigger/smaller in the source clip) -> constant scale per cycle
    hs = np.array([np.median(heights[max(0, i - 7): i + 8]) for i in range(n)])
    bottoms = np.array([r["bottom"] for r in raw], float)
    # ground line: the source person may have walked towards/away from the camera, so remove that drift
    # (moving average over ~half a second), then put the standing foot on the line (85th percentile of the swing)
    w_ = 15 if n >= 15 else (n if n % 2 else n - 1)
    w_ = max(3, w_)
    trend = np.convolve(np.pad(bottoms, w_ // 2, mode="edge"), np.ones(w_) / w_, mode="valid")[:n]
    roll_bottom = trend + float(np.percentile(bottoms - trend, 85))
    txs = np.array([r["tx"] for r in raw], float)
    pad_ = np.pad(txs, 2, mode="edge")
    tx_s = np.convolve(pad_, np.ones(5) / 5, mode="valid")

    sprites = []
    for i, r in enumerate(raw):
        bgr, alpha = r["bgr"], r["alpha"]
        ax = tx_s[i] - r["cx0"]
        ay = roll_bottom[i] - r["cy0"]
        if flip:
            bgr, alpha = bgr[:, ::-1].copy(), alpha[:, ::-1].copy()
            ax = alpha.shape[1] - ax
        sprites.append(dict(bgr=bgr, alpha=alpha, ax=float(ax), ay=float(ay), norm=href / hs[i]))
    return sprites, href


def find_loop_length(sprites, href):
    """Choose where to wrap the walk cycle: the later frame that looks most like frame 0."""
    n = len(sprites)
    if n < 16:
        return n

    def small(sp):
        s = 96.0 / href * sp["norm"]
        a = cv2.resize(sp["alpha"], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        c = cv2.resize(sp["bgr"], (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        canvas = np.zeros((160, 160, 4), np.float32)
        ox, oy = int(80 - sp["ax"] * s), int(120 - sp["ay"] * s)
        h, w = a.shape
        ys, xs = max(0, oy), max(0, ox)
        ye, xe = min(160, oy + h), min(160, ox + w)
        if ye > ys and xe > xs:
            sub = (slice(ys - oy, ye - oy), slice(xs - ox, xe - ox))
            canvas[ys:ye, xs:xe, :3] = c[sub] * a[sub][..., None]
            canvas[ys:ye, xs:xe, 3] = a[sub]
        return canvas

    S = [small(s) for s in sprites]
    lo = max(8, n // 3)
    d = [float(np.abs(S[j] - S[0]).mean() + 0.5 * np.abs(S[j - 1] - S[0]).mean()) for j in range(lo, n)]
    return lo + int(np.argmin(d))


def _small_render(sp, href, size=48):
    """The sprite on a small canvas, feet at the bottom centre, premultiplied (used to compare poses)."""
    s = 36.0 / href * sp["norm"]
    a = cv2.resize(sp["alpha"], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    c = cv2.resize(sp["bgr"], (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    canvas = np.zeros((size, size, 4), np.float32)
    ox, oy = int(size / 2 - sp["ax"] * s), int(size * 0.8 - sp["ay"] * s)
    h, w = a.shape
    ys, xs = max(0, oy), max(0, ox)
    ye, xe = min(size, oy + h), min(size, ox + w)
    if ye > ys and xe > xs:
        sub = (slice(ys - oy, ye - oy), slice(xs - ox, xe - ox))
        canvas[ys:ye, xs:xe, :3] = c[sub] * a[sub][..., None]
        canvas[ys:ye, xs:xe, 3] = a[sub]
    return canvas.ravel()


def best_loop(sprites, href):
    """The part of the pictures that loops best: returns (start, length).

    A real walk contains moments that do not repeat (a hand to the face, looking around). Looping the whole
    clip repeats those gestures again and again and the picture pops at every wrap. So we look for the stretch
    [start, start+length) whose end matches its start AND that repeats itself in the following frames (a true
    walking cycle)."""
    n = len(sprites)
    if n < 16:
        return 0, n
    X = np.stack([_small_render(sp, href) for sp in sprites]).astype(np.float32)
    sq = (X ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)) / np.sqrt(X.shape[1])   # pose distances
    lmin = max(8, n // 10)
    best, best_score = None, None
    for L in range(lmin, n):
        d = np.diagonal(D, offset=L)                      # d[a] = D[a, a+L]: does frame a+L look like frame a?
        csum = np.concatenate([[0.0], np.cumsum(d)])
        for a in range(0, n - L):
            m = min(L, n - L - a)                         # how many frames of the NEXT cycle we can compare
            if m < max(3, L // 2):
                continue
            periodic = (csum[a + m] - csum[a]) / m        # frame a+i vs a+L+i: is the walk really periodic?
            score = d[a] + periodic + 0.002 * abs(L - 2 * lmin)       # (tiny tie-break towards ~2*lmin frames)
            if best_score is None or score < best_score:
                best, best_score = (a, L), score
    if best is None:                                      # too short to check periodicity: closure only
        d = [D[0, j] for j in range(lmin, n)]
        return 0, lmin + int(np.argmin(d))
    return best


def blend_sprites(sa, sb, w):
    """(1-w)*sa + w*sb, with both pictures aligned on their feet anchors."""
    left = max(sa["ax"], sb["ax"])
    right = max(sa["alpha"].shape[1] - sa["ax"], sb["alpha"].shape[1] - sb["ax"])
    up = max(sa["ay"], sb["ay"])
    down = max(sa["alpha"].shape[0] - sa["ay"], sb["alpha"].shape[0] - sb["ay"])
    Wc, Hc = int(np.ceil(left + right)) + 1, int(np.ceil(up + down)) + 1
    pm = np.zeros((Hc, Wc, 3), np.float32)
    al = np.zeros((Hc, Wc), np.float32)
    for sp, wt in ((sa, 1 - w), (sb, w)):
        ox, oy = int(round(left - sp["ax"])), int(round(up - sp["ay"]))
        h, ww = sp["alpha"].shape
        a = sp["alpha"]
        pm[oy:oy + h, ox:ox + ww] += wt * (sp["bgr"].astype(np.float32) * a[..., None])
        al[oy:oy + h, ox:ox + ww] += wt * a
    bgr = np.clip(pm / np.maximum(al[..., None], 1e-3), 0, 255).astype(np.uint8)
    return dict(bgr=bgr, alpha=np.clip(al, 0, 1), ax=float(left), ay=float(up),
                norm=(1 - w) * sa["norm"] + w * sb["norm"])


def make_loop(sprites, a, L, fade_frames=4):
    """The looping list of pictures: sprites[a:a+L], with the last few frames cross-faded into the first ones,
    so that the wrap from the end back to the start is smooth (no pop)."""
    seg = sprites[a:a + L]
    m = min(fade_frames, L // 4)
    if m < 2:
        return list(seg)
    out = []
    for j in range(m, L):                                 # start after the faded-in part
        if j >= L - m:
            w = (j - (L - m) + 1) / (m + 1)
            out.append(blend_sprites(seg[j], seg[j - (L - m)], w))
        else:
            out.append(seg[j])
    return out


def estimate_steps(sprites, loop_n):
    """How many steps (one leg forward) the looped walk cycle contains: the body is widest once per step."""
    w = []
    for sp in sprites[:loop_n]:
        x, y, bw, bh = cv2.boundingRect((sp["alpha"] > 0.5).astype(np.uint8))
        w.append(bw / max(bh, 1))
    w = np.array(w, float)
    if len(w) < 4:
        return 2
    wc = np.convolve(np.pad(w, 1, mode="wrap"), [0.25, 0.5, 0.25], mode="valid")
    thr = wc.mean() + 0.2 * (wc.max() - wc.mean())
    peaks, last = [], -10
    for i in range(len(wc)):
        if wc[i] >= thr and wc[i] > wc[i - 1] and wc[i] >= wc[(i + 1) % len(wc)] and i - last >= 3:
            peaks.append(i)
            last = i
    return max(1, len(peaks))
