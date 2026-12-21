"""Perspective and ground-plane helpers for pedestrian insertion (Member 3).

Pinhole camera, level road, horizon at row y_h (pixels, y grows downwards). A person whose feet touch the road at
row y_f is

    height_px = K * (y_f - y_h)          K = person height / camera height  (a constant of the scene)
    depth Z   ~ 1 / (y_f - y_h)          (relative only; metres need a calibrated camera)

So a person is TALLER the lower his feet are in the picture. (The team document writes H = K / (y_f - y_h); that
is the formula for the relative DEPTH, not for the pixel height. This module uses the corrected form, which is also
what `compositing.estimate_horizon` already assumes.)

Everything here is relative. It does not give metres. It only needs: the horizon row, and the pixel height of the
person at ONE feet row (this fixes K). Then the height at any other feet row follows.

Command line (prints the options for pedestrian_insertion, all as fractions of the frame):

    python -m modules.pedestrian_insertion.perspective --horizon 0.47 \
        --x 0.57 --y 0.655 --height 0.20 --end-x 0.95 --end-y 0.635
"""
import argparse
import math

import numpy as np

from common.errors import PipelineError


def horizon_from_two_heights(y0, h0, y1, h1):
    """Horizon row from two people (or one person at two places): h = K (y - yh)  ->  yh = (h1*y0 - h0*y1) / (h1 - h0).
    Returns None when the two heights are too alike to give a stable answer."""
    if abs(h1 - h0) < 0.05 * max(h0, 1e-9):
        return None
    return (h1 * y0 - h0 * y1) / (h1 - h0)


def scale_constant(y_feet, h_px, y_horizon):
    """K from one known person: his pixel height h_px with feet at row y_feet."""
    d = y_feet - y_horizon
    if d <= 0:
        raise PipelineError("The feet must be BELOW the horizon line (a larger y than the horizon). "
                            "Check --horizon and the feet position.")
    return h_px / d


def height_at(y_feet, y_horizon, K):
    """Pixel height of the person when his feet are at row y_feet (0 at or above the horizon)."""
    return K * max(y_feet - y_horizon, 0.0)


def relative_depth(y_feet, y_horizon):
    """Relative distance from the camera (bigger = farther). Only ratios mean anything."""
    return 1.0 / max(y_feet - y_horizon, 1e-9)


def ground_path(p0, p1, y_horizon, K, n, cx=None):
    """n points (x, y, height_px) of a walk at CONSTANT GROUND SPEED from feet p0 to feet p1.

    Constant speed on the road is not constant speed in the picture: the person moves faster across the picture
    (and grows faster) when he is near the camera. We interpolate straight in ground coordinates
    (lateral X = (x-cx)/(y-yh), depth Z = 1/(y-yh)) and project back, so scale and position stay consistent.
    cx is the image centre column (default: the mean of the two x values: only the shape of the path matters)."""
    if n < 1:
        return []
    cx = (p0[0] + p1[0]) / 2.0 if cx is None else cx
    d0, d1 = p0[1] - y_horizon, p1[1] - y_horizon
    if d0 <= 0 or d1 <= 0:
        raise PipelineError("Both feet positions must be below the horizon line.")
    X0, X1 = (p0[0] - cx) / d0, (p1[0] - cx) / d1
    Z0, Z1 = 1.0 / d0, 1.0 / d1
    out = []
    for i in range(n):
        u = i / max(n - 1, 1)
        X, Z = X0 + u * (X1 - X0), Z0 + u * (Z1 - Z0)
        d = 1.0 / Z
        out.append((cx + X * d, y_horizon + d, K * d))
    return out


def smooth_series(values, half=3):
    """Moving average with edge padding; removes jitter from a per-frame scale or position series
    but keeps the slow trend. half=3 -> 7-frame window."""
    v = np.asarray(values, float)
    if len(v) < 3 or half < 1:
        return v
    half = min(half, (len(v) - 1) // 2) or 1
    pad = np.pad(v, half, mode="edge")
    return np.convolve(pad, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")


def auto_path(horizon, size, aspect, rng, seconds=4.0, speed=0.8, near=0.10):
    """A plausible crossing with no clicking. All values are fractions of the frame (horizon = row of the horizon,
    size = K, aspect = width / height). He starts up the road (about `near` of the frame height tall, so a driving car
    still has time to reach him), walks sideways at `speed` body heights per second, in a random direction.
    Returns the options x, y, end_x, end_y."""
    y0 = min(horizon + near / max(size, 1e-6), 0.76)
    y1 = min(y0 + rng.uniform(-0.01, 0.01), 0.78)
    h = size * (y0 - horizon)                                    # his height (fraction of frame height)
    half = speed * seconds * h / aspect / 2                      # half the walk length, fraction of frame width
    cx, d = 0.5 + rng.uniform(-0.05, 0.05), 1 if rng.random() < 0.5 else -1
    return {"x": cx - d * half, "y": y0, "end_x": cx + d * half, "end_y": y1}


def plan_walk(horizon, x, y, height, end_x, end_y, end_height=None):
    """All inputs are fractions of the frame. Returns a dict with the perspective-consistent end_height (fraction),
    K, and a note if the end_height you gave disagrees with the perspective by more than 10 %."""
    K = scale_constant(y, height, horizon)
    h1 = height_at(end_y, horizon, K)
    if h1 <= 0:
        raise PipelineError("The end feet are on or above the horizon: the pedestrian would have no height there.")
    note = None
    if end_height is not None and abs(end_height - h1) > 0.10 * h1:
        note = (f"end_height {end_height:.3f} disagrees with perspective ({h1:.3f}) by "
                f"{abs(end_height - h1) / h1 * 100:.0f} %: the feet or the head were clicked in the wrong place, "
                f"or the horizon is wrong.")
    return {"K": K, "end_height": h1, "horizon": horizon, "note": note}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=float, default=0.47, help="horizon row, fraction of frame height (default 0.47)")
    ap.add_argument("--x", type=float, required=True, help="START feet x, fraction of width")
    ap.add_argument("--y", type=float, required=True, help="START feet y, fraction of height")
    ap.add_argument("--height", type=float, required=True, help="person height at the start, fraction of frame height")
    ap.add_argument("--end-x", type=float, required=True)
    ap.add_argument("--end-y", type=float, required=True)
    ap.add_argument("--end-height", type=float, help="optional: your own end height, to be checked")
    a = ap.parse_args()
    try:
        r = plan_walk(a.horizon, a.x, a.y, a.height, a.end_x, a.end_y, a.end_height)
    except PipelineError as e:
        raise SystemExit(f"Error: {e}")
    print(f"horizon = {r['horizon']:.3f}   K = {r['K']:.3f} (height / (feet row - horizon row))")
    print(f"end_height from perspective = {r['end_height']:.4f}")
    if r["note"]:
        print("WARNING:", r["note"])
    print("\nUse these options:\n"
          f"  --x {a.x} --y {a.y} --height {a.height} --end-x {a.end_x} --end-y {a.end_y} "
          f"--end-height {r['end_height']:.4f}")
    if math.isclose(a.y, a.end_y, abs_tol=1e-6):
        print("(same feet row at both ends: he walks across at constant size)")


if __name__ == "__main__":
    main()
