"""Pick a clear moment for the walk (Member 3): nothing at the pedestrian's depth in his way, camera steady.

Needs the optional package ultralytics (YOLO). Works on the extracted frames, so it fits the pipeline contract."""
import cv2
import numpy as np

from common.errors import PipelineError
from modules.pedestrian_insertion.compositing import OCC_CLASSES, path_state


def find_clear_window(frame_paths, fps, W, H, f_ref, p0, h0, p1, h1, duration, *, yolo_model="yolov8n.pt",
                      imgsz=960, device="", search_from=0.0, search_to=0.0, steady_tol=0.03, log=None):
    """Return the start frame, nearest to f_ref, where the walk is clear. Path/heights are in frame pixels.
    Raises PipelineError if the camera moves in every possible window."""
    log = log or (lambda msg: None)
    try:
        from ultralytics import YOLO
    except ImportError:
        raise PipelineError("auto_window needs the package ultralytics: pip install ultralytics")
    total = len(frame_paths)
    model = YOLO(yolo_model)
    step = max(1, int(round(fps / 5)))                              # 5 looks per second
    dur_f = int(round(duration * fps))
    lo = max(0, int(round(search_from * fps)))
    hi = min(total - 1, int(round(search_to * fps)) if search_to else total - 1)
    log(f"looking for a clear moment between {lo / fps:.1f}s and {hi / fps:.1f}s")
    sc_det = min(1.0, 1280.0 / W)
    sc_g = 480.0 / W
    samples, prev, cum = [], None, np.zeros(2)
    first = f_ref - ((f_ref - lo) // step) * step                   # sample grid that contains f_ref
    for fi in range(max(lo, first), hi + 1, step):
        fr = cv2.imread(str(frame_paths[fi]))
        if fr is None:
            continue
        g = cv2.cvtColor(cv2.resize(fr, None, fx=sc_g, fy=sc_g, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g)
            cum = cum + np.array([dx, dy]) / sc_g
        prev = g
        small = cv2.resize(fr, None, fx=sc_det, fy=sc_det, interpolation=cv2.INTER_AREA) if sc_det < 1 else fr
        r = model.predict(small, imgsz=imgsz, conf=0.3, classes=OCC_CLASSES, verbose=False,
                          device=device if device else None)[0]
        boxes = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy() / sc_det
            cls = r.boxes.cls.cpu().numpy()
            boxes = [(tuple(b), int(c)) for b, c in zip(xyxy, cls)]
        samples.append(dict(f=fi, cum=cum.copy(), boxes=boxes))
    if not samples:
        raise PipelineError("auto_window could not read the frames.")
    ref = min(samples, key=lambda x: abs(x["f"] - f_ref))
    tol = steady_tol * W
    asp = 0.5

    def person_box(u):
        x, y, h = path_state(u, p0, p1, h0, h1)
        m = 0.15 * h
        return (x - asp * h / 2 - m, y - h - m, x + asp * h / 2 + m, y + m), y, h

    def conflicts(s0):
        win = [x for x in samples if s0["f"] <= x["f"] <= s0["f"] + dur_f]
        if len(win) < 3:
            return None
        bad, moved = 0, False
        for x in win:
            u = (x["f"] - s0["f"]) / max(1, dur_f)
            b, feet, h = person_box(u)
            if np.hypot(*(x["cum"] - ref["cum"])) > tol:
                moved = True
            for (bx, c) in x["boxes"]:
                inter = max(0, min(b[2], bx[2]) - max(b[0], bx[0])) * max(0, min(b[3], bx[3]) - max(b[1], bx[1]))
                if inter > 0 and bx[3] >= feet - 0.1 * h:                 # at his depth, or nearer: in his way
                    bad += 1
                    break
        return bad, moved

    cands = []
    for s0 in samples:
        if s0["f"] + dur_f > hi:
            break
        res = conflicts(s0)
        if res:
            cands.append((s0["f"], res[0], res[1]))
    clear = [c for c in cands if c[1] == 0 and not c[2]]
    if clear:
        best = min(clear, key=lambda c: abs(c[0] - f_ref))
        log(f"clear window found: starts at {best[0] / fps:.2f}s (asked for {f_ref / fps:.2f}s)")
        return best[0]
    steady = [c for c in cands if not c[2]]
    if not steady:
        raise PipelineError(
            "The camera moves in every window of this length, so the chosen path would not stay on the road. "
            "Use a shorter 'duration', a stretch where the car is slow or stopped, or turn auto_window off.")
    best = min(steady, key=lambda c: (c[1], abs(c[0] - f_ref)))
    log(f"WARNING: no completely clear window; using {best[0] / fps:.2f}s where {best[1]} look(s) are blocked")
    return best[0]
