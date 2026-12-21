"""
extract_pedestrian.py  (Member 3 tool)

Cut ONE walking person out of a clip: YOLOv8 finds and tracks the people, SAM 2 cuts the chosen person out frame by
frame. Output: transparent PNGs (full frame size, so his position is kept) -> feed them to tools.add_pedestrian.

    pip install ultralytics            # one time (downloads yolov8n.pt and sam2.1_b.pt on first use)

    # 1. see who is detected (writes <out>/candidates.jpg with the track numbers, cuts nothing)
    python -m tools.extract_pedestrian --video clip.mp4 --start-time 2 --end-time 5 --out ped_raw --list

    # 2. cut out the person that stands at x=0.62, y=0.70 (fractions of the picture) in the first frame
    python -m tools.extract_pedestrian --video clip.mp4 --start-time 2 --end-time 5 --out ped_raw --pick 0.62,0.70
    #    ... or the track number from step 1:   --track-id 4

    # 3. check ped_raw/*.png by eye, then add him to the library
    python -m tools.add_pedestrian --src ped_raw --id adult_man_001 ...

Notes
  * SAM 2 is prompted with the tracked YOLO box in EVERY frame (no video-memory propagation), so a lost track or a
    neighbour overlapping him can still give a wrong mask: always look at the pictures (see the flags in add_pedestrian).
  * Pick a clip where he walks side-on for 2-4 s and nobody walks in front of him.
  * Use the dataset only within its license / data-use terms (documentation/pedestrian_library.md, section 6).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from common.errors import PipelineError


# ------------------------------------------------------------------ pure helpers (unit-tested without any model)
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_target(dets, W, H, point=None, track_id=None):
    """dets: list of (track_id, (x1, y1, x2, y2)). Choose the person: by track id, or the SMALLEST box that contains
    the point (fractions of the picture), or, with no choice given, the largest box."""
    if not dets:
        raise PipelineError("No person detected in the first frame. Try another --start-time or a larger model.")
    if track_id is not None:
        for t, b in dets:
            if t == track_id:
                return t, b
        raise PipelineError(f"Track {track_id} is not in the first frame. Run with --list to see the numbers.")
    if point is not None:
        px, py = point[0] * W, point[1] * H
        hit = [(t, b) for t, b in dets if b[0] <= px <= b[2] and b[1] <= py <= b[3]]
        if not hit:
            raise PipelineError(f"No person at x={point[0]}, y={point[1]} in the first frame. Run with --list.")
        return min(hit, key=lambda d: (d[1][2] - d[1][0]) * (d[1][3] - d[1][1]))
    return max(dets, key=lambda d: (d[1][2] - d[1][0]) * (d[1][3] - d[1][1]))


def follow(dets, track_id, prev_box, min_iou=0.3):
    """The target in this frame: same track id, else (the tracker lost him) the box that overlaps the previous one
    most. Returns (track_id, box) or None."""
    for t, b in dets:
        if t == track_id:
            return t, b
    best = max(((iou(prev_box, b), t, b) for t, b in dets), default=None)
    if best and best[0] >= min_iou:
        return best[1], best[2]
    return None


def largest_blob(mask):
    """Keep only the largest connected region of a boolean mask (drops pieces of neighbours / background)."""
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


def to_rgba(frame, mask):
    a = (largest_blob(mask) * 255).astype(np.uint8)
    a = cv2.GaussianBlur(a, (3, 3), 0)
    return np.dstack([frame, a])


# ------------------------------------------------------------------ model wrappers (need ultralytics)
def _load_models(yolo_name, sam_name, device):
    try:
        from ultralytics import SAM, YOLO
    except ImportError:
        raise PipelineError("This tool needs the package ultralytics: pip install ultralytics")
    yolo, sam = YOLO(yolo_name), SAM(sam_name)

    def detect(frame):
        r = yolo.track(frame, persist=True, classes=[0], verbose=False, device=device or None)[0]
        out = []
        if r.boxes is not None and len(r.boxes):
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else list(range(-1, -1 - len(r.boxes), -1))
            for t, b in zip(ids, r.boxes.xyxy.tolist()):
                out.append((int(t), tuple(float(v) for v in b)))
        return out

    def segment(frame, box):
        r = sam(frame, bboxes=[list(box)], verbose=False, device=device or None)[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None
        m = r.masks.data[0].cpu().numpy() > 0.5
        if m.shape != frame.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        return m

    return detect, segment


# ------------------------------------------------------------------ main work
def extract(frames, detect, segment, out_dir, point=None, track_id=None, list_only=False, log=print):
    """frames: list of BGR pictures. detect(frame) -> [(id, box)], segment(frame, box) -> bool mask or None."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape[:2]
    first = detect(frames[0])
    if list_only:
        img = frames[0].copy()
        for t, b in first:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), 2)
            cv2.putText(img, f"#{t}", (int(b[0]), max(18, int(b[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)
        cv2.imwrite(str(out / "candidates.jpg"), img)
        return {"candidates": [{"track_id": t, "box": [round(v) for v in b]} for t, b in first], "written": 0}

    tid, box = pick_target(first, W, H, point, track_id)
    log(f"Following track #{tid}")
    written, lost, empty = 0, None, 0
    for i, frame in enumerate(frames):
        dets = first if i == 0 else detect(frame)
        hit = (tid, box) if i == 0 else follow(dets, tid, box)
        if hit is None:
            lost = i
            log(f"Track lost at picture {i}: stopped. Use the {written} pictures so far or pick a shorter clip.")
            break
        tid, box = hit
        m = segment(frame, box)
        if m is None or m.sum() < 400:
            empty += 1
            continue
        cv2.imwrite(str(out / f"frame_{written:05d}.png"), to_rgba(frame, m))
        written += 1
    return {"track_id": tid, "written": written, "lost_at": lost, "empty_masks": empty}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start-time", type=float, default=0.0)
    ap.add_argument("--end-time", type=float, required=True)
    ap.add_argument("--out", required=True, help="folder for the transparent PNGs")
    ap.add_argument("--list", action="store_true", help="only show the detected people (candidates.jpg)")
    ap.add_argument("--pick", help="x,y of the person in the first frame, fractions of the picture, e.g. 0.62,0.70")
    ap.add_argument("--track-id", type=int)
    ap.add_argument("--yolo", default="yolov8n.pt")
    ap.add_argument("--sam", default="sam2.1_b.pt")
    ap.add_argument("--device", default="")
    ap.add_argument("--max-width", type=int, default=0, help="shrink the pictures to this width (0 = original)")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Error: cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(a.start_time * fps)))
    n = int(round((a.end_time - a.start_time) * fps))
    frames = []
    for _ in range(max(n, 0)):
        ok, f = cap.read()
        if not ok:
            break
        if a.max_width and f.shape[1] > a.max_width:
            s = a.max_width / f.shape[1]
            f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    if not frames:
        sys.exit("Error: no frames read. Check --start-time / --end-time against the video length.")
    point = None
    if a.pick:
        try:
            point = tuple(float(v) for v in a.pick.split(","))
            assert len(point) == 2
        except (ValueError, AssertionError):
            sys.exit("Error: --pick must look like 0.62,0.70")
    try:
        detect, segment = _load_models(a.yolo, a.sam, a.device)
        res = extract(frames, detect, segment, a.out, point, a.track_id, a.list)
    except PipelineError as e:
        sys.exit(f"Error: {e}")
    if a.list:
        print("People in the first frame:", json.dumps(res["candidates"]))
        print(f"Picture with the numbers: {Path(a.out) / 'candidates.jpg'}")
        return
    (Path(a.out) / "extraction_info.json").write_text(json.dumps(
        dict(video=Path(a.video).name, start_time=a.start_time, end_time=a.end_time, fps=fps,
             first_frame=int(round(a.start_time * fps)), **res), indent=2))
    print(f"Wrote {res['written']} transparent pictures to {a.out} "
          f"({res['empty_masks']} without a usable mask). Check them, then run tools.add_pedestrian.")


if __name__ == "__main__":
    main()
