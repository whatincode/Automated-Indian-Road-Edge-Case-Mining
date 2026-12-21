"""
verify_pedestrian_detection.py  (Member 3 tool)

Checks that the inserted pedestrian is found by a YOLO person detector. It compares the detector's person boxes
with the ground-truth box saved by the pedestrian stage (05_pedestrians/annotations.csv), frame by frame, and
runs the same test on the ORIGINAL frames (01_frames) to show that the detections come from the inserted person.

    python -m tools.verify_pedestrian_detection --job demo
    python -m tools.verify_pedestrian_detection --job demo --model yolov8m.pt --stride 3 --out documentation/pedestrian_detection_report.md

Needs:  pip install ultralytics
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from common.common import job_dir
from common.errors import PipelineError


def iou(a, b):
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def read_annotations(job):
    path = Path(job) / "05_pedestrians" / "annotations.csv"
    if not (Path(job) / "05_pedestrians" / "DONE").exists() or not path.exists():
        raise PipelineError(f"No finished 05_pedestrians/annotations.csv in {job}. Run the pedestrian stage first.")
    with open(path, newline="") as f:
        return [{k: (int(v) if k == "frame" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def check_frames(model, folder, rows, imgsz, conf, iou_thr, device, keep_samples=0):
    """Run the detector on the frames listed in rows. Returns per-frame results and a few annotated samples."""
    results, samples = [], {}
    pick = set(np.linspace(0, len(rows) - 1, min(keep_samples, len(rows))).astype(int).tolist()) if keep_samples else set()
    for k, gt in enumerate(rows):
        fr = cv2.imread(str(Path(folder) / f"frame_{gt['frame']:05d}.png"))
        if fr is None:
            continue
        box = (gt["x1"], gt["y1"], gt["x2"], gt["y2"])
        r = model.predict(fr, imgsz=imgsz, conf=0.05, classes=[0], verbose=False, device=device or None)[0]
        best_iou, best_conf, best_box = 0.0, 0.0, None
        for b in (r.boxes if r.boxes is not None else []):
            xy = b.xyxy[0].cpu().numpy().tolist()
            i = iou(xy, box)
            if i > best_iou:
                best_iou, best_conf, best_box = i, float(b.conf[0]), xy
        results.append(dict(frame=gt["frame"], iou=round(best_iou, 3), conf=round(best_conf, 3),
                            detected=bool(best_iou >= iou_thr and best_conf >= conf)))
        if k in pick:
            img = fr.copy()
            t = max(2, fr.shape[1] // 600)
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), t)
            if best_box:
                cv2.rectangle(img, tuple(int(v) for v in best_box[:2]), tuple(int(v) for v in best_box[2:]), (0, 0, 255), t)
            samples[gt["frame"]] = img
    return results, samples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence to count as detected")
    ap.add_argument("--iou", type=float, default=0.5, help="minimum overlap with the ground-truth box")
    ap.add_argument("--min-visible", type=float, default=0.7, help="only frames where this share of him is visible")
    ap.add_argument("--stride", type=int, default=1, help="test every Nth frame (faster on a computer without GPU)")
    ap.add_argument("--device", default="")
    ap.add_argument("--out", default=None, help="report file (default: <job>/05_pedestrians/detection_report.md)")
    a = ap.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed:  pip install ultralytics")
    job = job_dir(a.job)
    try:
        rows = [r for r in read_annotations(job) if r["vis"] >= a.min_visible][:: max(1, a.stride)]
    except PipelineError as e:
        raise SystemExit(f"Error: {e}")
    if not rows:
        raise SystemExit("No frames where the pedestrian is sufficiently visible.")
    model = YOLO(a.model)
    print(f"Testing {len(rows)} frames with {a.model} ...")
    after, samples = check_frames(model, job / "05_pedestrians", rows, a.imgsz, a.conf, a.iou, a.device, keep_samples=6)
    before, _ = check_frames(model, job / "01_frames", rows, a.imgsz, a.conf, a.iou, a.device)
    det = [r for r in after if r["detected"]]
    streak = worst = 0
    for r in after:
        streak = 0 if r["detected"] else streak + 1
        worst = max(worst, streak)
    n = len(after)
    rate = len(det) / n if n else 0.0
    md = ["# Pedestrian detection check", "",
          f"Job `{a.job}`. Model `{a.model}` (imgsz {a.imgsz}), person class, confidence >= {a.conf}, "
          f"overlap (IoU) >= {a.iou} with the inserted pedestrian's ground-truth box. "
          f"Frames where >= {int(a.min_visible * 100)}% of him is visible, every {a.stride} frame(s).", "",
          "| Metric | Value |", "|---|---|",
          f"| Frames tested | {n} |", f"| Frames where he was detected | {len(det)} |",
          f"| Detection rate | {rate * 100:.1f}% |",
          f"| Mean confidence (detected frames) | {np.mean([r['conf'] for r in det]) if det else 0:.3f} |",
          f"| Mean IoU (detected frames) | {np.mean([r['iou'] for r in det]) if det else 0:.3f} |",
          f"| Longest run of missed frames | {worst} |",
          f"| Matches in the ORIGINAL frames at the same boxes | {sum(r['detected'] for r in before)} |", ""]
    out = Path(a.out) if a.out else job / "05_pedestrians" / "detection_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    sdir = out.parent / "detection_samples"
    sdir.mkdir(exist_ok=True)
    for fi, img in samples.items():
        sc = min(1.0, 1280 / img.shape[1])
        cv2.imwrite(str(sdir / f"frame_{fi:05d}.jpg"), cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))
    (out.parent / "detection_report.json").write_text(json.dumps(dict(rate=rate, per_frame=after), indent=1))
    print("\n".join(md))
    print("Report:", out)


if __name__ == "__main__":
    main()
