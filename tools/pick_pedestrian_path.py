"""
pick_pedestrian_path.py  (Member 3 tool)

Click the walking path on a frame of a job and get the pedestrian options (as fractions of the frame, which is
what the pedestrian stage wants). A window opens: click START feet, START head, END feet, END head, then any key.

    python -m tools.pick_pedestrian_path --job demo --time 3
"""
import argparse
import json
import sys

import cv2

from common.common import frame_name, job_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True)
    ap.add_argument("--time", type=float, default=0.0, help="second of the video to show")
    a = ap.parse_args()
    job = job_dir(a.job)
    meta = json.loads((job / "01_frames" / "metadata.json").read_text())
    idx = min(meta["total_frames"] - 1, max(0, int(round(a.time * meta["fps"]))))
    frame = cv2.imread(str(job / "01_frames" / frame_name(idx)))
    if frame is None:
        raise SystemExit("Cannot read the frame. Run frame extraction first.")
    H, W = frame.shape[:2]
    sc = min(1.0, 1400.0 / W, 800.0 / H)
    disp = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    labels = ["1: START feet (on the road)", "2: START head top", "3: END feet", "4: END head top"]
    pts = []

    def redraw():
        img = disp.copy()
        for x, y in pts:
            cv2.circle(img, (int(x * sc), int(y * sc)), 5, (0, 255, 255), -1)
        msg = "Click " + labels[len(pts)] + "  (u = undo, q = quit)" if len(pts) < 4 else "Done. Press any key."
        cv2.putText(img, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("pick", img)

    def cb(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / sc, y / sc))
            redraw()

    cv2.namedWindow("pick")
    cv2.setMouseCallback("pick", cb)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
            redraw()
        if k == ord("q"):
            sys.exit("Cancelled")
        if len(pts) == 4 and k != 255:
            break
    cv2.destroyAllWindows()
    (sx, sy), (hx, hy), (ex, ey), (ehx, ehy) = pts
    opts = dict(x=round(sx / W, 4), y=round(sy / H, 4), height=round(abs(sy - hy) / H, 4),
                end_x=round(ex / W, 4), end_y=round(ey / H, 4), end_height=round(abs(ey - ehy) / H, 4),
                start_time=a.time)
    print("\nOptions dictionary for run(...):\n", json.dumps(opts))
    print("\nCommand line:\n python -m modules.pedestrian_insertion.pedestrian_insertion --job", a.job,
          "--sprite YOUR.zip", "--x", opts["x"], "--y", opts["y"], "--height", opts["height"],
          "--end-x", opts["end_x"], "--end-y", opts["end_y"], "--end-height", opts["end_height"],
          "--start-time", a.time, "--duration 5")


if __name__ == "__main__":
    main()
