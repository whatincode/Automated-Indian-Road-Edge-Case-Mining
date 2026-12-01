"""Pedestrian insertion stage (Member 3).
Version 1: one static placeholder pedestrian on every frame."""
import argparse
import json
import shutil
from pathlib import Path

import cv2

from common.common import PipelineError, frame_name, job_dir
from common.status import stage_status
from modules.pedestrian_insertion.compositing import paste_sprite

STAGE_FOLDER = "05_pedestrians"


def run(job_id: str, input_dir: str, options: dict, progress=None) -> dict:
    job = job_dir(job_id)
    in_dir = Path(input_dir)

    meta_path = job / "01_frames" / "metadata.json"
    if not meta_path.exists():
        raise PipelineError(f"metadata.json not found at {meta_path}. Run frame extraction first.")
    with open(meta_path) as f:
        meta = json.load(f)
    total = meta["total_frames"]

    frames = sorted(in_dir.glob("frame_*.png"))
    expected = [frame_name(i) for i in range(total)]
    if [p.name for p in frames] != expected:
        raise PipelineError(
            f"{in_dir} has {len(frames)} frames but metadata says {total} "
            f"(names must be frame_00000.png ...). Check the previous stage finished."
        )

    # settings, as fractions of the frame (0 to 1) so they work at any resolution
    sprite_path = options.get("sprite", "assets/pedestrians/placeholder_01.png")
    x_frac = options.get("x", 0.58)         # feet position, left to right
    y_frac = options.get("y", 0.66)         # feet position, top to bottom
    h_frac = options.get("height", 0.27)    # person height as a share of frame height

    sprite = cv2.imread(sprite_path, cv2.IMREAD_UNCHANGED)
    if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4:
        raise PipelineError(f"Pedestrian image {sprite_path} is missing or has no transparency (needs an RGBA PNG).")

    tmp = job / (STAGE_FOLDER + ".tmp")
    final = job / STAGE_FOLDER
    for p in (tmp, final):
        if p.exists():
            shutil.rmtree(p)
    tmp.mkdir(parents=True)

    with stage_status(job, "pedestrians") as report:
        for i, src in enumerate(frames):
            frame = cv2.imread(str(src))
            H, W = frame.shape[:2]
            frame = paste_sprite(frame, sprite, W * x_frac, H * y_frac, H * h_frac)
            cv2.imwrite(str(tmp / src.name), frame)
            report(i + 1, total)
            if progress:
                progress(i + 1, total)

    tmp.rename(final)
    (final / "DONE").write_text("")

    return {"status": "ok", "output_dir": str(final), "frames": total, "warnings": []}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--input", default=None, help="default: the job's 01_frames")
    ap.add_argument("--sprite", default=None, help="path to a pedestrian PNG")
    ap.add_argument("--x", type=float, default=None, help="feet position, fraction of width")
    ap.add_argument("--y", type=float, default=None, help="feet position, fraction of height")
    ap.add_argument("--height", type=float, default=None, help="person height, fraction of frame height")
    a = ap.parse_args()
    src = a.input or str(job_dir(a.job) / "01_frames")
    opts = {}
    if a.sprite:
        opts["sprite"] = a.sprite
    if a.x is not None:
        opts["x"] = a.x
    if a.y is not None:
        opts["y"] = a.y
    if a.height is not None:
        opts["height"] = a.height
    print(run(a.job, src, opts))