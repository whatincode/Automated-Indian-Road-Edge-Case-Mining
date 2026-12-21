"""Insert an automatically placed pedestrian into EVERY video of a folder: no clicking, no heights.

    python -m tools.batch_pedestrian --folder C:\\Dashcam --sprite pedestrian.zip
    python -m tools.batch_pedestrian --folder C:\\Dashcam --sprite pedestrian.zip --start 5 --seconds 12 --appear 2

Per video: cut a short clip -> extract frames -> measure the horizon -> auto path (random per video) with perspective
height -> export. Results: <out>/results/<video>_ped.mp4 and <out>/batch_report.csv. Re-running skips finished videos.
Use the website (Pedestrian Studio) for the few videos where you want to place him yourself."""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path

from common.errors import PipelineError
from common.paths import job_dir
from modules.pedestrian_insertion.pedestrian_insertion import run as insert
from modules.video_processing import frame_extraction, video_export
from modules.video_processing.video_preprocessing import ALLOWED_EXT
from tools.batch_process import cut_clip

FIELDS = ["file", "status", "horizon", "path", "seconds_on_screen", "note"]


def one(src, a, out, n):
    job = re.sub(r"[^A-Za-z0-9_-]+", "_", src.stem)[:60] or f"video{n}"
    clip = cut_clip(src, out / "clips" / f"{job}.mp4", a.start, a.seconds, a.width)
    frame_extraction.run_extraction(clip, job, width=a.width)
    res = insert(job, str(job_dir(job) / "01_frames"),
                 {"sprite": a.sprite, "auto_path": True, "seed": a.seed + n, "start_time": a.appear,
                  "duration": a.walk, "size": a.size, "shadow": 0.2, "foot_offset": 0.05})
    ex = video_export.run(job, None, {"quality": a.quality})
    shutil.copy2(ex["output_file"], out / "results" / f"{job}_ped.mp4")
    info = json.loads((Path(res["output_dir"]) / "pedestrian_info.json").read_text("utf-8"))
    shutil.rmtree(job_dir(job), ignore_errors=True)
    secs = round(info["frames_with_pedestrian"] / ex["verification"]["fps"], 1)
    return {"status": "ok", "horizon": info["horizon_row"], "path": " ".join(f"{v:.3f}" for v in info["path"]),
            "seconds_on_screen": secs, "note": "; ".join(w for w in res["warnings"] + ex["warnings"] if "switched on" not in w)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="folder with the original videos")
    ap.add_argument("--sprite", required=True, help="ZIP / folder of pedestrian pictures, or one transparent PNG")
    ap.add_argument("--out", default="data/batch_ped", help="where results go")
    ap.add_argument("--start", type=float, default=0, help="start second of the clip")
    ap.add_argument("--seconds", type=float, default=12, help="clip length")
    ap.add_argument("--appear", type=float, default=1.0, help="second of the clip when he appears")
    ap.add_argument("--walk", type=float, default=4.0, help="how long the walk takes (s)")
    ap.add_argument("--size", type=float, default=1.2, help="person height / camera height")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=1, help="first random seed (video n uses seed + n)")
    ap.add_argument("--quality", choices=list(video_export.PRESETS), default="preview")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("clips", "results"):
        (out / d).mkdir(parents=True, exist_ok=True)
    videos = [p for p in sorted(Path(a.folder).iterdir()) if p.suffix.lower() in ALLOWED_EXT]
    videos = videos[:a.limit] if a.limit else videos
    if not videos:
        raise SystemExit("No video files found in that folder.")
    rows = []
    for n, src in enumerate(videos, 1):
        print(f"[{n}/{len(videos)}] {src.name} ... ", end="", flush=True)
        row = {k: "" for k in FIELDS}
        row["file"] = src.name
        try:
            row.update(one(src, a, out, n))
        except PipelineError as e:
            row.update(status="FAILED", note=str(e)[-250:])
        except Exception as e:  # noqa: BLE001  (one bad file never stops the batch)
            row.update(status="FAILED", note=f"{type(e).__name__}: {e}"[-250:])
        rows.append(row)
        print(row["status"] + (f"  ({row['note']})" if row["note"] else ""))
    with open(out / "batch_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\nFinished: {ok}/{len(rows)} fine. Videos: {out / 'results'}   Report: {out / 'batch_report.csv'}")


if __name__ == "__main__":
    main()
