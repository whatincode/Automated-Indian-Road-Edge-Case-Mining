"""Pedestrian insertion stage (Member 3).

Walks an extracted pedestrian (transparent PNGs from the SAM 2 + YOLO notebook, or pictures on a plain
background) across the road in the video:

  * the walk cycle is looped and played at a natural pace for his walking speed,
  * he is scaled with perspective along the path, gets a ground shadow, lighting match, camera softness/grain,
  * optional: draw nearer vehicles/people in front of him (occlude), choose a clear moment automatically
    (auto_window), follow a moving camera (track_camera),
  * a ground-truth box per frame is saved (annotations.csv) so a YOLO check can be run on the result.

Old behaviour is kept: with a single picture and no end point he just stands at (x, y) in every frame.

Contract (documentation/data_contract.md): reads frame_*.png from input_dir + 01_frames/metadata.json,
writes 05_pedestrians/ with the SAME frame names and count, then a DONE file.
"""
import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from common.errors import PipelineError
from common.common import frame_name, job_dir, write_json_atomic
from common.status import log, stage_status
from common.utils import safe_rename, safe_rmtree
from modules.pedestrian_insertion.compositing import (
    GroundTracker, auto_horizon, composite, draw_shadow, lab_stats_bg, lab_stats_sprites, make_color_xf,
    occluder_mask, path_state, render_sprite, road_flow, smooth_track)
from modules.pedestrian_insertion.perspective import auto_path
from modules.pedestrian_insertion.sprites import best_loop, estimate_steps, load_sprites, make_loop

STAGE_FOLDER = "05_pedestrians"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPRITE = "assets/pedestrians/placeholder_01.png"

DEFAULTS = {
    "sprite": DEFAULT_SPRITE,        # ZIP / folder of pictures, or one RGBA PNG
    "x": 0.58, "y": 0.66,            # feet at the START of the walk, fraction of frame width / height
    "end_x": None, "end_y": None,    # feet at the END of the walk; None = he just stands at (x, y)
    "size": 1.2,                     # PERSPECTIVE: person height / camera height. His height is then always
                                     #   size * (feet row - horizon row), so nobody has to click or type a height
    "height": None,                  # optional: his height at the start (fraction of frame height); sets `size`
    "end_height": None,              # ignored (computed from perspective); only accepted for old commands
    "auto_path": False,              # no clicking: a plausible crossing is chosen (random per `seed`)
    "start_time": 0.0,               # seconds into the video when he appears
    "duration": None,                # seconds he is on screen (default: 6 s when walking, whole video when standing)
    "flip": False,                   # mirror the pictures (if he faces the wrong way)
    "bg_color": "auto",              # plain background of JPG pictures: auto, black, white or "r,g,b"
    "cadence": 0.0,                  # steps per second (0 = automatic from his walking speed)
    "sprite_fps": None,              # force the playback rate of the pictures (default: automatic)
    "color_match": 0.6, "shadow": 0.35, "shadow_dx": 0.0, "blur": 0.7, "noise": 1.5,
    "fade": None,                    # seconds of fade in/out (default 0.3 when walking, 0 when standing)
    "foot_offset": 0.0,              # fraction of his height; + moves him down (fixes floating feet)
    "track_camera": None,            # the car is MOVING: keep him on the road. None = decide automatically, True/False = force
    "horizon_y": None,               # horizon row as a fraction of frame height (default: measured from the video)
    "hood_y": 0.94,                  # with track_camera: hide him below this row (the car's bonnet)
    "auto_distance": False,           # with track_camera: if the car would drive past him too soon, start him farther
                                     #   up the road (but never smaller than min_height at the start)
    "min_height": 0.07,              # auto_distance: smallest start height (fraction of frame height), so he stays
                                     #   big enough to be seen and detected
    "occlude": False,                # draw nearer vehicles/people in front of him (needs ultralytics)
    "seg_model": "yolov8s-seg.pt", "seg_imgsz": 960,
    "auto_window": False,            # choose a clear, steady moment near start_time (needs ultralytics)
    "search_from": 0.0, "search_to": 0.0, "steady_tol": 0.03,
    "yolo_model": "yolov8n.pt", "imgsz": 960, "device": "",
    "seed": 7,
    "preview_only": False,           # only write <job>/05_pedestrians_preview.jpg (check the placement first)
}


def _parse_bg(value):
    v = str(value).strip().lower()
    if v == "auto":
        return None
    if v in ("black", "white"):
        return (0, 0, 0) if v == "black" else (255, 255, 255)
    try:
        r, g, b = (float(t) for t in v.split(","))
    except ValueError:
        raise PipelineError(f"bg_color must be auto, black, white or r,g,b (for example 0,255,0). Got: {value!r}")
    return (b, g, r)


def _resolve_sprite(path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    q = REPO_ROOT / p
    if q.exists():
        return q
    raise PipelineError(f"Pedestrian pictures not found: {path}. Give a ZIP or folder of pedestrian pictures "
                        f"(or a transparent PNG).")


def _place(src: Path, dst: Path):
    """Frames outside the walk are not touched: hard link (fast, no extra disk), copy if that is not possible."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _preview(frame, sprites, href, loop_n, p0, h0, p1, h1, cxf, o, rng, horizon):
    img = frame.copy()
    W = img.shape[1]
    cv2.line(img, (0, int(horizon)), (W, int(horizon)), (255, 200, 0), 1)
    cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (0, 255, 255), max(2, W // 900))
    for u in (0.0, 0.5, 1.0):
        x, y, h = path_state(u, p0, p1, h0, h1)
        sp = sprites[int(u * (loop_n - 1))]
        pm, a, ax, ay = render_sprite(sp, h / href * sp["norm"], cxf, o["blur"], 0, 0, rng)
        draw_shadow(img, x, y, h, o["shadow"], o["shadow_dx"])
        composite(img, pm, a, ax, ay, x, y)
    return img


def run(job_id: str, input_dir: str, options: dict, progress=None) -> dict:
    options = options or {}
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise PipelineError(f"Unknown pedestrian option(s): {', '.join(sorted(unknown))}. "
                            f"Valid options: {', '.join(sorted(DEFAULTS))}.")
    o = dict(DEFAULTS)
    o.update({k: v for k, v in options.items() if v is not None})
    job = job_dir(job_id)
    in_dir = Path(input_dir)
    warnings = []

    meta_path = job / "01_frames" / "metadata.json"
    if not meta_path.exists():
        raise PipelineError(f"metadata.json not found at {meta_path}. Run frame extraction first.")
    with open(meta_path) as f:
        meta = json.load(f)
    total, fps = meta["total_frames"], float(meta["fps"])
    W, H = int(meta["width"]), int(meta["height"])

    frames = sorted(in_dir.glob("frame_*.png"))
    expected = [frame_name(i) for i in range(total)]
    if [p.name for p in frames] != expected:
        raise PipelineError(
            f"{in_dir} has {len(frames)} frames but metadata says {total} "
            f"(names must be frame_00000.png ...). Check the previous stage finished."
        )
    first = cv2.imread(str(frames[0]))
    if first is None or first.shape[1] != W or first.shape[0] != H:
        got = "unreadable" if first is None else f"{first.shape[1]}x{first.shape[0]}"
        raise PipelineError(f"Frames in {in_dir} are {got} but metadata.json says {W}x{H}. "
                            f"All stages must use the working size from metadata.json.")

    sprite_src = _resolve_sprite(o["sprite"])
    sprites, href = load_sprites(sprite_src, flip=bool(o["flip"]), bg_color=_parse_bg(o["bg_color"]),
                                 warn=warnings.append)
    n_all = len(sprites)
    start_i, length = best_loop(sprites, href)
    sprites = make_loop(sprites, start_i, length, fade_frames=0)                # the walking cycle, wrap cross-faded
    loop_n = len(sprites)
    if n_all >= 16 and length < 0.5 * n_all:
        warnings.append(f"Only {length} of the {n_all} pedestrian pictures form a clean walking cycle; the rest "
                        f"(gestures, turning) is not used.")

    # ---- perspective: horizon row, then height = K * (feet row - horizon row) everywhere ----------------------
    horizon = o["horizon_y"] * H if o["horizon_y"] else auto_horizon(frames, H)
    if o["end_height"]:
        warnings.append("end_height is ignored: his height now follows the perspective (size * (feet row - horizon)).")
    if o["auto_path"]:
        o.update(auto_path(horizon / H, o["size"], W / H, np.random.default_rng(int(o["seed"])), o["duration"] or 4.0))
        o["duration"] = o["duration"] or 4.0
    moving = o["end_x"] is not None or o["end_y"] is not None
    p0 = (o["x"] * W, o["y"] * H)
    p1 = ((o["end_x"] if o["end_x"] is not None else o["x"]) * W,
          (o["end_y"] if o["end_y"] is not None else o["y"]) * H) if moving else p0
    if min(p0[1], p1[1]) - horizon < 0.02 * H:
        raise PipelineError(f"His feet must be clearly BELOW the horizon line (row {horizon / H:.3f} of the frame "
                            f"height); click lower on the road, or set horizon_y.")
    K = o["height"] * H / (p0[1] - horizon) if o["height"] else float(o["size"])
    h0, h1 = K * (p0[1] - horizon), K * (p1[1] - horizon)
    duration = o["duration"] if o["duration"] else (6.0 if moving else None)
    fade = o["fade"] if o["fade"] is not None else (0.3 if moving else 0.0)
    if h0 < 4 or h1 < 4:
        raise PipelineError("He would be smaller than 4 pixels: put his feet lower on the road (or raise size).")

    if o["start_time"] * fps >= total or o["start_time"] < 0:
        raise PipelineError(f"start_time {o['start_time']} s is outside the video (it is {total / fps:.1f} s long).")
    f_start = int(np.clip(round(o["start_time"] * fps), 0, total - 1))
    f_end = total if duration is None else min(total, f_start + int(round(duration * fps)))
    if f_end <= f_start:
        raise PipelineError("The walk has no frames: check start_time and duration against the video length.")

    if o["auto_window"]:
        if not moving:
            raise PipelineError("auto_window needs a walking path: give end_x / end_y as well.")
        if o["track_camera"]:
            raise PipelineError("auto_window and track_camera cannot be combined yet: choose start_time yourself "
                                "when the car is moving (use the preview).")
        from modules.pedestrian_insertion.window import find_clear_window
        f_new = find_clear_window(frames, fps, W, H, f_start, p0, h0, p1, h1, (f_end - f_start) / fps,
                                  yolo_model=o["yolo_model"], imgsz=o["imgsz"], device=o["device"],
                                  search_from=o["search_from"], search_to=o["search_to"],
                                  steady_tol=o["steady_tol"], log=lambda m: log(job, f"[pedestrians] {m}"))
        if f_new != f_start:
            warnings.append(f"auto_window moved the walk from {f_start / fps:.2f}s to {f_new / fps:.2f}s")
        span = f_end - f_start
        f_start, f_end = f_new, min(total, f_new + span)

    # ---- timing of the steps ------------------------------------------------------------------------------
    if not moving:
        sprite_fps = 0.0                                        # standing still: one fixed picture
    elif o["sprite_fps"]:
        sprite_fps = float(o["sprite_fps"])
    else:
        steps = estimate_steps(sprites, loop_n)
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        speed_h = dist / max((h0 + h1) / 2, 1.0) / max((f_end - f_start) / fps, 0.1)    # body heights per second
        cadence = o["cadence"] if o["cadence"] else float(np.clip(speed_h / 0.43, 1.5, 2.5))
        sprite_fps = loop_n * cadence / steps
        if speed_h > 1.3:
            warnings.append("The pedestrian crosses very fast (he would be running): use a longer duration.")

    start_frame = cv2.imread(str(frames[f_start]))
    camera_moving = None
    if o["track_camera"] is None:                                  # decide automatically
        if o["auto_window"] or f_end - f_start < 4:
            o["track_camera"] = False
        else:
            other = cv2.imread(str(frames[min(f_start + 3, f_end - 1)]))
            camera_moving = road_flow(start_frame, other, horizon) > 1.5
            o["track_camera"] = bool(camera_moving)
            if camera_moving:
                warnings.append("The camera is moving (the car is driving): ground tracking was switched on "
                                "automatically, so he stays on the road and the car drives towards him. He is only "
                                "visible while the car approaches; start him far up the road (small, just below "
                                "the horizon) and use a short duration.")
    trk, ground_Ms = None, None
    if o["track_camera"]:
        # follow the road surface once over the whole walk (the render loop below reuses these)
        trk = GroundTracker(start_frame, horizon)
        ground_Ms = [np.eye(3)]
        for j in range(f_start + 1, f_end):
            trk.update(cv2.imread(str(frames[j])))
            ground_Ms.append(trk.M.copy())
        trk.M = np.eye(3)

        def vis_fraction(k):
            xv, ok_n = W / 2.0, 0
            for j, M in enumerate(ground_Ms):
                u = j / max(1, len(ground_Ms) - 1)
                x, y, h = path_state(u, p0, p1, h0, h1)
                pr = trk.project(xv + k * (x - xv), horizon + k * (y - horizon), h * k, M)
                if pr and 0 <= pr[0] <= W and pr[1] <= o["hood_y"] * H and 4 <= pr[2] <= 2.5 * H:
                    ok_n += 1
            return ok_n / len(ground_Ms)

        if o["auto_distance"]:
            k_min = float(np.clip(o["min_height"] * H / max(h0, 1.0), 0.1, 1.0))
            ks = [k for k in (1.0, 0.85, 0.72, 0.6, 0.5, 0.42, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1) if k >= k_min - 1e-9]
            best_k, best_v = 1.0, vis_fraction(1.0)
            if best_v < 0.65:
                for k in ks[1:]:
                    v = vis_fraction(k)
                    if v > best_v:
                        best_k, best_v = k, v
                    if v >= 0.65:
                        best_k, best_v = k, v
                        break
            if best_k < 1.0:
                xv = W / 2.0
                p0 = (xv + best_k * (p0[0] - xv), horizon + best_k * (p0[1] - horizon))
                p1 = (xv + best_k * (p1[0] - xv), horizon + best_k * (p1[1] - horizon))
                h0, h1 = h0 * best_k, h1 * best_k
                warnings.append(f"The car drives at speed, so he was moved farther up the road (about "
                                f"{1 / best_k:.1f}x farther away, never smaller than {o['min_height'] * 100:.0f}% of the "
                                f"frame height) to be on screen for {best_v * 100:.0f}% of the walk. "
                                f"Set auto_distance to false to keep exactly the path you gave.")
    track = None
    if o["track_camera"]:                                        # his position and size in every frame, de-jittered
        raw = []
        for j, M in enumerate(ground_Ms):
            x_, y_, h_ = path_state(j / max(1, f_end - f_start - 1), p0, p1, h0, h1)
            raw.append(trk.project(x_, y_, h_, M))
        track = smooth_track(raw)
    cxf = make_color_xf(lab_stats_sprites(sprites),
                        lab_stats_bg(start_frame, [p0, ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2), p1],
                                     [h0, (h0 + h1) / 2, h1]), float(o["color_match"]))
    rng = np.random.default_rng(int(o["seed"]))

    if o["preview_only"]:
        out = job / "05_pedestrians_preview.jpg"
        cv2.imwrite(str(out), _preview(start_frame, sprites, href, loop_n, p0, h0, p1, h1, cxf, o, rng, horizon),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        return {"status": "ok", "output_dir": str(out), "frames": 0, "warnings": warnings,
                "window": [f_start, f_end]}

    seg_model = None
    if o["occlude"]:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise PipelineError("occlude needs the package ultralytics: pip install ultralytics")
        seg_model = YOLO(o["seg_model"])

    tmp = job / (STAGE_FOLDER + ".tmp")
    final = job / STAGE_FOLDER
    for p in (tmp, final):
        if p.exists():
            safe_rmtree(p)
    tmp.mkdir(parents=True)

    rows, prev_pos, hidden_n = [], None, 0
    with stage_status(job, "pedestrians") as report:
        for i, src in enumerate(frames):
            dst = tmp / src.name
            if i < f_start or i >= f_end:
                _place(src, dst)
            else:
                frame = cv2.imread(str(src))
                u = (i - f_start) / max(1, f_end - f_start - 1)
                x, y, h = path_state(u, p0, p1, h0, h1)
                hh = h
                hidden = False
                if o["track_camera"]:
                    proj = track[i - f_start]
                    if proj is None or proj[1] > o["hood_y"] * H or proj[2] > 2.5 * H:
                        hidden = True                      # passed the car / behind the bonnet / not on the road
                    else:
                        x, y, hh = proj
                local_t = (i - f_start) / fps
                if hidden:
                    hidden_n += 1
                    cv2.imwrite(str(dst), frame)
                    report(i + 1, total)
                    if progress:
                        progress(i + 1, total)
                    continue
                idx = int(round(local_t * sprite_fps)) % loop_n if sprite_fps else 0
                sp = sprites[idx]
                speed = 0.0 if prev_pos is None else math.hypot(x - prev_pos[0], y - prev_pos[1])
                prev_pos = (x, y)
                y = y + o["foot_offset"] * hh
                pm, a, ax, ay = render_sprite(sp, hh / href * sp["norm"], cxf, o["blur"], o["noise"], speed, rng)
                gain = 1.0
                if fade > 0:
                    gain = float(np.clip(min(local_t, (f_end - 1 - i) / fps) / fade, 0, 1))
                occ = occluder_mask(seg_model, frame, y, hh, o["seg_imgsz"], o["device"]) if seg_model else None
                draw_shadow(frame, x, y, hh, o["shadow"] * gain, o["shadow_dx"], occ)
                box, vis = composite(frame, pm, a, ax, ay, x, y, occ, gain)
                if box and box[2] > box[0] and box[3] > box[1]:
                    rows.append(dict(frame=i, time=round(i / fps, 4), x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                                     vis=round(vis, 3), height_px=round(hh, 1)))
                cv2.imwrite(str(dst), frame)
            report(i + 1, total)
            if progress:
                progress(i + 1, total)

    if o["track_camera"] and (f_end - f_start) > 0 and hidden_n > 0.5 * (f_end - f_start):
        warnings.append(f"He is on screen for only {len(rows) / fps:.1f} s of the {(f_end - f_start) / fps:.1f} s walk "
                        f"because the car drives past him. Start him farther up the road (smaller y, height about "
                        f"0.08) or use a shorter duration.")
    with open(tmp / "annotations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "time", "x1", "y1", "x2", "y2", "vis", "height_px"])
        w.writeheader()
        w.writerows(rows)
    info = {"camera_moving_detected": camera_moving, "moving": moving, "horizon_row": round(horizon / H, 4),
            "size": round(K, 4), "path": [o["x"], o["y"], o["end_x"], o["end_y"]], "window_frames": [f_start, f_end], "window_seconds": [f_start / fps, f_end / fps],
            "sprite_count": len(sprites), "loop_frames": loop_n, "sprite_fps": sprite_fps,
            "frames_with_pedestrian": len(rows), "options": {k: o[k] for k in sorted(o)}, "warnings": warnings}
    write_json_atomic(tmp / "pedestrian_info.json", info)
    safe_rename(tmp, final)
    (final / "DONE").write_text("")

    return {"status": "warning" if warnings else "ok", "output_dir": str(final), "frames": total,
            "warnings": warnings, "window": [f_start, f_end], "annotations": str(final / "annotations.csv")}


def _cli():
    ap = argparse.ArgumentParser(description="Insert a walking pedestrian into a job's frames.")
    ap.add_argument("--job", required=True)
    ap.add_argument("--input", default=None, help="default: the job's 01_frames")
    ap.add_argument("--sprite", help="ZIP / folder of pedestrian pictures, or one transparent PNG")
    ap.add_argument("--x", type=float, help="START feet position, fraction of width (0 left .. 1 right)")
    ap.add_argument("--y", type=float, help="START feet position, fraction of height (0 top .. 1 bottom)")
    ap.add_argument("--size", type=float, help="person height / camera height (default 1.2); height follows perspective")
    ap.add_argument("--height", type=float, help="optional: his height at the start (fraction of frame height)")
    ap.add_argument("--horizon-y", type=float, help="horizon row, fraction of frame height (default: measured)")
    ap.add_argument("--auto-path", action="store_true", help="no clicking: choose a plausible crossing (see --seed)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--end-x", type=float, help="END feet position (fraction of width); omit = he stands still")
    ap.add_argument("--end-y", type=float)
    ap.add_argument("--end-height", type=float)
    ap.add_argument("--start-time", type=float, help="seconds into the video when he appears")
    ap.add_argument("--duration", type=float, help="seconds the walk takes")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--bg-color", help="auto, black, white or r,g,b (for JPG pictures)")
    ap.add_argument("--cadence", type=float)
    ap.add_argument("--color-match", type=float)
    ap.add_argument("--shadow", type=float)
    ap.add_argument("--shadow-dx", type=float)
    ap.add_argument("--blur", type=float)
    ap.add_argument("--noise", type=float)
    ap.add_argument("--fade", type=float)
    ap.add_argument("--foot-offset", type=float)
    ap.add_argument("--track-camera", action="store_true", help="force ground tracking on (default: automatic)")
    ap.add_argument("--no-track-camera", action="store_true", help="force ground tracking off")
    ap.add_argument("--occlude", action="store_true", help="needs ultralytics")
    ap.add_argument("--auto-window", action="store_true", help="needs ultralytics")
    ap.add_argument("--search-from", type=float)
    ap.add_argument("--search-to", type=float)
    ap.add_argument("--preview-only", action="store_true", help="only write <job>/05_pedestrians_preview.jpg")
    a = ap.parse_args()
    src = a.input or str(job_dir(a.job) / "01_frames")
    opts = {}
    for k in ("sprite", "x", "y", "size", "height", "horizon_y", "seed", "end_x", "end_y", "end_height", "start_time", "duration", "bg_color",
              "cadence", "color_match", "shadow", "shadow_dx", "blur", "noise", "fade", "foot_offset",
              "search_from", "search_to"):
        v = getattr(a, k)
        if v is not None:
            opts[k] = v
    for k in ("flip", "occlude", "auto_window", "preview_only", "auto_path"):
        if getattr(a, k):
            opts[k] = True
    if a.track_camera:
        opts["track_camera"] = True
    if a.no_track_camera:
        opts["track_camera"] = False
    try:
        print(run(a.job, src, opts))
    except PipelineError as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    _cli()
