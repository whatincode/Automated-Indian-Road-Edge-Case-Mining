"""Pedestrian Studio plug-in (Member 3) for the Dashcam Studio website.

It is attached to the existing app by studio.py (the original app.py and web/index.html are not changed):
    python studio.py
    Frame Delay Studio   http://127.0.0.1:5000/
    Pedestrian Studio    http://127.0.0.1:5000/pedestrian

It shares the video folder / video chosen in the Frame Delay Studio. Frames for the pedestrian stage are extracted
once per video into data/jobs/<video name>/01_frames (the project's own frame_extraction command), then:
click the path, choose the look, "Check placement", "Generate video". Every run shows the equivalent command.
"""
import json
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from flask import Blueprint, Response, abort, jsonify, request, send_file

HERE = Path(__file__).resolve().parent
JOBS = HERE / "data" / "jobs"
SPRITES_UP = HERE / "data" / "sprites"
EXT = {".ts", ".mp4", ".mov", ".mkv", ".avi", ".m4v"}
bp = Blueprint("ped", __name__, url_prefix="/ped")
_get_videos = lambda: (HERE / "data" / "input", None)   # replaced by register()
_core_busy = lambda: False

TASK = {"state": "idle", "kind": None, "job": None, "message": "", "log": [], "proc": None, "cancel": False,
        "started": None, "result": None}
LOCK = threading.Lock()

# name: (min, max, default). Everything the page may send is checked against this table. Default None = optional.
# (No heights: his height always follows the perspective, size * (feet row - horizon row).)
NUM = {
    "x": (0.0, 1.2, 0.57), "y": (0.0, 1.2, 0.655), "end_x": (-0.2, 1.2, 0.95), "end_y": (0.0, 1.2, 0.635),
    "size": (0.5, 3.0, 1.2), "horizon_y": (0.1, 0.9, None), "seed": (0, 99999, 7),
    "start_time": (0.0, 3600.0, 0.0), "duration": (0.2, 120.0, 3.5),
    "shadow": (0.0, 1.0, 0.2), "foot_offset": (-0.2, 0.3, 0.05), "color_match": (0.0, 1.0, 0.6),
    "noise": (0.0, 10.0, 1.5), "blur": (0.0, 3.0, 0.7), "cadence": (0.0, 6.0, 0.0), "fade": (0.0, 3.0, None),
}


class AppError(Exception):
    pass


@bp.errorhandler(Exception)
def on_error(e):
    code = getattr(e, "code", None)
    if isinstance(e, AppError):
        return jsonify(error=str(e)), 400
    if code and isinstance(code, int):
        return jsonify(error=getattr(e, "description", str(e))), code
    return jsonify(error=f"{type(e).__name__}: {e}"), 500


def safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:60] or "video"


def jd(job):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", job or ""):
        raise AppError("Bad job name.")
    return JOBS / job


def meta(job):
    p = jd(job) / "01_frames" / "metadata.json"
    if not (jd(job) / "01_frames" / "DONE").exists() or not p.exists():
        return None
    return json.loads(p.read_text("utf-8"))


# ------------------------------------------------------------------------------------------ videos and sprites
def videos_dir():
    folder, single = _get_videos()
    return Path(folder), single


def list_videos():
    folder, single = videos_dir()
    files = [folder / single] if single else (sorted(folder.iterdir()) if folder.exists() else [])
    out = []
    for p in files:
        if p.is_file() and p.suffix.lower() in EXT:
            job = safe(p.name)
            out.append({"name": p.name, "job": job, "mb": round(p.stat().st_size / 1048576, 1),
                        "ready": meta(job) is not None})
    return out


def list_sprites():
    """ZIP files next to the app (and in data/sprites), folders in the pedestrian library, the placeholder."""
    items, seen = [], set()

    def add(label, rel):
        if rel not in seen:
            seen.add(rel)
            items.append({"label": label, "path": rel})
    for folder in (HERE, SPRITES_UP):
        if folder.exists():
            for z in sorted(folder.glob("*.zip")):
                if z.name.lower() in ("assets.zip", "common.zip"):
                    continue
                add(z.name if folder == HERE else "uploaded: " + z.name, str(z.relative_to(HERE)).replace("\\", "/"))
    lib = HERE / "pedestrian_library" / "sequences"
    if lib.exists():
        for d in sorted(lib.iterdir()):
            if (d / "frames").is_dir():
                add("library: " + d.name, f"pedestrian_library/sequences/{d.name}/frames")
    ph = HERE / "assets" / "pedestrians" / "placeholder_01.png"
    if ph.exists():
        add("placeholder (stands still)", "assets/pedestrians/placeholder_01.png")
    return items


def page():
    p = HERE / "web" / "pedestrian.html"
    if p.is_file():
        return send_file(p)
    return Response(f"The page file was not found. Put pedestrian.html in {HERE / 'web'}", mimetype="text/plain")


@bp.get("/api/info")
def api_info():
    return jsonify(videos=list_videos(), sprites=list_sprites(), defaults={k: v[2] for k, v in NUM.items()},
                   folder=str(videos_dir()[0].resolve()), ultralytics=_has_ultralytics())


def _has_ultralytics():
    try:
        import importlib.util
        return importlib.util.find_spec("ultralytics") is not None
    except Exception:
        return False


@bp.get("/api/horizon/<job>")
def api_horizon(job):
    """Horizon row (fraction of the frame height) measured from the car's motion, same value the stage would use."""
    m = meta(job)
    if not m:
        abort(404)
    from modules.pedestrian_insertion.compositing import auto_horizon
    H = int(m["height"])
    paths = [jd(job) / "01_frames" / f"frame_{i:05d}.png" for i in range(int(m["total_frames"]))]
    return jsonify(horizon=round(auto_horizon(paths, H) / H, 4))


@bp.post("/api/upload_video")
def upload_video():
    f = request.files.get("file")
    if not f or Path(f.filename).suffix.lower() not in EXT:
        raise AppError("Choose a video file (" + ", ".join(sorted(EXT)) + ").")
    folder = videos_dir()[0]
    folder.mkdir(parents=True, exist_ok=True)
    name = safe(f.filename) + Path(f.filename).suffix.lower()
    f.save(folder / name)
    return jsonify(ok=True, name=name)


@bp.post("/api/upload_sprite")
def upload_sprite():
    f = request.files.get("file")
    if not f or Path(f.filename).suffix.lower() not in (".zip", ".png"):
        raise AppError("Choose a ZIP of pedestrian pictures, or one transparent PNG.")
    SPRITES_UP.mkdir(parents=True, exist_ok=True)
    name = safe(f.filename) + Path(f.filename).suffix.lower()
    f.save(SPRITES_UP / name)
    return jsonify(ok=True, path=f"data/sprites/{name}")


@bp.get("/api/meta/<job>")
def api_meta(job):
    m = meta(job)
    return jsonify(ready=bool(m), meta=m)


@bp.get("/api/frame/<job>/<int:n>")
def api_frame(job, n):
    m = meta(job)
    if not m:
        abort(404)
    n = max(0, min(n, int(m["total_frames"]) - 1))
    img = cv2.imread(str(jd(job) / "01_frames" / f"frame_{n:05d}.png"))
    if img is None:
        abort(404)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "max-age=600"})


# ------------------------------------------------------------------------------------------------ options
def clean_options(d):
    """Check the numbers from the page and build the argument list of the stage (always with a dot as decimal)."""
    sprite = (d.get("sprite") or "").strip()
    if not sprite:
        raise AppError("Choose the pedestrian pictures (a ZIP, library folder or PNG).")
    sp = (HERE / sprite).resolve()
    if HERE not in sp.parents and sp != HERE:
        raise AppError("The pedestrian pictures must be inside the project folder.")
    if not sp.exists():
        raise AppError(f"Not found: {sprite}")
    o = {}
    for k, (lo, hi, dflt) in NUM.items():
        v = d.get(k)
        if v in (None, ""):
            if dflt is None:
                continue
            v = dflt
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise AppError(f"{k} must be a number.")
        if not (lo <= v <= hi):
            raise AppError(f"{k} must be between {lo} and {hi}.")
        o[k] = v
    o["sprite"] = sprite
    o["flip"] = bool(d.get("flip"))
    o["occlude"] = bool(d.get("occlude"))
    o["auto_path"] = bool(d.get("auto_path"))
    o["track"] = d.get("track") if d.get("track") in ("auto", "on", "off") else "on"
    return o


def stage_args(job, o, preview):
    a = [sys.executable, "-m", "modules.pedestrian_insertion.pedestrian_insertion", "--job", job,
         "--sprite", o["sprite"]]
    mp = {"x": "--x", "y": "--y", "size": "--size", "horizon_y": "--horizon-y", "end_x": "--end-x",
          "end_y": "--end-y", "start_time": "--start-time", "duration": "--duration",
          "shadow": "--shadow", "foot_offset": "--foot-offset", "color_match": "--color-match",
          "noise": "--noise", "blur": "--blur", "cadence": "--cadence", "fade": "--fade"}
    for k, flag in mp.items():
        if k in o:
            a += [flag, repr(round(o[k], 4))]
    if o["auto_path"]:
        a += ["--auto-path", "--seed", str(int(o["seed"]))]
    if o["track"] == "on":
        a.append("--track-camera")
    elif o["track"] == "off":
        a.append("--no-track-camera")
    if o["flip"]:
        a.append("--flip")
    if o["occlude"]:
        a.append("--occlude")
    if preview:
        a.append("--preview-only")
    return a


def pretty(args):
    shown = ["python"] + args[1:]
    return " ".join(shlex.quote(x) if re.search(r"[^\w./:=@%+-]", x) else x for x in shown)


# -------------------------------------------------------------------------------------------------- tasks
def log(line):
    with LOCK:
        TASK["log"].append(line.rstrip())
        del TASK["log"][:-60]


def sh(args):
    """Run one command of the project, stream its output into the log. Raises AppError when it fails."""
    log("> " + pretty(args))
    p = subprocess.Popen(args, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env={**__import__("os").environ, "PYTHONUTF8": "1"})
    TASK["proc"] = p
    for line in p.stdout:
        if line.strip():
            log(line)
    p.wait()
    TASK["proc"] = None
    if TASK["cancel"]:
        raise AppError("Cancelled.")
    if p.returncode:
        tail = [x for x in TASK["log"] if x.strip()][-1:] or ["(no message)"]
        raise AppError(tail[0][:400])


def start(kind, job, fn):
    with LOCK:
        if TASK["state"] == "running" or _core_busy():
            raise AppError("Another job is running (here or in the Frame Delay Studio). Wait for it or press Cancel.")
        TASK.update(state="running", kind=kind, job=job, message="Starting...", log=[], cancel=False,
                    started=time.time(), result=None, proc=None)

    def work():
        try:
            res = fn()
            TASK.update(state="done", message="Done.", result=res)
        except AppError as e:
            TASK.update(state="failed", message=str(e))
        except Exception as e:
            TASK.update(state="failed", message=f"{type(e).__name__}: {e}")
    threading.Thread(target=work, daemon=True).start()


def rm(path):
    path = Path(path)
    last = None
    for _ in range(12):
        try:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError as e:
            last = e
            time.sleep(0.4)
    raise AppError(f"Windows will not let me delete {path.name} ({last}). Close any player or File Explorer window "
                   f"showing it and try again.")


@bp.post("/api/extract")
def api_extract():
    d = request.get_json() or {}
    name = Path(d.get("video") or "").name
    src = videos_dir()[0] / name
    if not src.is_file():
        raise AppError("Video not found: " + name)
    job = safe(name)
    width = int(d.get("width") or 1280)
    if meta(job) and not d.get("redo"):
        return jsonify(job=job, already=True)

    def fn():
        j = JOBS / job
        for sub in ("01_frames", "01_frames.tmp"):
            rm(j / sub)
        sh([sys.executable, "-m", "modules.video_processing.frame_extraction", "--video", str(src),
            "--job", job, "--width", str(width)])
        if not meta(job):
            raise AppError("Frame extraction did not finish. See the log.")
        return {"job": job}
    start("extract", job, fn)
    return jsonify(job=job)


@bp.post("/api/preview/<job>")
def api_preview(job):
    if not meta(job):
        raise AppError("Extract the frames of this video first.")
    o = clean_options(request.get_json() or {})
    args = stage_args(job, o, True)
    img = jd(job) / "05_pedestrians_preview.jpg"

    def fn():
        rm(img)
        sh(args)
        if not img.exists():
            raise AppError("No preview was written. See the log.")
        return {"cmd": pretty(args)}
    start("preview", job, fn)
    return jsonify(job=job)


@bp.get("/api/previewimg/<job>")
def api_previewimg(job):
    p = jd(job) / "05_pedestrians_preview.jpg"
    if not p.exists():
        abort(404)
    return send_file(p.resolve(), mimetype="image/jpeg", max_age=0)


def runs_file(job):
    return jd(job) / "web_runs.json"


def read_runs(job):
    p = runs_file(job)
    try:
        return json.loads(p.read_text("utf-8")) if p.exists() else []
    except (OSError, ValueError):
        return []


@bp.post("/api/run/<job>")
def api_run(job):
    if not meta(job):
        raise AppError("Extract the frames of this video first.")
    o = clean_options(request.get_json() or {})
    label = (request.get_json() or {}).get("label") or ""
    args = stage_args(job, o, False)
    j = jd(job)

    def fn():
        TASK["message"] = "Deleting old results"
        for sub in ("05_pedestrians", "07_delayed", "05_pedestrians.tmp"):
            rm(j / sub)
        rm(j / "output" / "final.mp4")
        TASK["message"] = "Inserting the pedestrian"
        sh(args)
        if not (j / "05_pedestrians" / "DONE").exists():
            raise AppError("The pedestrian stage did not finish. See the log.")
        TASK["message"] = "Exporting the video"
        sh([sys.executable, "-m", "modules.video_processing.video_export", "--job", job])
        fin = j / "output" / "final.mp4"
        if not fin.exists():
            raise AppError("Export failed. See the log.")
        stamp = datetime.now().strftime("%H%M%S")
        keep = j / "output" / f"final_{stamp}.mp4"
        shutil.copy2(fin, keep)
        runs = read_runs(job)
        runs.append({"file": keep.name, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                     "label": label or f"run {len(runs) + 1}", "cmd": pretty(args), "options": o})
        runs_file(job).write_text(json.dumps(runs, indent=1), "utf-8")
        info = j / "05_pedestrians" / "pedestrian_info.json"
        warn = []
        try:
            warn = json.loads(info.read_text("utf-8")).get("warnings", [])
        except Exception:
            pass
        return {"file": keep.name, "cmd": pretty(args), "warnings": warn}
    start("run", job, fn)
    return jsonify(job=job)


@bp.get("/api/status")
def api_status():
    st = {k: TASK[k] for k in ("state", "kind", "job", "message", "result")}
    st["log"] = TASK["log"][-14:]
    st["elapsed"] = round(time.time() - TASK["started"]) if TASK["started"] and TASK["state"] == "running" else None
    st["percent"], st["stage"] = None, None
    if TASK["job"] and TASK["state"] == "running":
        try:
            s = json.loads((jd(TASK["job"]) / "status.json").read_text("utf-8"))
            if s.get("state") == "running":
                st["percent"], st["stage"] = s.get("percent"), s.get("stage")
                st["message"] = s.get("message") or st["message"]
        except Exception:
            pass
    return jsonify(st)


@bp.post("/api/cancel")
def api_cancel():
    TASK["cancel"] = True
    p = TASK.get("proc")
    if p and p.poll() is None:
        p.terminate()
    return jsonify(ok=True)


@bp.get("/api/runs/<job>")
def api_runs(job):
    runs = [r for r in read_runs(job) if (jd(job) / "output" / r["file"]).exists()]
    return jsonify(runs=runs)


@bp.get("/api/video/<job>/<name>")
def api_video(job, name):
    if not re.fullmatch(r"final(_\d{6})?\.mp4", name):
        abort(404)
    p = jd(job) / "output" / name
    if not p.exists():
        abort(404)
    return send_file(p.resolve(), mimetype="video/mp4", conditional=True,
                     as_attachment=bool(request.args.get("dl")), download_name=f"{job}_{name}")


def register(app, get_videos, core_busy=None):
    """Attach the plug-in to the Flask app. get_videos() -> (folder, single video name or None)."""
    global _get_videos, _core_busy
    _get_videos = get_videos
    if core_busy:
        _core_busy = core_busy
    JOBS.mkdir(parents=True, exist_ok=True)
    app.register_blueprint(bp)
    app.add_url_rule("/pedestrian", "ped_page", page)
