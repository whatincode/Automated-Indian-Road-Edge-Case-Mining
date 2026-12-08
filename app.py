"""Local web app for the dashcam frame-delay project (Member 1 part).

Run from the project root:
    python app.py --videos "C:\\path\\to\\your\\videos"
then open http://127.0.0.1:5000

Fast and light: it does NOT save every frame as a PNG. FFmpeg makes (1) a browser-playable copy of the
video (the "without delay" video), (2) small JPEG thumbnails that appear in the page while they are made,
and (3) the delayed video, using an exact frame hold (frame N is repeated, the audio gets matching silence).
"""
import argparse, atexit, json, os, traceback, re, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

EXT = {".ts", ".mp4", ".mov", ".mkv", ".avi", ".m4v"}
ROOT = Path(tempfile.gettempdir()) / "dashcam_studio"     # temporary, deleted automatically
VIDEOS, SINGLE = Path("data/input"), None                    # SINGLE: name of the one video loaded with "Load video"
HERE = Path(__file__).resolve().parent
TASKS, LOCK = {}, threading.Lock()                       # one heavy task at a time
THUMBS, FRAMES = {}, {}                                  # thumbnails and frame previews live in memory only
app = Flask(__name__)


class AppError(Exception):
    pass


class Cancelled(Exception):
    pass


def safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:60] or "video"


def wipe(keep=None):
    """Delete the temporary files and the in-memory frames of every video except `keep`."""
    for p in (list(ROOT.iterdir()) if ROOT.exists() else []):
        if p.name != keep:
            shutil.rmtree(p, ignore_errors=True)
    for k in list(THUMBS):
        if k != keep:
            THUMBS.pop(k, None)
    FRAMES.clear()


def busy():
    return any(t["state"] == "running" for t in TASKS.values())


def jd(job):
    return ROOT / job


def jread(path):
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def info(job):
    return jread(jd(job) / "info.json")


def probe(path, packets=False):
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams"]
    r = subprocess.run(cmd + (["-count_packets"] if packets else []) + [str(path)], capture_output=True, text=True)
    if r.returncode:
        raise AppError("Cannot read this video: " + r.stderr.strip()[-250:])
    return json.loads(r.stdout)


def vstream(pr):
    v = next((s for s in pr["streams"] if s["codec_type"] == "video"), None)
    if not v:
        raise AppError("No video stream found in this file.")
    return v


def run_ff(t, cmd, total, lo=0, hi=100):
    """Run ffmpeg, update the task's percent, and stop cleanly if the user cancels."""
    log = tempfile.TemporaryFile()
    p = subprocess.Popen([cmd[0], "-nostdin", "-nostats", "-progress", "pipe:1"] + cmd[1:],
                         stdout=subprocess.PIPE, stderr=log, text=True)
    t["proc"] = p
    for line in p.stdout:
        if t["cancel"]:
            p.terminate()
            break
        if line.startswith(("out_time_us=", "out_time_ms=")):
            v = line.split("=")[1].strip()
            if v.lstrip("-").isdigit():
                t["percent"] = round(lo + (hi - lo) * min(1, max(0, int(v) / 1e6 / total)), 1)
    p.wait()
    t["proc"] = None
    if t["cancel"]:
        raise Cancelled()
    if p.returncode:
        log.seek(0)
        raise AppError("FFmpeg failed: " + log.read().decode(errors="replace").strip()[-400:])


def run_thumbs(t, job, src, every, total, lo, hi):
    """Make small JPEG thumbnails with FFmpeg and keep them in memory (nothing is written to disk)."""
    cmd = ["ffmpeg", "-nostdin", "-nostats", "-loglevel", "error", "-progress", "pipe:2", "-i", str(src),
           "-vf", f"select='not(mod(n\\,{every}))',setpts=N/TB,scale=240:-2", "-r", "1",
           "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    t["proc"], out = p, THUMBS.setdefault(job, [])

    def reader():
        buf = b""
        while True:
            chunk = p.stdout.read(65536)
            if not chunk:
                break
            buf += chunk
            while True:
                a = buf.find(b"\xff\xd8")
                e = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                if a < 0 or e < 0:
                    break
                out.append(buf[a:e + 2])
                buf = buf[e + 2:]
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    errs = []
    for raw in p.stderr:
        line = raw.decode(errors="replace").strip()
        if t["cancel"]:
            p.terminate()
            break
        if line.startswith(("out_time_us=", "out_time_ms=")):
            v = line.split("=")[1]
            if v.lstrip("-").isdigit():
                t["percent"] = round(lo + (hi - lo) * min(1, max(0, int(v) / 1e6 / total)), 1)
        elif line and not re.match(r"^[a-z_0-9]+=", line):
            errs.append(line)
    p.wait()
    th.join(timeout=5)
    t["proc"] = None
    if t["cancel"]:
        raise Cancelled()
    if p.returncode:
        raise AppError("FFmpeg failed: " + " ".join(errs)[-400:])


def start(job, kind, fn, on_cancel=None):
    t = TASKS[job] = {"kind": kind, "state": "running", "percent": 0, "error": None, "cancel": False, "proc": None}

    def work():
        with LOCK:
            try:
                if t["cancel"]:
                    raise Cancelled()
                t["result"] = json.loads(json.dumps(fn(t), default=str))
                t["state"], t["percent"] = "done", 100
            except Cancelled:
                t["state"] = "cancelled"
                if on_cancel:
                    on_cancel()
            except Exception as e:
                t["state"], t["error"] = "error", str(e)
    threading.Thread(target=work, daemon=True).start()


@app.before_request
def check_job():
    j = (request.view_args or {}).get("job")
    if j is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", j):
        abort(400)


@app.errorhandler(Exception)
def on_error(e):
    """Show the real reason in the page (and the full details in this window) instead of a bare 'Internal Server Error'."""
    if isinstance(e, HTTPException):
        return e
    traceback.print_exc()
    return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.get("/")
def index():
    for p in (HERE / "web" / "index.html", HERE / "index.html"):
        if p.is_file():
            return send_file(p)
    return Response("The page file was not found.\n\nCreate a folder named web next to app.py and put index.html inside it:\n"
                    f"    {HERE / 'web' / 'index.html'}\n", mimetype="text/plain")


@app.get("/api/videos")
def videos():
    files = [VIDEOS / SINGLE] if SINGLE else (sorted(VIDEOS.iterdir()) if VIDEOS.exists() else [])
    return jsonify(folder=str(VIDEOS.resolve()), single=bool(SINGLE), videos=[
        {"name": p.name, "mb": round(p.stat().st_size / 1048576, 1), "job": safe(p.name),
         "extracted": info(safe(p.name)) is not None} for p in files if p.is_file() and p.suffix.lower() in EXT])


@app.post("/api/folder")
def set_folder():
    """Choose the videos folder from the page: a folder path, or the full path of one video."""
    global VIDEOS, SINGLE
    raw = ((request.get_json() or {}).get("path") or "").strip().strip('"').strip("'")
    p = Path(raw).expanduser()
    if p.is_file() and p.suffix.lower() in EXT:
        VIDEOS, SINGLE = p.parent, p.name
        return jsonify(ok=True, select=p.name)
    if not raw or not p.is_dir():
        return jsonify(error=f"Folder not found: {raw or '(empty)'}"), 400
    VIDEOS, SINGLE = p, None
    return jsonify(ok=True)


# A normal "open file" / "choose folder" window. The app runs on your own computer, so it can show one itself.
PICK = ("import tkinter as tk\nfrom tkinter import filedialog\n"
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True)\nk = 'KIND'\n"
        "if k == 'file':\n"
        "    p = filedialog.askopenfilename(title='Choose a video', filetypes=[('Videos', '*.ts *.mp4 *.mov *.mkv *.avi *.m4v'), ('All files', '*.*')])\n"
        "else:\n"
        "    p = filedialog.askdirectory(title='Choose the folder with your videos')\n"
        "print(p)")


@app.post("/api/pick")
def pick():
    kind = "file" if (request.get_json() or {}).get("kind") == "file" else "folder"
    try:
        r = subprocess.run([sys.executable, "-c", PICK.replace("KIND", kind)], capture_output=True, text=True,
                           encoding="utf-8", timeout=600, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except subprocess.TimeoutExpired:
        return jsonify(error="The file window was left open too long. Click the button again."), 408
    if r.returncode:
        return jsonify(error="Could not open a file window on this computer (Python's tkinter may be missing). Start the app with: python app.py --videos \"your folder\""), 500
    return jsonify(path=r.stdout.strip())


@app.post("/api/extract")
def extract():
    d = request.get_json()
    src = VIDEOS / Path(d["video"]).name
    if not src.is_file() or src.suffix.lower() not in EXT:
        abort(404)
    job = safe(src.name)
    if busy():
        return jsonify(error="Another task is still running. Wait for it or stop it first."), 409
    secs, step = float(d.get("seconds") or 0), max(0.0, float(d.get("step") or 0))
    wipe()                                                   # only one video is kept at a time
    jd(job).mkdir(parents=True)
    THUMBS[job] = []

    def fn(t):
        d = jd(job)
        pr = probe(src)
        v = vstream(pr)
        has_a = any(s["codec_type"] == "audio" for s in pr["streams"])
        total = float(pr["format"].get("duration") or 0)
        span = min(secs, total) if secs > 0 and total else (secs or total or 1)
        copy = v.get("codec_name") == "h264" and v.get("pix_fmt") == "yuv420p"      # fast: no re-encoding
        tmp = d / "nodelay.tmp.mp4"
        cmd = (["ffmpeg", "-y", "-i", str(src)] + (["-t", str(secs)] if secs > 0 else []) + ["-map", "0:v:0"]
               + (["-map", "0:a:0"] if has_a else [])
               + (["-c:v", "copy"] if copy else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"])
               + (["-c:a", "aac", "-b:a", "128k"] if has_a else []) + ["-movflags", "+faststart", str(tmp)])
        run_ff(t, cmd, span, 0, 40)
        os.replace(tmp, d / "nodelay.mp4")
        pr = probe(d / "nodelay.mp4", packets=True)
        v = vstream(pr)
        num, den = (v.get("avg_frame_rate") if v.get("avg_frame_rate", "0/0") not in ("0/0", "0") else v["r_frame_rate"]).split("/")
        dur, fps_f = float(pr["format"]["duration"]), int(num) / int(den)
        total_f = int(v.get("nb_read_packets") or v.get("nb_frames"))
        every = max(1, round(step * fps_f), -(-total_f // 3000))                    # 0 = every frame (at most 3000 thumbnails)
        meta = {"name": src.name, "fps": fps_f, "fps_frac": f"{num}/{den}", "width": v["width"],
                "height": v["height"], "total_frames": total_f, "duration": round(dur, 3), "has_audio": has_a,
                "thumb_every": every}
        (d / "info.json").write_text(json.dumps(meta))
        run_thumbs(t, job, d / "nodelay.mp4", every, -(-total_f // every), 40, 100)
        return meta
    start(job, "extract", fn, on_cancel=lambda: (shutil.rmtree(jd(job), ignore_errors=True), THUMBS.pop(job, None)))
    return jsonify(job=job)


@app.post("/api/cancel/<job>")
def cancel(job):
    t = TASKS.get(job)
    if t and t["state"] == "running":
        t["cancel"] = True
        p = t.get("proc")
        if p:
            try:
                p.terminate()
            except OSError:
                pass
    return jsonify(ok=True)


@app.get("/api/status/<job>")
def status(job):
    t = TASKS.get(job)
    return jsonify(task={k: v for k, v in t.items() if k != "proc"} if t else None, meta=info(job),
                   thumbs=len(THUMBS.get(job, [])),
                   outputs={k: (jd(job) / f"{k}.mp4").exists() for k in ("nodelay", "delay")},
                   delay=jread(jd(job) / "delay.json"))


@app.get("/api/frame/<job>/<int:n>")
def frame(job, n):
    """One frame, made on demand and kept in memory only (never saved as a file)."""
    m = info(job)
    if not m or not 0 <= n < m["total_frames"]:
        abort(404)
    dl, w = request.args.get("dl"), request.args.get("w", 1100, type=int)
    key = (job, n, 0 if dl else w)
    data = FRAMES.get(key)
    if data is None:
        cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{(n + 0.5) / m['fps']:.4f}", "-i", str(jd(job) / "nodelay.mp4"),
               "-frames:v", "1"] + ([] if dl else ["-vf", f"scale={w}:-2", "-q:v", "3"]) \
              + ["-f", "image2pipe", "-c:v", "png" if dl else "mjpeg", "pipe:1"]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode or not r.stdout:
            abort(500)
        data = r.stdout
        if not dl:
            FRAMES[key] = data
            while len(FRAMES) > 40:
                FRAMES.pop(next(iter(FRAMES)))
    return Response(data, mimetype="image/png" if dl else "image/jpeg",
                    headers={"Content-Disposition": f'attachment; filename="{job}_frame_{n}.png"'} if dl else {})


@app.post("/api/clear")
def clear():
    if busy():
        return jsonify(error="A task is still running. Stop it first."), 409
    wipe()
    TASKS.clear()
    return jsonify(ok=True)


def hold_plan(m, holds):
    """Check a list of holds ({frame, delay_ms}) and work out the extra frames and positions for each."""
    if not holds:
        raise AppError("Add at least one hold.")
    if len(holds) > 20:
        raise AppError("At most 20 holds at once.")
    out, seen, cum = [], set(), 0
    for h in sorted(holds, key=lambda h: int(h["frame"])):
        n, ms = int(h["frame"]), float(h["delay_ms"])
        if not 1 <= ms <= 10000:
            raise AppError(f"Delay must be between 1 and 10000 ms (got {ms:g}).")
        if not 0 <= n < m["total_frames"]:
            raise AppError(f"Frame {n} does not exist. This video has frames 0 to {m['total_frames'] - 1}.")
        if n in seen:
            raise AppError(f"Frame {n} has two holds. Use one hold per frame.")
        seen.add(n)
        extra = round(ms * m["fps"] / 1000)
        if extra < 1:
            raise AppError(f"A delay of {ms:g} ms is shorter than one frame ({1000 / m['fps']:.1f} ms). Use at least {1000 / m['fps']:.0f} ms.")
        out.append({"frame": n, "delay_ms": ms, "extra_frames": extra, "added_seconds": round(extra / m["fps"], 3),
                    "applied_ms": round(extra / m["fps"] * 1000, 1), "timestamp_s": round(n / m["fps"], 3),
                    "out_start_s": round((n + cum) / m["fps"], 3), "out_end_s": round((n + cum + extra + 1) / m["fps"], 3)})
        cum += extra
    return out, cum


def holds_from(d):
    if d.get("holds"):
        return d["holds"]
    return [{"frame": d["frame"], "delay_ms": d["delay_ms"]}] if d.get("frame") is not None and d.get("delay_ms") is not None else []


@app.get("/api/preview/<job>")
def preview(job):
    m = info(job)
    try:
        if not m:
            raise AppError("Extract the video first.")
        raw = request.args.get("holds", "")
        holds = [{"frame": a, "delay_ms": b} for a, b in (x.split(":") for x in raw.split(",") if ":" in x)]
        if not holds and request.args.get("frame") is not None:
            holds = holds_from({"frame": request.args["frame"], "delay_ms": request.args.get("delay_ms", "")})
        plan, extra = hold_plan(m, holds)
    except (AppError, ValueError, KeyError) as e:
        return jsonify(error=str(e) if isinstance(e, AppError) else "Enter a frame number and a delay."), 400
    return jsonify(holds=plan, extra_frames=extra, new_duration_s=round(m["duration"] + extra / m["fps"], 3),
                   new_total_frames=m["total_frames"] + extra)


@app.post("/api/export/<job>")
def export(job):
    d = request.get_json()
    m = info(job)
    if not m:
        return jsonify(error="Extract the video first."), 400
    if busy():
        return jsonify(error="Another task is still running."), 409
    fast = d.get("quality") == "preview"
    try:
        plan, extra_total = hold_plan(m, holds_from(d))
    except (AppError, ValueError, KeyError) as e:
        return jsonify(error=str(e) if isinstance(e, AppError) else "Enter a frame number and a delay."), 400
    add_total, fps, total = extra_total / m["fps"], m["fps"], m["total_frames"]

    def fn(t):
        dd, fr = jd(job), m["fps_frac"]
        # exact holds, independent of the FFmpeg version: ... frames up to n-1, frame n plus its copies, then on ...
        segs, prev = [], 0
        for h in plan:
            n = h["frame"]
            if n > prev:
                segs.append(f"trim=start_frame={prev}:end_frame={n},setpts=PTS-STARTPTS")
            segs.append(f"trim=start_frame={n}:end_frame={n + 1},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop={h['extra_frames']}")
            prev = n + 1
        if prev < total:
            segs.append(f"trim=start_frame={prev},setpts=PTS-STARTPTS")
        k = len(segs)
        g = (f"[0:v]split={k}" + "".join(f"[s{i}]" for i in range(k)) + ";"
             + ";".join(f"[s{i}]{x}[p{i}]" for i, x in enumerate(segs)) + ";"
             + "".join(f"[p{i}]" for i in range(k)) + f"concat=n={k}:v=1:a=0,setpts=N/({fr})/TB[v]")
        if m["has_audio"]:
            cuts = [0.0] + [(h["frame"] + 1) / fps for h in plan]                   # audio is paused right after each held frame
            pieces = [(cuts[i], cuts[i + 1] if i < len(plan) else None) for i in range(len(plan) + 1)]
            if cuts[-1] >= m["duration"] - 0.03:
                pieces.pop()                                                        # nothing left after the last hold
            fmt = "aformat=sample_fmts=fltp:channel_layouts=stereo"
            g += f";[0:a]aresample=48000,{fmt}," + (f"asplit={len(pieces)}" + "".join(f"[x{i}]" for i in range(len(pieces)))
                                                    if len(pieces) > 1 else "anull[x0]")
            order = []
            for i, (a, b) in enumerate(pieces):
                g += f";[x{i}]atrim={a:.6f}" + (f":{b:.6f}" if b is not None else "") + f",asetpts=PTS-STARTPTS[a{i}]"
                order.append(f"[a{i}]")
                if i < len(plan):
                    g += f";anullsrc=r=48000:cl=stereo,{fmt},atrim=0:{plan[i]['extra_frames'] / fps:.6f},asetpts=PTS-STARTPTS[s{i}]"
                    order.append(f"[s{i}]")
            g += ";" + "".join(order) + f"concat=n={len(order)}:v=0:a=1[a]"
        tmp = dd / "delay.tmp.mp4"
        cmd = (["ffmpeg", "-y", "-i", str(dd / "nodelay.mp4"), "-filter_complex", g, "-map", "[v]"]
               + (["-map", "[a]", "-c:a", "aac", "-b:a", "128k"] if m["has_audio"] else [])
               + ["-c:v", "libx264", "-preset", "ultrafast" if fast else "veryfast", "-crf", "23" if fast else "17",
                  "-pix_fmt", "yuv420p", "-r", fr, "-movflags", "+faststart", str(tmp)])
        try:
            run_ff(t, cmd, m["duration"] + add_total)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        for _ in range(20):                                                          # Windows: file may be open in the player
            try:
                os.replace(tmp, dd / "delay.mp4")
                break
            except PermissionError:
                time.sleep(0.5)
        else:
            raise AppError("Could not save the result because the old video is open. Pause the player and try again.")
        pr = probe(dd / "delay.mp4", packets=True)
        got, dur = int(vstream(pr).get("nb_read_packets") or 0), float(pr["format"]["duration"])
        res = {"kind": "delay", "holds": plan, "extra_frames": extra_total, "added_seconds": round(add_total, 3),
               "duration_s": round(dur, 3), "frames_expected": total + extra_total, "frames_got": got,
               "verified": got == total + extra_total and abs(dur - (m["duration"] + add_total)) < 0.12}
        (dd / "delay.json").write_text(json.dumps(res))
        return res
    start(job, "export", fn)
    return jsonify(job=job)


@app.get("/api/video/<job>/<kind>")
def video(job, kind):
    if kind not in ("delay", "nodelay"):
        abort(404)
    p = jd(job) / f"{kind}.mp4"
    if not p.exists():
        abort(404)
    return send_file(p.resolve(), mimetype="video/mp4", conditional=True,
                     as_attachment=bool(request.args.get("dl")), download_name=f"{job}_{kind}.mp4")


@app.get("/api/thumb/<job>/<int:k>")
def thumb(job, k):
    items = THUMBS.get(job, [])
    if k >= len(items):
        abort(404)
    return Response(items[k], mimetype="image/jpeg", headers={"Cache-Control": "max-age=3600"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/input", help="folder with your videos (.TS, .mp4, ...)")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    missing = [x for x in ("ffmpeg", "ffprobe") if not shutil.which(x)]
    if missing:
        sys.exit("Cannot start: %s not found. Install FFmpeg and add its bin folder to PATH, then try again." % " and ".join(missing))
    VIDEOS = Path(a.videos)
    shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    atexit.register(lambda: shutil.rmtree(ROOT, ignore_errors=True))
    print(f"Videos folder: {VIDEOS.resolve()}\nTemporary files (deleted when you close the app): {ROOT}\nOpen http://127.0.0.1:{a.port}")
    app.run(host="127.0.0.1", port=a.port, threaded=True)
