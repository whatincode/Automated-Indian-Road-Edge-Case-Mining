"""Dashcam Studio: ONE website with both parts.

    Frame Delay Studio   (your existing app.py + web/index.html, unchanged)   http://127.0.0.1:5000/
    Pedestrian Studio    (pedestrian_web.py + web/pedestrian.html)            http://127.0.0.1:5000/pedestrian

Run from the project root (the folder with common, modules, tools):
    python studio.py
    python studio.py --videos "C:\\path\\to\\your\\videos" --port 5000

app.py is imported as it is: nothing in it (or in web/index.html) is edited. The only addition to the old page is a
small "Pedestrian Studio" link, put into the page while it is sent to the browser. `python app.py` still works alone.
"""
import argparse
import atexit
import shutil
import sys
from pathlib import Path

import app as core                      # the existing Frame Delay Studio (app.py), unchanged
import pedestrian_web
from flask import request

NAV = ('<nav style="margin:0 0 12px;font-size:14px"><b>Frame Delay Studio</b> &nbsp;&middot;&nbsp; '
       '<a href="/pedestrian" style="color:var(--accent);text-decoration:none">Pedestrian Studio &rarr;</a></nav>')


@core.app.after_request
def add_nav(resp):
    """Put the link to the Pedestrian Studio at the top of the existing page (only in what is sent, not in the file)."""
    if request.path == "/" and resp.mimetype == "text/html" and resp.status_code == 200:
        resp.direct_passthrough = False
        html = resp.get_data(as_text=True)
        if "<main>" in html and "/pedestrian" not in html:
            resp.set_data(html.replace("<main>", "<main>" + NAV, 1))
            for h in ("ETag", "Last-Modified"):
                resp.headers.pop(h, None)
            resp.headers["Cache-Control"] = "no-cache"
    return resp


pedestrian_web.register(core.app, lambda: (core.VIDEOS, core.SINGLE), core.busy)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/input", help="folder with your videos (.TS, .mp4, ...)")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    missing = [x for x in ("ffmpeg", "ffprobe") if not shutil.which(x)]
    if missing:
        sys.exit("Cannot start: %s not found. Install FFmpeg and add its bin folder to PATH, then try again." % " and ".join(missing))
    if not (Path(__file__).resolve().parent / "modules" / "pedestrian_insertion").is_dir():
        sys.exit("Put studio.py in the project root (next to the folders common, modules and tools).")
    core.VIDEOS = Path(a.videos)
    shutil.rmtree(core.ROOT, ignore_errors=True)
    core.ROOT.mkdir(parents=True, exist_ok=True)
    atexit.register(lambda: shutil.rmtree(core.ROOT, ignore_errors=True))
    print(f"Videos folder: {core.VIDEOS.resolve()}\nOpen http://127.0.0.1:{a.port}   (Pedestrian Studio: /pedestrian)")
    core.app.run(host="127.0.0.1", port=a.port, threaded=True)
