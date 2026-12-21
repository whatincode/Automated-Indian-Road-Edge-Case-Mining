"""
Tests for the pedestrian insertion stage (Member 3).  Run from the project folder:
    python -m pytest tests
They build their own tiny job (40-120 frames of 320x180), so no video, FFmpeg or YOLO is needed.
"""
import csv
import json
import math
import sys
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from common.common import frame_name
from common.errors import PipelineError
from modules.pedestrian_insertion import compositing
from modules.pedestrian_insertion.pedestrian_insertion import run
from modules.pedestrian_insertion.sprites import load_sprites

W, H, FPS = 320, 180, 10.0


# ---------------- helpers ----------------
def make_job(tmp, n=40, job="t", marker_until=-1):
    """A job folder with n synthetic frames. Frames < marker_until get a white 20x20 block in the corner."""
    root = Path(tmp) / "data" / "jobs" / job / "01_frames"
    root.mkdir(parents=True)
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.dstack([(xx * 255 // W), (yy * 255 // H), np.full((H, W), 120)]).astype(np.uint8)
    for i in range(n):
        f = base.copy()
        if i < marker_until:
            f[:20, :20] = 255
        cv2.imwrite(str(root / frame_name(i)), f)
    meta = {"fps": FPS, "width": W, "height": H, "total_frames": n, "duration_s": n / FPS, "has_audio": False}
    (root / "metadata.json").write_text(json.dumps(meta))
    (root / "DONE").write_text("")
    return root


def make_walker(folder, n=24):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im = np.zeros((200, 80, 4), np.uint8)
        ph = 2 * math.pi * i / 12
        cv2.circle(im, (40, 25), 14, (60, 100, 230, 255), -1)
        cv2.rectangle(im, (18, 42), (62, 110), (190, 90, 40, 255), -1)
        for s in (1, -1):
            cv2.line(im, (40, 110), (int(40 + s * 20 * math.sin(ph)), 195 - int(max(0, 8 * s * math.cos(ph)))),
                     (70, 70, 70, 255), 9)
        cv2.imwrite(str(folder / f"w_{i:03d}.png"), im)
    return folder


def read(path):
    return cv2.imread(str(path))


WALK = dict(x=0.15, y=0.8, height=0.4, end_x=0.85, end_y=0.8, start_time=2.0, duration=2.0)


# ---------------- contract + behaviour ----------------
def test_walk_follows_the_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    walker = make_walker(tmp_path / "walker")
    res = run("t", str(src), dict(WALK, sprite=str(walker)))
    out = Path(res["output_dir"])
    assert res["status"] in ("ok", "warning") and res["frames"] == 40
    assert (out / "DONE").exists() and not (Path(tmp_path) / "data/jobs/t/05_pedestrians.tmp").exists()
    names = sorted(p.name for p in out.glob("frame_*.png"))
    assert names == [frame_name(i) for i in range(40)]            # same names, same count
    f0, f1 = res["window"]
    assert (f0, f1) == (20, 40)
    for i in (0, 10, 19):                                          # before the walk: untouched
        assert np.array_equal(read(src / frame_name(i)), read(out / frame_name(i)))
    changed = sum(not np.array_equal(read(src / frame_name(i)), read(out / frame_name(i))) for i in range(f0, f1))
    assert changed >= 15                                           # during the walk: pedestrian drawn
    rows = list(csv.DictReader(open(out / "annotations.csv")))
    assert len(rows) >= 15
    for r in rows:
        assert 0 <= float(r["x1"]) < float(r["x2"]) <= W and 0 <= float(r["y1"]) < float(r["y2"]) <= H
    info = json.loads((out / "pedestrian_info.json").read_text())
    assert info["moving"] and info["window_frames"] == [20, 40]


def test_old_single_picture_mode_still_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    res = run("t", str(src), {})                                   # default placeholder, no path
    out = Path(res["output_dir"])
    assert len(list(out.glob("frame_*.png"))) == 40
    assert all(not np.array_equal(read(src / frame_name(i)), read(out / frame_name(i))) for i in range(40))


def test_errors_are_the_shared_pipeline_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    with pytest.raises(PipelineError):
        run("t", str(src), {"sprite": str(tmp_path / "nothing_here.zip")})
    with pytest.raises(PipelineError):
        run("t", str(src), {"colour": "red"})                      # unknown option
    with pytest.raises(PipelineError, match="outside the video"):
        run("t", str(src), {"start_time": 99, "end_x": 0.9})       # walk starts after the end of the video
    bad = Path(tmp_path) / "frames_missing"
    bad.mkdir()
    with pytest.raises(PipelineError):
        run("t", str(bad), {})                                     # wrong frame count
    (Path(tmp_path) / "data/jobs/t/01_frames/metadata.json").unlink()
    with pytest.raises(PipelineError):
        run("t", str(src), {})                                     # no metadata


def test_wrong_frame_size_is_reported(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    meta = json.loads((src / "metadata.json").read_text())
    meta["width"] = 640
    (src / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(PipelineError, match="metadata"):
        run("t", str(src), {})


def test_both_pipeline_error_imports_are_one_class():
    from common.common import PipelineError as A
    from common.errors import PipelineError as B
    assert A is B


# ---------------- sprites ----------------
def test_jpg_pictures_on_green_background_are_cut_out(tmp_path):
    folder = Path(tmp_path) / "jpg"
    folder.mkdir()
    for i in range(12):
        im = np.zeros((200, 100, 3), np.uint8)
        im[:] = (40, 200, 40)                                     # green screen (BGR)
        cv2.rectangle(im, (30, 20), (70, 190), (180, 80, 60), -1)
        cv2.imwrite(str(folder / f"p_{i:02d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 80])
    zpath = Path(tmp_path) / "p.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for p in sorted(folder.iterdir()):
            z.write(p, p.name)
    sprites, href = load_sprites(zpath)
    assert len(sprites) == 12 and 150 < href < 185
    for sp in sprites:
        a = sp["alpha"]
        assert a[0, 0] < 0.05 and a[-1, -1] < 0.05                # background removed
        assert a[a.shape[0] // 2, a.shape[1] // 2] > 0.95         # person kept


def test_zip_with_unsafe_path_is_refused(tmp_path):
    zpath = Path(tmp_path) / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("../evil.png", b"x")
    with pytest.raises(PipelineError):
        load_sprites(zpath)


# ---------------- compositing ----------------
def test_resizing_leaves_no_dark_halo():
    sprite = np.zeros((100, 40, 4), np.uint8)                     # transparent pixels carry black RGB
    sprite[20:90, 10:30] = (255, 255, 255, 255)
    frame = np.full((120, 120, 3), 255, np.uint8)
    out = compositing.paste_sprite(frame.copy(), sprite, 60, 110, 37)   # white person on white: must stay white
    assert out.min() >= 250


def test_path_state_endpoints_and_perspective_speed():
    p0, p1, h0, h1 = (0.0, 100.0), (1000.0, 200.0), 50.0, 150.0
    assert compositing.path_state(0, p0, p1, h0, h1) == pytest.approx((0.0, 100.0, 50.0))
    assert compositing.path_state(1, p0, p1, h0, h1) == pytest.approx((1000.0, 200.0, 150.0))
    x1 = compositing.path_state(0.1, p0, p1, h0, h1)[0]
    x9 = compositing.path_state(0.9, p0, p1, h0, h1)[0] - compositing.path_state(0.8, p0, p1, h0, h1)[0]
    assert x9 > x1                                                # faster in the image when nearer the camera


# ---------------- clear-window search (stub detector, no YOLO needed) ----------------
def test_auto_window_moves_the_walk_out_of_the_way(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path, n=120, marker_until=60)               # a "truck" is in the way until frame 60

    class _A:
        def __init__(self, a): self.a = np.array(a, float)
        def cpu(self): return self
        def numpy(self): return self.a

    class _Boxes:
        def __init__(self, xyxy, cls): self.xyxy, self.cls = _A(xyxy), _A(cls)
        def __len__(self): return len(self.cls.a)

    class _Res:
        def __init__(self, boxes): self.boxes = boxes

    class YOLO:
        def __init__(self, name): pass
        def predict(self, frame, **kw):
            if frame[0, 0, 0] == 255:                              # marker block = truck present
                return [_Res(_Boxes([[0, 0, W, H]], [7]))]
            return [_Res(_Boxes(np.zeros((0, 4)), []))]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    walker = make_walker(tmp_path / "walker")
    res = run("t", str(src), dict(WALK, sprite=str(walker), start_time=1.0, duration=2.0, auto_window=True))
    assert res["window"][0] >= 60
    assert any("auto_window moved" in w for w in res["warnings"])


# ---------------- moving car: ground tracking ----------------
def _road_frames(n, zoom_per_frame=0.012, horizon_frac=0.47):
    """Textured 'road' seen while driving forward: each frame is the first one zoomed about the vanishing point."""
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 1.5)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
    cx, hy = W / 2, horizon_frac * H
    frames, mats = [], []
    for t in range(n):
        s = 1 + zoom_per_frame * t
        M = np.array([[s, 0, (1 - s) * cx], [0, s, (1 - s) * hy], [0, 0, 1.0]])
        frames.append(cv2.warpPerspective(base, M, (W, H), borderMode=cv2.BORDER_REFLECT))
        mats.append(M)
    return frames, mats


def test_ground_tracker_follows_the_road_and_scales_the_person():
    frames, mats = _road_frames(25)
    hy = 0.47 * H
    tr = compositing.GroundTracker(frames[0], hy)
    for f in frames[1:]:
        tr.update(f)
    exp = mats[-1] @ np.array([200.0, 150.0, 1.0])
    x, y, h = tr.project(200.0, 150.0, 40.0)
    assert abs(x - exp[0] / exp[2]) < 2.5 and abs(y - exp[1] / exp[2]) < 2.5
    s = mats[-1][0, 0]
    assert h == pytest.approx(40.0 * s, rel=0.08)                 # he grows as the car approaches


def test_horizon_estimate_from_two_heights():
    yh = compositing.estimate_horizon((0, 120.0), 60.0, (0, 150.0), 90.0, 180)
    assert yh == pytest.approx(60.0, abs=1)                      # h ~ (y - horizon): 60/90 = (120-yh)/(150-yh)
    assert compositing.estimate_horizon((0, 100.0), 50.0, (300, 100.0), 50.0, 180) == pytest.approx(0.47 * 180)


def test_walk_on_a_moving_car_stays_on_the_road(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path(tmp_path) / "data" / "jobs" / "t" / "01_frames"
    root.mkdir(parents=True)
    frames, _ = _road_frames(40)
    for i, f in enumerate(frames):
        cv2.imwrite(str(root / frame_name(i)), f)
    (root / "metadata.json").write_text(json.dumps(
        {"fps": FPS, "width": W, "height": H, "total_frames": 40, "duration_s": 4.0, "has_audio": False}))
    (root / "DONE").write_text("")
    walker = make_walker(tmp_path / "walker")
    res = run("t", str(root), dict(sprite=str(walker), x=0.4, y=0.6, height=0.18, end_x=0.5, end_y=0.6,
                                   start_time=0.0, duration=3.5, track_camera=True, fade=0))
    rows = list(csv.DictReader(open(Path(res["output_dir"]) / "annotations.csv")))
    assert len(rows) >= 15
    heights = [float(r["height_px"]) for r in rows]
    bottoms = [float(r["y2"]) for r in rows]
    assert heights[-1] > 1.3 * heights[0] and bottoms[-1] > bottoms[0] + 5    # the car approaches him
    assert res["status"] in ("ok", "warning")


def test_auto_window_with_track_camera_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    with pytest.raises(PipelineError, match="track_camera"):
        run("t", str(src), dict(WALK, auto_window=True, track_camera=True))


def _moving_job(tmp_path, n=40):
    root = Path(tmp_path) / "data" / "jobs" / "t" / "01_frames"
    root.mkdir(parents=True)
    frames, _ = _road_frames(n)
    for i, f in enumerate(frames):
        cv2.imwrite(str(root / frame_name(i)), f)
    (root / "metadata.json").write_text(json.dumps(
        {"fps": FPS, "width": W, "height": H, "total_frames": n, "duration_s": n / FPS, "has_audio": False}))
    (root / "DONE").write_text("")
    return root


def test_moving_camera_is_detected_automatically(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = _moving_job(tmp_path)
    walker = make_walker(tmp_path / "walker")
    opts = dict(sprite=str(walker), x=0.4, y=0.6, height=0.18, end_x=0.5, end_y=0.6, start_time=0.0, duration=3.5)
    res = run("t", str(root), opts)                                  # no track_camera given
    info = json.loads((Path(res["output_dir"]) / "pedestrian_info.json").read_text())
    assert info["camera_moving_detected"] is True and info["options"]["track_camera"] is True
    assert any("ground tracking was switched on" in w for w in res["warnings"])
    res2 = run("t", str(root), dict(opts, track_camera=False))       # forcing it off is respected
    info2 = json.loads((Path(res2["output_dir"]) / "pedestrian_info.json").read_text())
    assert info2["options"]["track_camera"] is False


def test_still_camera_is_not_tracked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    walker = make_walker(tmp_path / "walker")
    res = run("t", str(src), dict(WALK, sprite=str(walker)))
    info = json.loads((Path(res["output_dir"]) / "pedestrian_info.json").read_text())
    assert info["camera_moving_detected"] is False and info["options"]["track_camera"] is False


def test_car_drives_past_him_quickly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = _moving_job(tmp_path)
    walker = make_walker(tmp_path / "walker")
    # start close to the car: the road zooms past him and he reaches the bonnet quickly
    close = dict(sprite=str(walker), x=0.4, y=0.77, height=0.35, end_x=0.5, end_y=0.77, start_time=0.0, duration=3.5)
    res = run("t", str(root), dict(close, auto_distance=False, hood_y=0.80))      # exactly the path given
    assert any("on screen" in w for w in res["warnings"])
    res2 = run("t", str(root), dict(close, auto_distance=True, hood_y=0.80))      # he is started farther up the road
    assert any("moved farther up the road" in w for w in res2["warnings"])
    rows = list(csv.DictReader(open(Path(res2["output_dir"]) / "annotations.csv")))
    assert len(rows) >= 0.6 * 35                                     # visible for most of the walk


# ---------------- no glitches: clean loop, no pop at the wrap, no tracking jitter ----------------
def _walker_sprites_with_gesture(tmp_path, n_gesture=14, n_walk=46, period=12):
    """Frames 0..n_gesture-1: a hand-to-face gesture that never repeats; then a real periodic walk."""
    folder = Path(tmp_path) / "gesture_walker"
    folder.mkdir()
    for i in range(n_gesture + n_walk):
        im = np.zeros((200, 80, 4), np.uint8)
        cv2.circle(im, (40, 25), 14, (60, 100, 230, 255), -1)
        cv2.rectangle(im, (18, 42), (62, 110), (190, 90, 40, 255), -1)
        if i < n_gesture:                                           # arm up to the face (not a cycle)
            cv2.line(im, (62, 55), (48, 25), (190, 90, 40, 255), 10)
            cv2.line(im, (40, 110), (40, 195), (70, 70, 70, 255), 9)
        else:
            ph = 2 * math.pi * (i - n_gesture) / period
            for sgn in (1, -1):
                cv2.line(im, (40, 110), (int(40 + sgn * 20 * math.sin(ph)), 195 - int(max(0, 8 * sgn * math.cos(ph)))),
                         (70, 70, 70, 255), 9)
        cv2.imwrite(str(folder / f"g_{i:03d}.png"), im)
    return folder


def test_loop_skips_gestures_and_has_no_pop(tmp_path):
    from modules.pedestrian_insertion.sprites import _small_render, best_loop, make_loop
    sprites, href = load_sprites(_walker_sprites_with_gesture(tmp_path))
    a, L = best_loop(sprites, href)
    assert a >= 13 and L >= 8                                       # starts after the gesture frames
    loop = make_loop(sprites, a, L)
    X = np.stack([_small_render(sp, href) for sp in loop])
    steps = np.abs(np.diff(np.vstack([X, X[:1]]), axis=0)).mean(1)   # frame-to-frame change INCLUDING the wrap
    assert steps[-1] <= 2.0 * np.median(steps) + 1e-6               # the wrap is no bigger than a normal step


def test_loop_crossfade_blends_two_pictures(tmp_path):
    from modules.pedestrian_insertion.sprites import blend_sprites
    sprites, _ = load_sprites(make_walker(tmp_path / "w"))
    mid = blend_sprites(sprites[0], sprites[6], 0.5)
    assert mid["alpha"].shape[0] >= sprites[0]["alpha"].shape[0]
    assert 0 <= mid["alpha"].min() and mid["alpha"].max() <= 1.0


def test_track_smoothing_removes_jitter_without_bias():
    rng = np.random.default_rng(1)
    t = np.arange(40)
    raw = [(100 + 5.0 * i + rng.normal(0, 3), 200 + 1.5 * i + rng.normal(0, 2), 40 * math.exp(0.02 * i) * (1 + rng.normal(0, 0.05)))
           for i in t]
    raw[10] = None
    sm = compositing.smooth_track(raw)
    assert sm[10] is None
    ok = [i for i in t if raw[i] is not None]
    true_x = np.array([100 + 5.0 * i for i in ok])
    err_raw = np.abs(np.array([raw[i][0] for i in ok]) - true_x).mean()
    err_sm = np.abs(np.array([sm[i][0] for i in ok]) - true_x).mean()
    assert err_sm < 0.6 * err_raw
    d2 = lambda v: np.abs(np.diff(v, 2)).mean()
    assert d2([sm[i][1] for i in ok]) < 0.5 * d2([raw[i][1] for i in ok])


# ---------------- perspective: his height is computed, never clicked ----------------
def test_path_state_is_constant_ground_speed():
    p0, p1, h0, h1 = (0.0, 100.0), (900.0, 160.0), 40.0, 120.0
    inv = [1 / compositing.path_state(u, p0, p1, h0, h1)[2] for u in np.linspace(0, 1, 11)]
    assert np.allclose(np.diff(inv), np.diff(inv)[0])             # distance (~1/height) grows linearly with time


def test_height_follows_the_horizon_formula(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path, n=60)
    walker = make_walker(tmp_path / "walker")
    res = run("t", str(src), dict(sprite=str(walker), x=0.2, y=0.6, end_x=0.8, end_y=0.85, start_time=0.0,
                                  duration=5.0, size=1.2, horizon_y=0.47, track_camera=False, fade=0))
    rows = list(csv.DictReader(open(Path(res["output_dir"]) / "annotations.csv")))
    assert len(rows) >= 30
    for r in rows:                                                # height = size * (feet row - horizon row)
        exp = 1.2 * (float(r["y2"]) - 0.47 * H)
        assert float(r["height_px"]) == pytest.approx(exp, rel=0.12)
    hs = [float(r["height_px"]) for r in rows]
    assert hs[-1] > 1.5 * hs[0]                                   # near the car = clearly larger


def test_old_height_option_only_calibrates_size(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    res = run("t", str(src), dict(WALK, sprite=str(make_walker(tmp_path / "w")), horizon_y=0.47, end_height=0.9))
    info = json.loads((Path(res["output_dir"]) / "pedestrian_info.json").read_text())
    assert info["size"] == pytest.approx(0.4 / (0.8 - 0.47), rel=1e-3)
    assert any("end_height is ignored" in w for w in res["warnings"])


def test_feet_above_the_horizon_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path)
    with pytest.raises(PipelineError, match="BELOW the horizon"):
        run("t", str(src), dict(WALK, y=0.4, end_y=0.4, horizon_y=0.47))


def test_auto_path_needs_no_clicks_and_is_repeatable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = make_job(tmp_path, n=60)
    walker = str(make_walker(tmp_path / "walker"))
    paths = []
    for seed in (3, 3, 4):
        res = run("t", str(src), dict(sprite=walker, auto_path=True, seed=seed, track_camera=False))
        info = json.loads((Path(res["output_dir"]) / "pedestrian_info.json").read_text())
        assert info["moving"] and info["frames_with_pedestrian"] >= 20
        paths.append(info["path"])
    assert paths[0] == paths[1] and paths[0] != paths[2]
    x0, y0, x1, y1 = paths[0]
    assert 0 < x0 < 1 and 0 < x1 < 1 and 0.47 < y0 < 0.8 and abs(x1 - x0) > 0.02


def _frames_on_disk(tmp_path, frames):
    out = []
    for i, f in enumerate(frames):
        p = Path(tmp_path) / f"h_{i:03d}.png"
        cv2.imwrite(str(p), f)
        out.append(p)
    return out


@pytest.mark.parametrize("hz", [0.40, 0.47, 0.55])
def test_horizon_is_measured_from_the_driving_motion(tmp_path, hz):
    frames, _ = _road_frames(40, horizon_frac=hz)
    assert compositing.auto_horizon(_frames_on_disk(tmp_path, frames), H) == pytest.approx(hz * H, abs=3)


def test_horizon_survives_a_big_object_moving_the_wrong_way(tmp_path):
    frames, _ = _road_frames(40, horizon_frac=0.4)
    for i, f in enumerate(frames):                                # a "truck" patch sliding sideways, 20 % of the frame
        f[20:70, 40 + 2 * i:130 + 2 * i] = np.roll(f[20:70, 40:130], 5 * i, axis=1)
    assert compositing.auto_horizon(_frames_on_disk(tmp_path, frames), H) == pytest.approx(0.4 * H, abs=6)


def test_horizon_falls_back_when_the_car_is_parked(tmp_path):
    frames, _ = _road_frames(40)
    still = _frames_on_disk(tmp_path, [frames[0]] * 20)
    assert compositing.auto_horizon(still, H) == pytest.approx(0.47 * H)
    assert compositing.auto_horizon([], H) == pytest.approx(0.47 * H)
