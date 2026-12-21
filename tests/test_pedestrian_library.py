"""Tests for tools/add_pedestrian.py and tools/extract_pedestrian.py (no models, no video, no FFmpeg needed).
Run: python -m pytest tests"""
import csv
import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from common.common import frame_name
from common.errors import PipelineError
from tools import add_pedestrian as AP
from tools import extract_pedestrian as EX

FW, FH = 240, 320


def walker(i, cycle=20, h=200, x_centre=120, foot_y=300):
    """A synthetic person (BGRA, full picture): head, body, two legs that swing with a 20-picture period."""
    im = np.zeros((FH, FW, 4), np.uint8)
    col = (40, 60, 200, 255)
    top = foot_y - h
    cv2.circle(im, (x_centre, top + 15), 15, col, -1)
    cv2.rectangle(im, (x_centre - 20, top + 30), (x_centre + 20, top + int(h * 0.55)), col, -1)
    sw = int(25 * math.sin(2 * math.pi * i / cycle))
    for s in (1, -1):
        hip = (x_centre, top + int(h * 0.55))
        foot = (x_centre + s * sw, foot_y)
        cv2.line(im, hip, foot, col, 12)
    return im


def make_png_folder(tmp, n=60, name="raw", scale_fn=None):
    d = Path(tmp) / name
    d.mkdir()
    for i in range(n):
        h = 200 if scale_fn is None else scale_fn(i)
        cv2.imwrite(str(d / f"img{i}.png"), walker(i, h=h))          # img2 must sort before img10
    return d


def add(tmp, src, asset_id="adult_man_001", **kw):
    return AP.add_pedestrian(src, asset_id, library=str(Path(tmp) / "lib"), **kw)


# ---------------- add_pedestrian ----------------
def test_adds_a_clean_walker_with_all_library_files(tmp_path):
    src = make_png_folder(tmp_path)
    meta = add(tmp_path, src, tags=dict(source_dataset="Padik", clothing="casual", view="side-left",
                                        frames="120-179", license="research only"), approve=True)
    seq = tmp_path / "lib" / "sequences" / "adult_man_001"
    assert len(list((seq / "frames").glob("*.png"))) == 60
    assert len(list((seq / "masks").glob("*.png"))) == 60
    saved = json.loads((seq / "metadata.json").read_text())
    assert saved["n_frames"] == 60 and saved["frame_first"] == 120 and saved["frame_last"] == 179
    assert meta["status"] == "approved"
    assert meta["walking_cycle"]["cycle_length"] >= 8
    f5 = saved["frames"][5]
    assert abs(f5["foot_anchor"][1] - 300) <= 8                  # feet at the bottom of the figure
    assert f5["height_px"] in range(195, 215)
    # the pictures are numbered in natural order: img2 before img10
    assert saved["frames"][2]["source_file"] == "img2.png" and saved["frames"][10]["source_file"] == "img10.png"
    assert (tmp_path / "lib" / "review" / "approved" / "adult_man_001.txt").exists()


def test_csv_row_is_added_and_replaced(tmp_path):
    src = make_png_folder(tmp_path)
    add(tmp_path, src, tags=dict(clothing="saree"))
    add(tmp_path, src, asset_id="saree_woman_001", tags=dict(clothing="saree", restricted=True))
    rows = list(csv.DictReader(open(tmp_path / "lib" / "annotations" / "pedestrian_metadata.csv", encoding="utf-8")))
    assert [r["asset_id"] for r in rows] == ["adult_man_001", "saree_woman_001"]
    assert rows[1]["restricted_use"] == "yes" and rows[0]["restricted_use"] == "no"
    assert set(AP.CSV_FIELDS) == set(rows[0])
    add(tmp_path, src, asset_id="saree_woman_001", overwrite=True, tags=dict(clothing="salwar-kameez"))
    rows = list(csv.DictReader(open(tmp_path / "lib" / "annotations" / "pedestrian_metadata.csv", encoding="utf-8")))
    assert len(rows) == 2 and rows[1]["clothing_tag"] == "salwar-kameez"


def test_existing_id_is_refused_without_overwrite(tmp_path):
    src = make_png_folder(tmp_path)
    add(tmp_path, src)
    with pytest.raises(PipelineError, match="already exists"):
        add(tmp_path, src)
    assert AP._next_id("saree_woman_009") == "saree_woman_010" and AP._next_id("abc") == "abc_002"


def test_bad_id_and_bad_frames_are_refused(tmp_path):
    src = make_png_folder(tmp_path, n=20)
    with pytest.raises(PipelineError, match="--id"):
        add(tmp_path, src, asset_id="../evil")
    with pytest.raises(PipelineError, match="--frames"):
        add(tmp_path, src, tags=dict(frames="abc"))


def test_flags_a_sudden_size_jump_and_does_not_approve(tmp_path):
    src = make_png_folder(tmp_path, scale_fn=lambda i: 120 if 30 <= i < 40 else 200)
    meta = add(tmp_path, src, approve=True)
    flagged = {r["index"]: r["flags"] for r in meta["frames"] if r["flags"]}
    assert 30 in flagged and "size_jump" in flagged[30]
    assert meta["status"] == "needs_correction"
    assert (tmp_path / "lib" / "review" / "needs_correction" / "adult_man_001.txt").exists()
    assert not (tmp_path / "lib" / "review" / "approved" / "adult_man_001.txt").exists()


def test_flags_empty_mask_and_edge_touch(tmp_path):
    src = make_png_folder(tmp_path, n=30)
    cv2.imwrite(str(src / "img7.png"), np.zeros((FH, FW, 4), np.uint8))
    im = walker(8)
    im[:, :FW // 2 - 22] = 0                                                  # no effect; then cut the top
    im[:40] = 0
    cv2.imwrite(str(src / "img8.png"), im)
    big = np.zeros((FH, FW, 4), np.uint8)
    cv2.rectangle(big, (0, 100), (60, FH - 1), (1, 2, 3, 255), -1)            # touches left/bottom edge
    cv2.imwrite(str(src / "img9.png"), big)
    meta = add(tmp_path, src)
    fl = {r["index"]: r["flags"] for r in meta["frames"]}
    assert "empty_mask" in fl[7]
    assert "touches_edge" in fl[9]


def test_zip_input_and_unsafe_zip(tmp_path):
    src = make_png_folder(tmp_path, n=20)
    z = tmp_path / "ped.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in sorted(src.glob("*.png")):
            zf.write(p, p.name)
    meta = add(tmp_path, z)
    assert meta["n_frames"] == 20
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.png", b"x")
    with pytest.raises(PipelineError, match="unsafe"):
        add(tmp_path, bad, asset_id="bad_zip_001")


def test_jpg_on_plain_background_is_keyed(tmp_path):
    d = tmp_path / "jpg"
    d.mkdir()
    for i in range(20):
        w = walker(i)
        bgr = np.full((FH, FW, 3), (0, 255, 0), np.uint8)
        a = w[..., 3:4] > 127
        bgr = np.where(a, w[..., :3], bgr).astype(np.uint8)
        cv2.imwrite(str(d / f"f{i:03d}.png"), bgr)
    meta = add(tmp_path, d)
    assert meta["n_frames"] == 20 and meta["frames"][3]["height_px"] > 150


def test_no_alpha_and_no_flat_background_is_a_readable_error(tmp_path):
    d = tmp_path / "photos"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(5):
        cv2.imwrite(str(d / f"p{i}.png"), rng.integers(0, 255, (FH, FW, 3), dtype=np.uint8))
    with pytest.raises(PipelineError, match="cannot be cut out"):
        add(tmp_path, d)


def test_different_sizes_are_refused(tmp_path):
    src = make_png_folder(tmp_path, n=5)
    cv2.imwrite(str(src / "img9.png"), np.zeros((100, 100, 4), np.uint8) + 255)
    with pytest.raises(PipelineError, match="different sizes"):
        add(tmp_path, src)


def test_library_sequence_runs_in_the_insertion_stage(tmp_path, monkeypatch):
    """End to end: add him to the library, then insert him into a tiny job with --sprite <library>/frames."""
    from modules.pedestrian_insertion.pedestrian_insertion import run
    src = make_png_folder(tmp_path, n=60)
    add(tmp_path, src)
    monkeypatch.chdir(tmp_path)
    W, H, n = 320, 180, 40
    root = tmp_path / "data" / "jobs" / "t" / "01_frames"
    root.mkdir(parents=True)
    for i in range(n):
        cv2.imwrite(str(root / frame_name(i)), np.full((H, W, 3), 110, np.uint8))
    (root / "metadata.json").write_text(json.dumps(
        {"fps": 10.0, "width": W, "height": H, "total_frames": n, "duration_s": 4.0, "has_audio": False}))
    res = run("t", str(root), {"sprite": str(tmp_path / "lib" / "sequences" / "adult_man_001" / "frames"),
                               "x": 0.2, "y": 0.8, "height": 0.4, "end_x": 0.8, "end_y": 0.8,
                               "start_time": 0.5, "duration": 3, "track_camera": False})
    assert res["status"] in ("ok", "warning")
    rows = list(csv.DictReader(open(Path(res["annotations"]))))
    assert len(rows) >= 20
    assert abs(float(rows[0]["height_px"]) - 0.4 * H) < 5


# ---------------- extract_pedestrian (pure helpers + fake models) ----------------
def test_iou_and_pick_target():
    assert EX.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert EX.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    dets = [(1, (0, 0, 100, 300)), (2, (40, 100, 70, 200))]
    assert EX.pick_target(dets, 200, 400)[0] == 1                               # no choice: the largest box
    assert EX.pick_target(dets, 200, 400, point=(0.275, 0.375))[0] == 2         # smallest box that holds the point
    assert EX.pick_target(dets, 200, 400, track_id=2)[0] == 2
    with pytest.raises(PipelineError):
        EX.pick_target(dets, 200, 400, track_id=9)
    with pytest.raises(PipelineError):
        EX.pick_target(dets, 200, 400, point=(0.99, 0.01))
    with pytest.raises(PipelineError):
        EX.pick_target([], 200, 400)


def test_follow_survives_an_id_switch_and_stops_when_lost():
    prev = (100, 100, 150, 250)
    assert EX.follow([(5, (102, 101, 152, 251))], 3, prev)[0] == 5              # tracker gave him a new number
    assert EX.follow([(3, (110, 100, 160, 250))], 3, prev)[0] == 3
    assert EX.follow([(7, (300, 100, 350, 250))], 3, prev) is None


def test_largest_blob_and_rgba():
    m = np.zeros((50, 50), bool)
    m[5:40, 5:20] = True
    m[45:48, 45:48] = True
    assert not EX.largest_blob(m)[46, 46] and EX.largest_blob(m)[20, 10]
    out = EX.to_rgba(np.zeros((50, 50, 3), np.uint8), m)
    assert out.shape == (50, 50, 4) and out[20, 10, 3] > 200 and out[46, 46, 3] == 0


def test_extract_with_fake_models_writes_transparent_pngs(tmp_path):
    frames = []
    for i in range(25):
        f = np.full((FH, FW, 3), 90, np.uint8)
        frames.append(f)
    person = walker(0)[..., 3] > 127
    ys, xs = np.nonzero(person)
    box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    def detect(f):
        return [(4, box), (9, (0.0, 0.0, 10.0, 12.0))]

    def segment(f, b):
        return person

    r = EX.extract(frames, detect, segment, tmp_path / "out", point=(0.5, 0.6))
    assert r["track_id"] == 4 and r["written"] == 25 and r["lost_at"] is None
    im = cv2.imread(str(tmp_path / "out" / "frame_00024.png"), cv2.IMREAD_UNCHANGED)
    assert im.shape == (FH, FW, 4) and im[..., 3].max() == 255
    lst = EX.extract(frames, detect, segment, tmp_path / "out2", list_only=True)
    assert len(lst["candidates"]) == 2 and (tmp_path / "out2" / "candidates.jpg").exists()
    # and the output can go straight into the library
    meta = add(tmp_path, tmp_path / "out")
    assert meta["n_frames"] == 25


def test_extract_stops_when_the_track_is_lost(tmp_path):
    frames = [np.zeros((FH, FW, 3), np.uint8) for _ in range(10)]
    box = (50.0, 50.0, 100.0, 250.0)
    mask = np.zeros((FH, FW), bool)
    mask[50:250, 50:100] = True
    calls = {"n": 0}

    def detect(f):
        calls["n"] += 1
        return [(1, box)] if calls["n"] <= 4 else []

    r = EX.extract(frames, detect, lambda f, b: mask, tmp_path / "o")
    assert r["written"] == 4 and r["lost_at"] == 4
