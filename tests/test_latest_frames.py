"""latest_frames_dir picks the most recently finished stage, so an old 07_delayed does not hide a new pedestrian."""
import os
from pathlib import Path

from common.paths import latest_frames_dir, stale_stage_folders


def finish(job, name, age_s):
    d = Path(job) / name
    d.mkdir(parents=True, exist_ok=True)
    done = d / "DONE"
    done.write_text("")
    t = 1_700_000_000 + age_s
    os.utime(done, (t, t))


def test_old_delayed_folder_is_not_used_after_a_newer_pedestrian_stage(tmp_path):
    finish(tmp_path, "01_frames", 0)
    finish(tmp_path, "07_delayed", 10)          # made earlier, before the pedestrian existed
    finish(tmp_path, "05_pedestrians", 50)      # newer
    chosen = latest_frames_dir(tmp_path)
    assert chosen.name == "05_pedestrians"
    assert stale_stage_folders(tmp_path, chosen) == ["07_delayed"]


def test_normal_order_still_picks_the_last_stage(tmp_path):
    finish(tmp_path, "01_frames", 0)
    finish(tmp_path, "05_pedestrians", 10)
    finish(tmp_path, "07_delayed", 20)
    chosen = latest_frames_dir(tmp_path)
    assert chosen.name == "07_delayed" and stale_stage_folders(tmp_path, chosen) == []
    assert latest_frames_dir(tmp_path, exclude=("07_delayed",)).name == "05_pedestrians"
