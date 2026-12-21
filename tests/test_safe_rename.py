"""safe_rename / safe_rmtree: Windows + OneDrive/antivirus can lock a freshly written folder for a moment."""
import os
from pathlib import Path

import pytest

from common import utils
from common.errors import PipelineError


def make_dir(p, n=3):
    p.mkdir()
    for i in range(n):
        (p / f"frame_{i:05d}.png").write_bytes(b"x" * 10)
    return p


def test_normal_rename(tmp_path):
    src = make_dir(tmp_path / "a.tmp")
    utils.safe_rename(src, tmp_path / "a")
    assert not src.exists() and len(list((tmp_path / "a").iterdir())) == 3


def test_retries_when_the_folder_is_briefly_locked(tmp_path, monkeypatch):
    src = make_dir(tmp_path / "a.tmp")
    real, calls = os.replace, {"n": 0}

    def flaky(s, d):
        calls["n"] += 1
        if calls["n"] < 4:
            raise PermissionError(5, "Access is denied")
        return real(s, d)

    monkeypatch.setattr(utils.os, "replace", flaky)
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    utils.safe_rename(src, tmp_path / "a")
    assert calls["n"] == 4 and (tmp_path / "a").is_dir()


def test_falls_back_to_copy_when_rename_stays_locked(tmp_path, monkeypatch):
    src = make_dir(tmp_path / "a.tmp")

    def locked(s, d):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(utils.os, "replace", locked)
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    utils.safe_rename(src, tmp_path / "a")
    assert len(list((tmp_path / "a").iterdir())) == 3 and not src.exists()


def test_readable_error_when_nothing_works(tmp_path, monkeypatch):
    src = make_dir(tmp_path / "a.tmp")

    def locked(s, d):
        raise PermissionError(5, "Access is denied")

    def no_copy(*a, **k):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(utils.os, "replace", locked)
    monkeypatch.setattr(utils.shutil, "copytree", no_copy)
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    with pytest.raises(PipelineError, match="OneDrive"):
        utils.safe_rename(src, tmp_path / "a")


def test_safe_rmtree_retries_and_reports(tmp_path, monkeypatch):
    d = make_dir(tmp_path / "d")
    real, calls = utils.shutil.rmtree, {"n": 0}

    def flaky(p, *a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(5, "Access is denied")
        return real(p, *a, **k)

    monkeypatch.setattr(utils.shutil, "rmtree", flaky)
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    utils.safe_rmtree(d)
    assert not d.exists()
    utils.safe_rmtree(tmp_path / "does_not_exist")                       # no error

    def always(p, *a, **k):
        raise PermissionError(5, "Access is denied")

    d2 = make_dir(tmp_path / "d2")
    monkeypatch.setattr(utils.shutil, "rmtree", always)
    with pytest.raises(PipelineError, match="OneDrive"):
        utils.safe_rmtree(d2)
