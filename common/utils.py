import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from common.errors import PipelineError


def run_cmd(cmd: list, what: str) -> subprocess.CompletedProcess:
    """Run an external tool (ffmpeg/ffprobe). Raise a readable error if it fails."""
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise PipelineError(
            f"Could not find '{cmd[0]}' while trying to {what}. "
            f"Install FFmpeg and make sure 'ffmpeg -version' works in the terminal."
        )
    if res.returncode != 0:
        tail = res.stderr.strip().splitlines()[-5:]
        raise PipelineError(f"Failed to {what}. Tool said: " + " | ".join(tail))
    return res


def write_json_atomic(path: Path, data) -> None:
    """Write to a temp file first, then rename: nobody ever reads half a file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


_LOCKED_HELP = (
    "Windows would not let the program {action} '{path}'. This usually happens when the project is inside a "
    "OneDrive folder (or another synced/backed-up folder), or when antivirus / File Explorer is looking at the "
    "folder at that moment. Fix: move the whole project to a normal folder such as C:\\dashcam (not inside "
    "OneDrive/Desktop/Documents), or pause OneDrive syncing, close File Explorer windows that show the folder, "
    "and run again. (Original error: {err})"
)


def safe_rename(src, dst, tries: int = 12) -> None:
    """Rename/replace a file or folder. On Windows, OneDrive, antivirus or the search indexer briefly lock freshly
    written folders (PermissionError), so retry for a few seconds; if it is still locked, copy instead of rename;
    only then give a readable error."""
    src, dst = Path(src), Path(dst)
    delay, last = 0.1, None
    for _ in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last = e
            time.sleep(delay)
            delay = min(delay * 1.6, 1.5)
    try:                                              # still locked: copy, then try to clean up the source
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
            shutil.rmtree(src, ignore_errors=True)
        else:
            shutil.copy2(src, dst)
            try:
                src.unlink()
            except OSError:
                pass
    except OSError as e:
        raise PipelineError(_LOCKED_HELP.format(action=f"rename {src.name} to {dst.name} in", path=dst.parent,
                                                err=e or last))


def safe_rmtree(path, tries: int = 12) -> None:
    """Delete a folder with retries (same Windows/OneDrive locking problem as safe_rename)."""
    path = Path(path)
    delay, last = 0.1, None
    for _ in range(tries):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except PermissionError as e:
            last = e
            time.sleep(delay)
            delay = min(delay * 1.6, 1.5)
    raise PipelineError(_LOCKED_HELP.format(action="delete", path=path, err=last))
