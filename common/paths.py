from pathlib import Path

DEFAULT_JOBS_ROOT = Path("data/jobs")
FRAME_DIGITS = 5          # frame_00000.png  (see documentation/data_contract.md)
FRAME_EXT = ".png"


def frame_name(i: int) -> str:
    """Frame 100 -> 'frame_00100.png'. Frames are numbered from 0."""
    return f"frame_{i:0{FRAME_DIGITS}d}{FRAME_EXT}"


def job_dir(job_id: str, root=DEFAULT_JOBS_ROOT) -> Path:
    return Path(root) / job_id


# Stage folders from newest to oldest. "Latest frames" = first one that is finished.
STAGE_FOLDERS = ["07_delayed", "06_composited", "05_pedestrians", "03_background", "01_frames"]


def latest_frames_dir(job, exclude=()) -> Path:
    """The most recently finished frames folder of a job (a folder is finished when it has a DONE file).
    "Most recent" = the newest DONE file, so an OLD folder from an earlier run (for example a 07_delayed made
    before the pedestrian was inserted) is not picked by mistake. If two are equally new, the later stage wins."""
    from common.errors import PipelineError
    job = Path(job)
    found = []
    for rank, name in enumerate(STAGE_FOLDERS):
        if name in exclude:
            continue
        done = job / name / "DONE"
        if done.exists():
            found.append((done.stat().st_mtime_ns, -rank, job / name))
    if found:
        return max(found)[2]
    raise PipelineError(
        f"No finished frames folder found in {job}. Run frame extraction first "
        f"(python -m modules.video_processing.frame_extraction --video ... --job ...)."
    )


def stale_stage_folders(job, chosen) -> list:
    """Finished folders of LATER pipeline stages than `chosen` that are older than it (so they were not used)."""
    job, chosen = Path(job), Path(chosen)
    if chosen.name not in STAGE_FOLDERS:
        return []
    rank = STAGE_FOLDERS.index(chosen.name)
    return [n for n in STAGE_FOLDERS[:rank] if (job / n / "DONE").exists()]
