# Dashcam Video Editing: Video Pipeline and Frame Delay Studio

Video pipeline for the **Dashcam Video Editing & Scene Modification** team project (car-to-auto-rickshaw cockpit replacement, frame delay, pedestrian insertion). This is **Member 1's part**: video preprocessing, frame extraction, frame delay (frame hold) and final video export.

It comes in two forms:

- **Frame Delay Studio**, a local web app (`app.py`). Pick a video, hold one or more frames for a chosen time, and compare the original with the delayed video side by side. No frames are saved to disk.
- **Pipeline modules and command-line tools**, which write numbered PNG frames and a `metadata.json`. The other team members' stages read from and write to this format, so naming, timestamps and folder layout follow a fixed contract: [`documentation/data_contract.md`](documentation/data_contract.md).

## Contents

- [Requirements](#requirements)
- [Frame Delay Studio (web app)](#frame-delay-studio-web-app)
- [Pipeline: what it does](#pipeline-what-it-does)
- [Quick start (command line)](#quick-start-command-line)
- [Tools](#tools)
- [Folder structure](#folder-structure)
- [For Member 2 and Member 3](#for-member-2-and-member-3)
- [Notes](#notes)

## Requirements

- Python 3.10 or newer (tested on Python 3.14, Windows 11).
- **FFmpeg and ffprobe** on your `PATH`. They are programs, not pip packages. Check with `ffmpeg -version`.
- Python packages:

```
pip install -r requirements.txt
```

`requirements.txt` covers the pipeline (`opencv-python`, `numpy`, and `pytest` as an optional extra). The web app additionally needs **Flask**, which is not in that file yet:

```
pip install flask
```

The app's "Choose a folder / Choose a file" buttons use Python's `tkinter`. If it is missing, start the app with `--videos` instead (see below).

## Frame Delay Studio (web app)

Run from the project root:

```
python app.py --videos "C:\path\to\your\videos"
```

Then open <http://127.0.0.1:5000>.

| Option | Default | Meaning |
|---|---|---|
| `--videos` | `data/input` | Folder with your videos (`.ts`, `.mp4`, `.mov`, `.mkv`, `.avi`, `.m4v`) |
| `--port` | `5000` | Port to serve on (the app only listens on `127.0.0.1`) |

**How to use it**

1. **Choose the video.** Pick one from the list, or use *Choose a folder* / *Choose a file*. Set how many seconds to use (0 = the whole video) and how often to show a thumbnail (0 = every frame, capped at 3000 thumbnails), then click *Extract frames*. You can stop an extraction while it runs.
2. **Choose the frames to hold.** Click a thumbnail to pick a frame, then enter the delay in milliseconds. You can add up to 20 holds, one per frame, each between 1 and 10000 ms. The page previews the extra frames, the delay actually applied and the new video length before you export. A delay shorter than one frame is rejected.
3. **Export and compare.** Choose *preview* (faster) or final quality. The delayed video is shown next to the original, and both can be downloaded. The export reports whether the frame count and duration match what was expected.

**How it works.** The app is built on FFmpeg and keeps things light:

- It makes a browser-playable H.264 copy of the video (the "without delay" video). If the source is already H.264 with `yuv420p`, it is copied without re-encoding.
- Thumbnails and frame previews are JPEGs held in memory. A full-size frame can be downloaded as PNG.
- The delayed video repeats each chosen frame `round(delay_ms * fps / 1000)` times. The audio is paused at each hold and filled with matching silence, so sound and picture stay in sync.
- Only one video is kept at a time, and only one heavy task runs at a time.
- Temporary files live in `dashcam_studio` inside your system temp folder and are deleted when you close the app. *Clear temporary files* in the page does the same on demand.

The page is served from `web/index.html`. If the browser shows "The page file was not found", the file in `web/` has a different name (for example `index (5).html`). Rename it to `index.html`.

## Pipeline: what it does

1. **Validate and read a video:** checks the file type, reads FPS, resolution, frame count, duration and audio with `ffprobe` and OpenCV, and converts variable-frame-rate videos to a constant frame rate.
2. **Extract frames:** saves every frame as `frame_00000.png, frame_00001.png, ...` with a `metadata.json` (fps, size, timestamps) and extracts the audio as 44.1 kHz stereo WAV. An optional resize (for example 1280 px wide) keeps 4K videos manageable.
3. **Frame delay (frame hold):** freezes a chosen frame for a chosen time in milliseconds. The number of duplicate frames is `round(delay_ms * fps / 1000)`. Several holds at once are supported, and the audio is rebuilt with silence at each hold so sound and picture stay in sync.
4. **Export:** encodes the latest frames folder to an H.264 `final.mp4` (plays in browsers) and checks it with `ffprobe`.
5. **UI helpers:** thumbnails, frame limits and a delay preview for a front end, plus a `status.json` progress file for a progress bar.

Generated output goes to `data/jobs/<job_id>/` (frames, delayed frames, logs, final video). It is not stored in Git.

## Quick start (command line)

Run everything **from the project root** with `python -m ...`.

**1. Check a video**

```
python -m modules.video_processing.video_preprocessing --video data/input/test_10s.mp4
```

**2. Extract frames** (use `--width 1280` for large videos)

```
python -m modules.video_processing.frame_extraction --video data/input/test_10s.mp4 --job demo --width 1280
```

**3. Apply a frame hold** (hold frame 50 for 500 ms)

```
python -m modules.video_processing.frame_delay --job demo --frame 50 --delay-ms 500
```

Other ways to choose the hold:

```
python -m modules.video_processing.frame_delay --job demo --time 1.67 --delay-ms 500
python -m modules.video_processing.frame_delay --job demo --holds-json "[{\"frame\":50,\"delay_ms\":500},{\"frame\":200,\"delay_ms\":1000}]"
```

Add `--no-audio` to skip the audio fix and get a muted result.

**4. Export the video**

```
python -m modules.video_processing.video_export --job demo
```

The result is `data/jobs/demo/output/final.mp4`. Options: `--preset` (`final` or `preview`), `--mute`, and `--frames-dir` to export a specific frames folder instead of the latest one.

## Tools

**Scan a folder of videos** (FPS, size, duration, audio and variable frame rate, written to a CSV)

```
python -m tools.scan_videos --folder path/to/videos --csv scan_report.csv
```

**Process every video in a folder.** Cuts a short clip, extracts, delays and exports. One bad file never stops the batch, and re-running skips finished videos.

```
python -m tools.batch_process --folder path/to/videos --seconds 10 --width 1280 --frame 50 --delay-ms 500
```

Other options: `--out` (default `data/batch`), `--start`, `--quality`, `--limit` and `--keep-frames`.

**Run the frame-delay checks and write a report**

```
python -m tools.delay_test_report --videos data/input --out documentation/test_report.md
```

Without `--out` the report is written to `documentation/test_report_frame_delay.md`.

**Run the unit tests**

```
python -m pytest tests
```

## Folder structure

```
app.py                   Frame Delay Studio: local Flask web app
web/                     the app's page (index.html)
common/                  shared helpers
    paths.py                 job folders, frame names, "latest finished frames" lookup
    status.py                status.json progress reporting
    errors.py                PipelineError (readable errors)
    utils.py                 run ffmpeg/ffprobe, atomic JSON writes
    common.py                older all-in-one copy of the helpers above
modules/video_processing/
    video_preprocessing.py   validate video, probe properties, fix variable frame rate
    frame_extraction.py      extract frames, metadata.json and audio
    frame_delay.py           frame hold and matching audio
    video_export.py          encode final.mp4 and verify it
    ui_helpers.py            thumbnails, limits and preview for a front end
tools/
    scan_videos.py           scan a folder of videos and report FPS, size, duration, audio
    batch_process.py         run the whole pipeline on every video in a folder
    delay_test_report.py     run the frame-delay checks and write a test report
tests/                   unit tests (frame delay, status and UI helpers)
documentation/
    data_contract.md         naming, folders and function rules for the whole team
    test_report_frame_delay.md   result of the frame-delay tests
    sample_metadata.json     example metadata.json
data/input/              small test clips (the large dashcam videos are not stored in Git)
scan_report.csv          scan of the dashcam videos
requirements.txt         Python packages
```

## For Member 2 and Member 3

- Follow [`documentation/data_contract.md`](documentation/data_contract.md): frame names, job folders, `DONE` markers and the `run(job_id, input_dir, options, progress)` function shape.
- Read the video facts (fps, width, height, total frames, audio) from `01_frames/metadata.json`.
- **Frame delay is always applied last**, after cockpit and pedestrian stages, so frame numbers and timestamps stay on the original timeline until then.
- `modules/video_processing/ui_helpers.py` provides these functions for a front end:

| Function | Gives the app |
|---|---|
| `get_option_limits(job_id)` | fps, total frames, min/max frame and delay |
| `get_thumbnails(job_id)` | small preview images with frame numbers and timestamps |
| `get_frame_path(job_id, frame)` | full-size frame for a bigger preview |
| `preview_hold(job_id, frame, delay_ms)` | extra frames, applied delay and new length before running |

- Progress for a progress bar: `from common.status import read_status`.
- Export from code: `video_export.run(job_id, options={"quality": "final", "mute": False})`.

`app.py` is a standalone tool for trying out frame holds quickly. It does not use the job folders above, so it is not part of the stage-to-stage pipeline.

## Notes

- Videos, GPS logs (`.NMEA`) and the `data/jobs/` folder are **not stored in Git** (see `.gitignore`). Only small test clips in `data/input/` are kept.
- A 4K PNG frame is about 10-15 MB, so one 60 s 4K clip can need 20 GB or more with the command-line pipeline. Use `--width 1280` while developing. The web app does not have this problem because it does not save frames.
- Frame delay is a **frame hold** (the picture freezes), not slow motion.
- Always play the exported H.264 `final.mp4`, not the original `.TS` files, in the browser.