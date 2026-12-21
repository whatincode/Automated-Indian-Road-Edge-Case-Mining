# Dashcam Video Editing: Video Pipeline and Pedestrian Insertion

Part of the **Dashcam Video Editing & Scene Modification** team project (car-to-auto-rickshaw cockpit replacement, frame delay, pedestrian insertion).

This repository holds the **video pipeline** (video preprocessing, frame extraction, frame delay / frame hold and final video export) and the **pedestrian insertion stage** (a pedestrian walks across the road, with a website and a batch tool; see the section below). Every other module receives its frames from this pipeline and hands frames back to it, so numbering, timestamps and folder layout follow a fixed contract (see [`documentation/data_contract.md`](../../documentation/data_contract.md)).

## What it does

1. **Validate and read a video:** checks the file type, reads FPS, resolution, frame count, duration and audio with `ffprobe` and OpenCV, and converts variable-frame-rate videos to a constant frame rate.
2. **Extract frames:** saves every frame as `frame_00000.png, frame_00001.png, ...` with a `metadata.json` (fps, size, timestamps) and extracts the audio as 44.1 kHz stereo WAV. An optional resize (for example 1280 px wide) keeps 4K videos manageable.
3. **Frame delay (frame hold):** freezes a chosen frame for a chosen time in milliseconds. The number of duplicate frames is `round(delay_ms * fps / 1000)`. Several holds at once are supported, and the audio is rebuilt with silence at each hold so sound and picture stay in sync.
4. **Pedestrian insertion:** a pedestrian walks across the road. His size follows the road perspective automatically (small far away, large near the car), so only the path has to be chosen: two clicks on the website, or none with the automatic path and the batch tool.
5. **Export:** encodes the latest frames folder to an H.264 `final.mp4` (plays in browsers) and checks it with `ffprobe`.
6. **UI helpers:** thumbnails, frame limits and a delay preview for the Streamlit app, plus a `status.json` progress file for the progress bar.

## Requirements

- Python 3.10 or newer (tested on Python 3.14, Windows 11)
- **FFmpeg and ffprobe** installed and available in `PATH` (they are programs, not pip packages). Check with `ffmpeg -version`.
- Python packages:

```
pip install -r requirements.txt
pip install flask          # only for the websites (studio.py / app.py)
```

## Folder structure

```
studio.py                the website: Frame Delay Studio (/) and Pedestrian Studio (/pedestrian)
app.py                   Frame Delay Studio on its own (used by studio.py)
pedestrian_web.py        the Pedestrian Studio pages and API (used by studio.py)
web/                     index.html (Frame Delay Studio), pedestrian.html (Pedestrian Studio)
common/                  shared helpers: paths, errors, status/progress, command runner
modules/pedestrian_insertion/
    pedestrian_insertion.py  the stage: run(job_id, input_dir, options, progress) -> 05_pedestrians/
    sprites.py               pedestrian pictures (transparent PNG / JPG on plain background) -> walk cycle
    compositing.py           blending, shadow, lighting match, occlusion, camera tracking, horizon measuring
    perspective.py           perspective helpers and the automatic walking path
    window.py                picks a clear moment for the walk (needs ultralytics)
modules/video_processing/
    video_preprocessing.py   validate video, probe properties, fix variable frame rate
    frame_extraction.py      extract frames, metadata.json and audio
    frame_delay.py           frame hold and matching audio
    video_export.py          encode final.mp4 and verify it
    ui_helpers.py            thumbnails, limits and preview for the app
tools/
    scan_videos.py           scan a folder of videos and report FPS, size, duration, audio
    batch_process.py         run the whole pipeline on every video in a folder
    batch_pedestrian.py      insert an automatically placed pedestrian into every video of a folder
    delay_test_report.py     run the frame-delay checks and write a test report
    pick_pedestrian_path.py  older OpenCV window to click the path (the website is easier)
    verify_pedestrian_detection.py  check that YOLO detects the inserted pedestrian (needs ultralytics)
tests/                   unit tests
documentation/
    data_contract.md         naming, folders and function rules for the whole team
    test_report_frame_delay.md   result of the frame-delay tests
    pedestrian_insertion.md  options, workflow and limits of the pedestrian stage
    sample_metadata.json     example metadata.json
data/input/              small test clips (the large dashcam videos are not stored in Git)
scan_report.csv          scan of the dashcam videos
```

Generated output goes to `data/jobs/<job_id>/` (frames, delayed frames, logs, final video). It is not stored in Git.

## Quick start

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

**4. Export the video**

```
python -m modules.video_processing.video_export --job demo
```

The result is `data/jobs/demo/output/final.mp4`.

## Tools

**Scan a folder of videos**

```
python -m tools.scan_videos --folder path/to/videos --csv scan_report.csv
```

**Process every video in a folder** (cut a short clip, extract, delay, export; one bad file never stops the batch, and re-running skips finished videos)

```
python -m tools.batch_process --folder path/to/videos --seconds 10 --width 1280 --frame 50 --delay-ms 500
```

**Run the frame-delay checks and write a report**

```
python -m tools.delay_test_report --videos data/input --out documentation/test_report.md
```

**Run the unit tests**

```
python -m pytest tests
```

## For other modules

- Follow [`documentation/data_contract.md`](../../documentation/data_contract.md): frame names, job folders, `DONE` markers and the `run(job_id, input_dir, options, progress)` function shape.
- Read the video facts (fps, width, height, total frames, audio) from `01_frames/metadata.json`.
- **Frame delay is always applied last**, after cockpit and pedestrian stages, so frame numbers and timestamps stay on the original timeline until then.
- For the Streamlit app, `modules/video_processing/ui_helpers.py` provides:

| Function | Gives the app |
|---|---|
| `get_option_limits(job_id)` | fps, total frames, min/max frame and delay |
| `get_thumbnails(job_id)` | small preview images with frame numbers and timestamps |
| `get_frame_path(job_id, frame)` | full-size frame for a bigger preview |
| `preview_hold(job_id, frame, delay_ms)` | extra frames, applied delay and new length before running |

- Progress for the app's progress bar: `from common.status import read_status`.
- Export from the app: `video_export.run(job_id, options={"quality": "final", "mute": False})`.

## Pedestrian insertion

Walks an extracted pedestrian across the road. Full options and limits: [`documentation/pedestrian_insertion.md`](documentation/pedestrian_insertion.md).

**His size is never chosen by hand.** It is computed for every frame as `size × (feet row − horizon row)`, where `size` is the person height divided by the camera height (default 1.2). So he is small far away and large near the car, on the whole path and also while the car drives towards him. The horizon row is measured from the car's motion (focus of expansion of the optical flow); for a parked car it falls back to 0.47 of the frame height. His walking speed is constant on the ground.

### Option A: the website (you place him with two clicks)

```
pip install flask
python studio.py --videos "C:\path\to\videos"      # videos folder is optional (default data/input)
```

Open **http://127.0.0.1:5000/pedestrian** (the Frame Delay Studio is at `/`, on the same server).

1. Choose the video and press **Load frames** (once per video).
2. Move the slider to the moment he should appear. The dashed line is the detected horizon; correct the "Horizon row" number only if it is clearly wrong.
3. Click **twice** on the road: where his feet start, then where his feet end. Or tick **Auto path** for no clicking ("New random path" gives another one).
4. Choose the pedestrian ZIP (a `.zip` next to `studio.py` is listed automatically). If he looks too small or too big everywhere, change the **Pedestrian size** slider.
5. **Check placement**, then **Generate video**. The result is in `data\jobs\<video name>\output\final_<time>.mp4`. Each run keeps its command so runs can be compared.

### Option B: many videos, no clicking

```
python -m tools.batch_pedestrian --folder path/to/videos --sprite pedestrian.zip --start 5 --seconds 12
```

Per video: cut a clip, extract frames, measure the horizon, choose an automatic path (random per video), insert him, export. Results: `data/batch_ped/results/<video>_ped.mp4` and `data/batch_ped/batch_report.csv`. One bad file never stops the batch and re-running skips finished videos. Useful options: `--appear` (second he appears), `--walk` (seconds), `--size`, `--seed`, `--limit 2` (test on two videos first).

### Option C: command line for one video

```
# 1. check the placement (writes data/jobs/demo/05_pedestrians_preview.jpg, no frames are changed)
python -m modules.pedestrian_insertion.pedestrian_insertion --job demo --sprite pedestrian.zip --x 0.30 --y 0.60 --end-x 0.55 --end-y 0.60 --start-time 3 --duration 4 --preview-only

# 2. run the stage (same command without --preview-only); add --occlude and/or --auto-window if ultralytics is installed
python -m modules.pedestrian_insertion.pedestrian_insertion --job demo --sprite pedestrian.zip --x 0.30 --y 0.60 --end-x 0.55 --end-y 0.60 --start-time 3 --duration 4

# no clicking at all: automatic path (the same --seed always gives the same path)
python -m modules.pedestrian_insertion.pedestrian_insertion --job demo --sprite pedestrian.zip --auto-path --seed 7 --start-time 3

# 3. export and check that YOLO detects him
python -m modules.video_processing.video_export --job demo
python -m tools.verify_pedestrian_detection --job demo
```

`--sprite` is a ZIP/folder of the pedestrian pictures (transparent PNGs from the notebook, or JPG/PNG on a plain background) or one transparent PNG (he then just stands still). Positions are fractions of the frame (0 = left / top, 1 = right / bottom), so they work at any working resolution, and they are where his **feet** are.

Perspective options: `--size` (person height / camera height, default 1.2), `--horizon-y` (horizon row, default: measured from the video), `--auto-path` and `--seed`. The older `--height` still works and only calibrates `--size`; `--end-height` is ignored because the height at the end follows from the perspective. His feet must be below the horizon line, otherwise the stage stops with a message.

## Windows tip: keep the project out of OneDrive

Frame folders contain thousands of PNG files. If the project is inside OneDrive (for example `Desktop` or `Documents`), OneDrive/antivirus can lock the folders and show red sync errors. The code retries and works around short locks, but the safest setup is a normal folder such as `C:\\dashcam\\`. Share only the code (Git) and the final videos.

## Notes

- Videos, GPS logs (`.NMEA`) and the `data/jobs/` folder are **not stored in Git** (see `.gitignore`). Only small test clips in `data/input/` are kept.
- A 4K PNG frame is about 10-15 MB, so one 60 s 4K clip can need 20 GB or more. Use `--width 1280` while developing.
- On a **driving** car (for example 44 mph) the stage notices the moving road and keeps him fixed on the road by itself (`--track-camera` / `--no-track-camera` force it). The car then drives towards him, so he is only visible for a second or two; if your path is too close to the car he is started farther up the road and the result says so (see the warnings). The automatic path therefore starts him far up the road. For a long calm crossing use a slow/stopped part of the video (`--auto-window` can find a still moment).
- If the horizon line looks wrong (for example the car was standing still during the measuring), type the value yourself: `--horizon-y 0.45` or the "Horizon row" box.
- Frame delay is a **frame hold** (the picture freezes), not slow motion.
- Always play the exported H.264 `final.mp4`, not the original `.TS` files, in the browser.
