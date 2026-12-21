# Pedestrian insertion stage (Member 3)

Folder: `modules/pedestrian_insertion/`. Entry point: `pedestrian_insertion.run(job_id, input_dir, options, progress=None)`.
It reads `frame_*.png` from `input_dir` and `01_frames/metadata.json`, and writes `05_pedestrians/` (same frame names and count, `DONE` last).
Frames outside the walk are hard links to the input frames (no extra disk space).

## Workflow

1. **Extract the pedestrian** with `Pedestrian_Extraction_SAM2_YOLO.ipynb` from a clip of someone walking (side-on, 2 to 4 s, many consecutive frames). Use the transparent PNGs from the notebook (`pedestrian_transparent_results.zip`). JPG pictures on a plain background also work (the colour is detected from the picture edges, or set `bg_color`).
2. **Choose the path**: `python -m tools.pick_pedestrian_path --job <job> --time <second>` (click start feet, start head, end feet, end head).
3. **Check the placement**: run the stage with `preview_only` (writes `<job>/05_pedestrians_preview.jpg`, three ghost pedestrians along the path).
4. **Run the stage**, then export with `video_export` and check detection with `python -m tools.verify_pedestrian_detection --job <job>`.

## Options (all optional)

| Option | Default | Meaning |
|---|---|---|
| `sprite` | placeholder | ZIP / folder of pedestrian pictures, or one RGBA PNG (he then stands still) |
| `x`, `y` | 0.58, 0.66 | feet at the START, fraction of frame width / height |
| `height` | 0.27 | person height at the start, fraction of frame height |
| `end_x`, `end_y`, `end_height` | none | feet and height at the END. Without an end point he stands still at (x, y) |
| `start_time`, `duration` | 0 s, 6 s when walking (whole video when standing) | when he appears and how long the walk takes |
| `flip` | false | mirror the pictures (if he faces the wrong way) |
| `bg_color` | auto | `auto`, `black`, `white` or `"r,g,b"` for JPG pictures |
| `cadence`, `sprite_fps` | automatic | steps per second / playback rate; by default chosen from his walking speed so the feet do not slide |
| `color_match`, `shadow`, `shadow_dx`, `blur`, `noise` | 0.6, 0.35, 0, 0.7, 1.5 | lighting match, ground shadow strength and lean, softness and grain to match the video |
| `fade` | 0.3 s walking / 0 standing | fade in/out at the ends of the walk |
| `foot_offset` | 0 | fraction of his height, + moves him down (fixes floating feet) |
| `occlude` | false | nearer vehicles/people are drawn in front of him (needs `ultralytics`, model `seg_model`) |
| `auto_window` | false | moves the walk to the clear, steady moment nearest to `start_time` (needs `ultralytics`) |
| `track_camera` | automatic | **for a driving car.** By default the stage measures the road motion and switches this on by itself. It tracks the road surface (homography of the ground plane) so he stays where he is on the road: he gets bigger and lower in the picture as the car approaches, and is hidden once the car has passed him or he is behind the bonnet. `true` / `false` force it (CLI: `--track-camera`, `--no-track-camera`) |
| `auto_distance`, `min_height` | true, 0.07 | with ground tracking: if the car would drive past him too soon, he is started farther up the road, but never smaller than `min_height` (fraction of the frame height) at the start; a warning says how far he was moved |
| `horizon_y` | auto | horizon row as a fraction of the frame height (needed by `track_camera`; estimated from the two heights you click, else 0.47) |
| `hood_y` | 0.80 | with `track_camera`: he is hidden below this row (the car's bonnet) |
| `preview_only` | false | only write the preview image |

The result dictionary has `status` (`ok` or `warning`), `warnings`, `window` (first and last+1 frame of the walk) and `annotations`.

## Outputs in `05_pedestrians/`

- `annotations.csv`: ground-truth box of the visible pedestrian per frame (`frame, time, x1, y1, x2, y2, vis, height_px`; `vis` is the visible share, below 1 when he is cut by the frame edge, hidden by an occluder or fading).
- `pedestrian_info.json`: the window, number of pictures, loop length, playback rate and all options used.

## Smooth walking

The pictures are not played as one long clip. A real walk contains moments that never repeat (a hand to the face, looking around), and looping them would repeat the gesture again and again. The stage finds the stretch of pictures that forms a clean walking cycle (its end matches its start and it repeats itself), uses only that, and cross-fades the wrap. If less than half of the pictures are usable the result carries a warning: extract a longer, steadier walk (2 to 4 s of plain walking, no gestures). The tracked position and size on a driving car are also de-jittered.

## Limits

- **Moving car.** Without `track_camera` he is fixed to the picture, so on a driving car the road rushes past under him (he seems to skate). With `track_camera` he stays on the road, but a car at highway speed (44 mph is about 20 m/s) passes him within a couple of seconds, so he is only on screen for a short time: start him far up the road (feet just below the horizon, small), use a short `duration` (2 to 3 s) and expect him to disappear when the car reaches him. With the default `auto_distance` the stage does the moving for you and writes a warning with the new distance and how long he is on screen. For a long, calm crossing use a part of the video where the car is slow or stopped.
- `track_camera` follows the road surface; vehicles driving on the road are handled by RANSAC but a very empty or blurred road (or fast turns) can make the tracking drift.
- `auto_window` cannot be combined with `track_camera` yet (choose `start_time` yourself using the preview).
- `occlude` and `auto_window` depend on YOLO finding the vehicles; a missed vehicle is not avoided.
- Shadow direction is a simple option (`shadow_dx`), not estimated from the scene.
- The cut-out quality comes from the pictures you give: white road paint or other background that was left inside the mask (for example a pale patch at the feet) shows up in the video. Re-extract with a tighter mask if you see it.
- Detection rate in YOLO depends on the pictures: use sharp, side-on, well-cut pedestrian pictures and a person height of at least about 0.15 of the frame height (about 0.08 is still found at a distance by larger models).
