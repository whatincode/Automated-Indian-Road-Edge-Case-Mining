# Pedestrian library and adding a new pedestrian (Member 3)

Implements sections 5-6 and 10 of *Indian Pedestrian Dataset and Insertion Pipeline* (7 Dec 2026).

## 1. Add a new pedestrian: the short version

```
# A. cut him out of a clip (needs: pip install ultralytics)         -> transparent PNGs in ped_raw/
python -m tools.extract_pedestrian --video clip.mp4 --start-time 2 --end-time 5 --out ped_raw --list
python -m tools.extract_pedestrian --video clip.mp4 --start-time 2 --end-time 5 --out ped_raw --pick 0.62,0.70
#    (or skip A if you already have a ZIP of transparent PNGs, e.g. from the notebook)

# B. check and store him in the library
python -m tools.add_pedestrian --src ped_raw --id saree_woman_001 --source-dataset Padik --source-clip clip_0042 ^
    --frames 120-188 --clothing saree --view side-left --direction left-to-right --motion normal-walk ^
    --license "see dataset terms" --attribution "Padik PDI"

# C. look at pedestrian_library\sequences\saree_woman_001\frames\ and review\needs_correction\saree_woman_001.txt
#    fix problems, re-run B with --overwrite (add --approve when clean)

# D. put him in a video (job "demo" must already have extracted frames)
powershell -ExecutionPolicy Bypass -File .\run_new_pedestrian.ps1 -Id saree_woman_001 -PreviewOnly
powershell -ExecutionPolicy Bypass -File .\run_new_pedestrian.ps1 -Id saree_woman_001
```
(`^` is the Windows line-continuation; in PowerShell use a backtick, or write it on one line.)

## 2. Folder layout (as in the document)

```
pedestrian_library/
  sequences/<id>/frames/   RGBA PNG, one per picture (this folder is what you pass as --sprite)
  sequences/<id>/masks/    binary masks
  sequences/<id>/metadata.json   tags, per-picture bbox, FOOT ANCHOR, height, flags, walking cycle
  still_cutouts/  source_frames/  (for you; the tools do not write there)
  annotations/pedestrian_metadata.csv   one row per asset
  review/approved/  review/needs_correction/   one report .txt per asset
```
Do not point `--sprite` at `sequences/<id>` itself: the loader reads every PNG below the folder, masks included.

## 3. What add_pedestrian checks

| Flag | Meaning | Usual fix |
|---|---|---|
| `empty_mask` | no person in that picture | drop the picture or redo the mask |
| `touches_edge` | person cut by the picture border | extract from a wider frame |
| `size_jump` | height differs >15 % from neighbours | mask leaked into a neighbour / shadow |
| `mask_flicker` | mask area differs >30 % from neighbours | redo masks around saree, dupatta, hands |

It also test-loads the sequence with the insertion stage's own loader and reports the length of the clean walking
cycle. `--approve` is ignored if more than 5 % of the pictures are flagged. Approval is only a label in the
review folder and CSV; the insertion stage does not require it.

## 4. Perspective helper

`modules/pedestrian_insertion/perspective.py` gives a perspective-consistent end height from the horizon and one
measured height, so you click fewer points and avoid the wrong-size problem:

```
python -m modules.pedestrian_insertion.perspective --horizon 0.47 --x 0.57 --y 0.655 --height 0.20 --end-x 0.95 --end-y 0.635
```
**Correction to the document:** it writes `H_px = K / (y_feet - y_horizon)`. That is the *relative distance*. The pixel
height grows with `(y_feet - y_horizon)`: `H_px = K * (y_feet - y_horizon)`. This is what the code uses, and it is
also what `compositing.estimate_horizon` already assumes. (The numbers in `run_final.ps1`, 0.655 -> 0.635 with
0.20 -> 0.18, agree with it for horizon 0.47.)

`perspective.py` is not wired into `pedestrian_insertion.py` (no existing file was changed); use it to pick the
`--end-height`, or call `ground_path()` / `smooth_series()` when you extend the stage.

## 5. Limits

* `extract_pedestrian` prompts SAM 2 with the tracked YOLO box in every frame; it does not use SAM 2's video
  memory. It was tested with stand-in models only, not with the real weights. Look at the output.
* Metadata cannot say who a person is. Use visible tags only (clothing, view, motion); do not infer age, gender,
  religion or caste. `--restricted` marks assets (e.g. children) that must not be shared or published.

## 6. Licence and privacy checklist (document section 10)

* Read the dataset licence / data-use agreement before downloading; fill `--license` and `--attribution`.
* Research data may not allow redistribution of cut-outs: do not commit `pedestrian_library/` to a public repo
  (add it to `.gitignore`).
* Children: use only lawfully obtained research material, do not publish identifiable pictures, use `--restricted`.
* Own footage: get consent; blur faces and number plates where required.
