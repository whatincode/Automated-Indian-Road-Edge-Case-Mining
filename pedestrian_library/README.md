# pedestrian_library

Approved and in-review pedestrian sequences. Add to it only with `python -m tools.add_pedestrian` (see
`documentation/pedestrian_library.md`). Each asset has `frames/` (RGBA PNG), `masks/` and `metadata.json` with
foot anchors; the table of all assets is `annotations/pedestrian_metadata.csv`.

Use a sequence in a video with `--sprite pedestrian_library/sequences/<id>/frames`.

Keep this folder out of public Git: dataset licences often forbid redistributing extracted cut-outs.
