"""
add_pedestrian.py  (Member 3 tool)

Put a NEW pedestrian into the pedestrian library (pedestrian_library/), checked and with metadata, so the insertion
stage can use it with --sprite pedestrian_library/sequences/<id>/frames

Input: a ZIP or folder of consecutive pedestrian pictures. Best: transparent PNGs (RGBA) from the SAM 2 + YOLO
extraction (tools/extract_pedestrian.py or the notebook). JPG/PNG on a plain one-colour background also work.

    python -m tools.add_pedestrian --src pedestrian_new.zip --id saree_woman_001 \
        --source-dataset Padik --source-clip clip_0042 --frames 120-188 \
        --clothing saree --view side-left --direction left-to-right --motion normal-walk \
        --license "see dataset terms" --attribution "Padik PDI (Ahmedabad/Surat)"

What it does
  1. reads the pictures in natural order (frame2 before frame10) and builds a clean alpha mask for each
  2. measures per frame: bounding box, foot anchor (x, y), height, mask area
  3. flags problems: empty mask, person cut by the picture edge, sudden size jump, mask flicker
  4. test-loads the sequence with the insertion stage's own loader and finds the walking cycle (best_loop)
  5. writes  sequences/<id>/frames/*.png (RGBA), masks/*.png, metadata.json
  6. adds/updates a row in annotations/pedestrian_metadata.csv and a report in review/needs_correction (or approved)
  7. prints the command to insert him in a video

Nothing is written outside the library folder. The input is never changed.
"""
import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from common.errors import PipelineError
from modules.pedestrian_insertion.sprites import best_loop, key_background, load_sprites, natural_key

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CSV_FIELDS = ["asset_id", "source_dataset", "source_clip", "frame_first", "frame_last", "clothing_tag", "group_size",
              "view", "direction", "motion_tag", "n_frames", "mask_path", "foot_anchor_file", "walking_cycle_frames",
              "license", "attribution", "restricted_use", "status", "flags", "notes", "added"]
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")
VIEWS = ["front", "rear", "left-profile", "right-profile", "side-left", "side-right", "three-quarter", "unknown"]


# ------------------------------------------------------------------ reading
def _collect(src: Path, tmp_root: Path):
    if src.suffix.lower() == ".zip":
        root = tmp_root.resolve()
        with zipfile.ZipFile(src) as z:
            for mem in z.infolist():
                tgt = (root / mem.filename).resolve()
                if tgt != root and root not in tgt.parents:
                    raise PipelineError("The ZIP contains an unsafe file path. Re-create the ZIP.")
            z.extractall(tmp_root)
        folder = tmp_root
    else:
        folder = src
    if not folder.exists():
        raise PipelineError(f"Input not found: {src}")
    paths = sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS
                    and not p.name.startswith("._") and "__MACOSX" not in p.parts
                    and "mask" not in p.parent.name.lower()], key=lambda p: natural_key(p.name))
    if not paths:
        raise PipelineError(f"No pictures found in {src}.")
    return paths


def _to_rgba(path: Path, bg=None):
    """BGRA uint8 with a usable alpha, or None if the picture has no alpha and no flat background."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        return im
    a = key_background(im, bg)
    if a is None:
        return None
    return np.dstack([im, a])


# ------------------------------------------------------------------ measuring
def measure(bgra):
    """Bounding box, foot anchor, height, area of the mask (alpha > 127)."""
    m = (bgra[..., 3] > 127).astype(np.uint8)
    area = int(m.sum())
    if area < 400:
        return None
    x, y, w, h = cv2.boundingRect(m)
    lo = m[max(y, y + h - max(3, h // 20)): y + h]          # lowest 5 % of the person: the feet
    cols = np.flatnonzero(lo.any(0))
    foot_x = float(cols.mean()) if len(cols) else x + w / 2.0
    return dict(x=int(x), y=int(y), w=int(w), h=int(h), area=area, foot_x=round(foot_x, 1), foot_y=int(y + h - 1))


def qa_flags(ms, shape):
    """Per-frame problems. ms is a list of measure() dicts (None for empty). Returns list of lists of flag names."""
    H, W = shape
    n = len(ms)
    flags = [[] for _ in range(n)]
    hs = np.array([m["h"] if m else np.nan for m in ms], float)
    ar = np.array([m["area"] if m else np.nan for m in ms], float)
    for i, m in enumerate(ms):
        if m is None:
            flags[i].append("empty_mask")
            continue
        lo, hi = max(0, i - 3), min(n, i + 4)
        nb_h = np.nanmedian(np.delete(hs[lo:hi], i - lo)) if hi - lo > 1 else np.nan
        nb_a = np.nanmedian(np.delete(ar[lo:hi], i - lo)) if hi - lo > 1 else np.nan
        if m["x"] <= 0 or m["y"] <= 0 or m["x"] + m["w"] >= W or m["y"] + m["h"] >= H:
            flags[i].append("touches_edge")
        if np.isfinite(nb_h) and abs(m["h"] - nb_h) > 0.15 * nb_h:
            flags[i].append("size_jump")
        if np.isfinite(nb_a) and abs(m["area"] - nb_a) > 0.30 * nb_a:
            flags[i].append("mask_flicker")
    return flags


# ------------------------------------------------------------------ library files
def _parse_frames(text):
    if not text:
        return "", ""
    m = re.fullmatch(r"\s*(\d+)\s*[-:]\s*(\d+)\s*", text)
    if not m:
        raise PipelineError("--frames must look like 120-188 (first-last frame of the original clip).")
    return int(m.group(1)), int(m.group(2))


def _update_csv(csv_path: Path, row: dict, overwrite_ok=True):
    rows = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)]
    rows = [r for r in rows if r.get("asset_id") != row["asset_id"]]
    rows.append({k: row.get(k, "") for k in CSV_FIELDS})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def add_pedestrian(src, asset_id, library="pedestrian_library", bg=None, overwrite=False, approve=False, tags=None,
                   log=print):
    """Add one pedestrian to the library. Returns the metadata dict. Raises PipelineError with a readable message."""
    tags = tags or {}
    if not ID_RE.match(asset_id):
        raise PipelineError("--id may only contain letters, digits, _ and - (2 to 64 characters), "
                            "for example saree_woman_001.")
    lib = Path(library)
    seq = lib / "sequences" / asset_id
    if seq.exists() and not overwrite:
        raise PipelineError(f"{seq} already exists. Choose another --id (for example the next number, "
                            f"{_next_id(asset_id)}) or add --overwrite to replace it.")
    f0, f1 = _parse_frames(tags.get("frames"))
    warnings = []

    with tempfile.TemporaryDirectory() as td:
        paths = _collect(Path(src), Path(td))
        imgs, names, skipped = [], [], 0
        for p in paths:
            im = _to_rgba(p, bg)
            if im is None:
                skipped += 1
                continue
            imgs.append(im)
            names.append(p.name)
        if not imgs:
            raise PipelineError(
                f"None of the {len(paths)} pictures has transparency or a plain one-colour background, so the "
                "person cannot be cut out. Use transparent PNGs (tools/extract_pedestrian.py) or pass --bg-color.")
        if skipped:
            warnings.append(f"{skipped} picture(s) skipped (no alpha and not a flat background)")
        shape = imgs[0].shape[:2]
        if any(im.shape[:2] != shape for im in imgs):
            raise PipelineError("The pictures have different sizes. Export every frame at the same size.")

        ms = [measure(im) for im in imgs]
        flags = qa_flags(ms, shape)
        n = len(imgs)
        n_bad = sum(1 for f in flags if f)
        if n < 16:
            warnings.append(f"Only {n} pictures: a clean walking cycle needs about 1-2 s of consecutive frames "
                            f"(15-60 pictures).")
        if n_bad > 0.2 * n:
            warnings.append(f"{n_bad} of {n} pictures have problems ({_count_flags(flags)}): fix the masks "
                            f"before approving.")

        if seq.exists():
            shutil.rmtree(seq)
        (seq / "frames").mkdir(parents=True)
        (seq / "masks").mkdir()
        frame_rows = []
        for i, (im, m, fl, nm) in enumerate(zip(imgs, ms, flags, names)):
            cv2.imwrite(str(seq / "frames" / f"frame_{i:05d}.png"), im)
            cv2.imwrite(str(seq / "masks" / f"mask_{i:05d}.png"), ((im[..., 3] > 127) * 255).astype(np.uint8))
            frame_rows.append({"index": i, "source_file": nm,
                               "bbox": None if m is None else [m["x"], m["y"], m["w"], m["h"]],
                               "foot_anchor": None if m is None else [m["foot_x"], m["foot_y"]],
                               "height_px": None if m is None else m["h"], "mask_area": None if m is None else m["area"],
                               "flags": fl})

        # test with the insertion stage's own loader: if this fails there, it would fail in the video too
        loop = None
        try:
            sprites, href = load_sprites(seq / "frames", warn=warnings.append)
            a, L = best_loop(sprites, href)
            loop = {"usable_pictures": len(sprites), "cycle_start": int(a), "cycle_length": int(L)}
            if len(sprites) >= 16 and L < 0.5 * len(sprites):
                warnings.append(f"Only {L} of {len(sprites)} pictures form a clean walking cycle; extract a longer, "
                                f"steadier walk (2-4 s of plain walking, no gestures).")
        except PipelineError as e:
            warnings.append(f"The insertion stage cannot load this sequence: {e}")

        status = "approved" if approve and n_bad <= 0.05 * n and loop else "needs_correction"
        if approve and status != "approved":
            warnings.append("--approve was ignored: too many flagged pictures (over 5 %) or the sequence cannot be "
                            "loaded. Fix the masks and run again with --overwrite --approve.")

        meta = {
            "asset_id": asset_id, "added": date.today().isoformat(), "status": status,
            "source_dataset": tags.get("source_dataset", ""), "source_clip": tags.get("source_clip", ""),
            "frame_first": f0, "frame_last": f1,
            "clothing_tag": tags.get("clothing", ""), "group_size": tags.get("group_size", 1),
            "view": tags.get("view", "unknown"), "direction": tags.get("direction", ""),
            "motion_tag": tags.get("motion", ""),
            "license": tags.get("license", ""), "attribution": tags.get("attribution", ""),
            "restricted_use": bool(tags.get("restricted", False)), "notes": tags.get("notes", ""),
            "picture_size": [int(shape[1]), int(shape[0])], "n_frames": n,
            "walking_cycle": loop, "warnings": warnings, "frames": frame_rows,
        }
        (seq / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    row = dict(meta, mask_path=f"sequences/{asset_id}/masks", foot_anchor_file=f"sequences/{asset_id}/metadata.json",
               walking_cycle_frames=(loop or {}).get("cycle_length", ""),
               restricted_use="yes" if meta["restricted_use"] else "no", flags=_count_flags(flags))
    _update_csv(lib / "annotations" / "pedestrian_metadata.csv", row)

    for sub in ("approved", "needs_correction"):                   # keep exactly one review entry per asset
        (lib / "review" / sub / f"{asset_id}.txt").unlink(missing_ok=True)
    rep = lib / "review" / status
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{asset_id}.txt").write_text(
        f"{asset_id}  status: {status}\npictures: {n}   flagged: {n_bad}\nflags: {_count_flags(flags) or 'none'}\n"
        + "".join(f"- {w}\n" for w in warnings), encoding="utf-8")
    return meta


def _next_id(asset_id):
    m = re.search(r"(\d+)$", asset_id)
    if not m:
        return asset_id + "_002"
    return asset_id[:m.start()] + str(int(m.group(1)) + 1).zfill(len(m.group(1)))


def _count_flags(flags):
    c = {}
    for fl in flags:
        for f in fl:
            c[f] = c.get(f, 0) + 1
    return ", ".join(f"{k} x{v}" for k, v in sorted(c.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="ZIP or folder of consecutive pedestrian pictures")
    ap.add_argument("--id", required=True, help="asset id, for example saree_woman_001")
    ap.add_argument("--library", default="pedestrian_library")
    ap.add_argument("--bg-color", default="auto", help="for JPG/PNG without alpha: auto, black, white or r,g,b")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing asset with the same id")
    ap.add_argument("--approve", action="store_true", help="mark as approved if the checks pass "
                                                           "(look at the frames first!)")
    ap.add_argument("--source-dataset", default="", help="Padik / IDD-PeD / IPID / own recording / other")
    ap.add_argument("--source-clip", default="")
    ap.add_argument("--frames", default="", help="first-last frame of the original clip, for example 120-188")
    ap.add_argument("--clothing", default="", help="visible clothing only: saree, salwar-kameez, school-uniform, "
                                                   "casual ...")
    ap.add_argument("--group-size", type=int, default=1)
    ap.add_argument("--view", default="unknown", choices=VIEWS)
    ap.add_argument("--direction", default="", help="for example left-to-right, towards-camera, away")
    ap.add_argument("--motion", default="", help="slow-walk / normal-walk / brisk-walk / standing")
    ap.add_argument("--license", default="")
    ap.add_argument("--attribution", default="")
    ap.add_argument("--restricted", action="store_true",
                    help="mark as restricted (for example a child: do not share or publish the pictures)")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    bg = None
    v = a.bg_color.strip().lower()
    if v in ("black", "white"):
        bg = (0, 0, 0) if v == "black" else (255, 255, 255)
    elif v != "auto":
        try:
            r, g, b = (float(t) for t in v.split(","))
            bg = (b, g, r)
        except ValueError:
            sys.exit("Error: --bg-color must be auto, black, white or r,g,b")
    tags = dict(source_dataset=a.source_dataset, source_clip=a.source_clip, frames=a.frames, clothing=a.clothing,
                group_size=a.group_size, view=a.view, direction=a.direction, motion=a.motion, license=a.license,
                attribution=a.attribution, restricted=a.restricted, notes=a.notes)
    try:
        meta = add_pedestrian(a.src, a.id, a.library, bg, a.overwrite, a.approve, tags)
    except PipelineError as e:
        sys.exit(f"Error: {e}")

    loop = meta["walking_cycle"] or {}
    print(f"\nAdded {meta['asset_id']}: {meta['n_frames']} pictures, status = {meta['status']}")
    if loop:
        print(f"Walking cycle: {loop['cycle_length']} pictures (from picture {loop['cycle_start']})")
    for w in meta["warnings"]:
        print("WARNING:", w)
    flagged = [r for r in meta["frames"] if r["flags"]]
    if flagged:
        print("Flagged pictures:", ", ".join(f"{r['index']}({'/'.join(r['flags'])})" for r in flagged[:20]),
              "..." if len(flagged) > 20 else "")
    print(f"\nFiles: {Path(a.library) / 'sequences' / meta['asset_id']}")
    print("Insert him into a video (adjust the path numbers; see documentation/pedestrian_library.md):\n"
          f"  python -m modules.pedestrian_insertion.pedestrian_insertion --job demo "
          f"--sprite {Path(a.library) / 'sequences' / meta['asset_id'] / 'frames'} "
          "--x 0.15 --y 0.78 --height 0.28 --end-x 0.85 --end-y 0.78 --start-time 3 --duration 5 --preview-only")


if __name__ == "__main__":
    main()
