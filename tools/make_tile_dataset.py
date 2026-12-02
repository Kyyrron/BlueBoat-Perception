#!/usr/bin/env python3
"""Turn Perception datasets into an Ultralytics tile dataset, split by world
(not installed; offline only).

    python3 tools/make_tile_dataset.py --split split.yaml --name NAME \\
        DATASET [DATASET ...] [--mode tiles|full] [--stride 128] [--seed 0]

``DATASET`` = a dataset-mode folder (``<root>/data/Dataset_data/<name>/``).
``split.yaml`` assigns every dataset to ``train`` / ``val`` / ``test`` by its
**world** (the folder name of the manifest's ``world_dir``) or by its own
folder name; consecutive pictures overlap 50 %, so a split is by world (or
session), never by image (Sethuraman et al. 2024 §4, R12)::

    train: [world_a, world_b, world_c]
    val:   [world_d]
    test:  [world_e]          # held out: never used to tune anything

Output: ``<root>/data/Tile_data/<NAME>/`` (claimed exclusively, ``-2`` ... on a
clash; nothing is ever overwritten, no input is modified):

    data.yaml            Ultralytics: images/{train,val,test}, nc and names = the union of the datasets' class names
    data_gray1.yaml      the same with ``channels: 1`` (the single-channel arm)
    images/<split>/<unit>.png   the detector input (``images/`` of the source), tiled
    images/<split>/<unit>.json  tile sidecar (blueboat_perception/tile_sidecar/1)
    labels/<split>/<unit>.txt   YOLO labels in tile pixels (empty = background)
    manifest.json        configuration, split, seed, sources (+ manifest SHA-256),
                         code version, counts and every drop

**The same function as inference.** Tiles are cut by ``core/tiling.py`` from the
dataset's own training image (the ``fixed_gray`` detector input), with
``valid`` rebuilt from the raw dB and the dataset's near-range mask; for a
``fixed_gray`` dataset the stored picture is re-mapped from the raw dB and must
equal it bit for bit (else the dataset was made with another mapping: refused).

**Label rules (owner's decisions 2026-10-23).**

- *Visibility* (``label_visibility.py``): a box is kept if its highlight is
  >= 2 dB above the background or its shadow <= -2 dB below; a ``faint`` box
  is dropped, and a unit (tile, or picture in ``--mode full``) holding >= 50 %
  of a faint box is left out, so the model is never told "faint object =
  background". Provisional threshold (``--visibility-db``).
- *Tile edges, rule B + (i)*: a box cut by a tile edge is kept, clipped to the
  tile, when >= 50 % of its **highlight** columns are inside and the clipped
  box is >= 4 px wide; otherwise its label is dropped and the tile kept. Any
  highlight up to 129 px wide lies whole inside some tile (stride 128), so no
  object is lost. A label dropped while the image keeps the cut object is
  also what Ultralytics' own crops do (``RandomPerspective.box_candidates``:
  boxes keeping < 10 % of their area are dropped, the image kept).
- *Background*: ``--empty-fraction`` (default 0.10, Ultralytics' "about
  0-10 % background images") caps the share of empty units in **train**,
  sampled with ``--seed``; val and test keep every unit.

**Label rules for the first training (owner's decisions 2026-11-29/30; all off
by default, each recorded in the manifest's ``rules`` only when given).** They
read the box JSON of ``core/sim_labels.py`` (``ground_m``, ``truncated_top`` /
``truncated_bottom``, ``rows``, ``object_id``, ``side``). A box they drop loses
its label; the tile is kept (as for rule B + (i)); the box still marks its rows
as "not background" for the visibility measure of the other boxes. Counted per
picture box in ``counts``.

- ``--min-ground-range-m X``: a box with ``ground_m < X`` (negative included:
  the object across the track) is dropped (``dropped_near_range``). Owner: 5.0
  (the simulator's validated ground range starts at 5 m).
- ``--min-truncated-fraction F --min-truncated-rows N``: a box cut by the
  picture's top or bottom edge is kept only if ``rows >= N`` and ``rows >= F x``
  the largest ``rows`` of the same object on the same side in the same pass
  (same dataset, boxes whose row times lie less than ``SAME_PASS_S`` = 10 s
  apart; consecutive pictures overlap 50 % along track, so the whole object is
  normally in a neighbour). Else dropped (``dropped_truncated``). A pass with
  no untruncated box keeps the rule on N only (``truncated_no_whole_box``).
  Owner: F = 0.4, N = 8.
- ``--exclude-pictures FILE`` (CSV ``dataset,picture,reason``: the dataset's
  folder name and the picture's stem): listed pictures are left out entirely,
  also from the pass reference; counted by reason (``exclusions``).

**Declared level offset (``--level-offset-db``, owner 2026-11-30: -2.0 for
simulated data).** Without the option every dataset's own detector input is
tiled, as before (datasets of different offsets are refused). With it, the
stored picture is first checked bit for bit against ``fixed_gray`` *with the
offset the dataset was made with* (its manifest's
``detector_input.params.level_offset_db``, absent = 0.0), then re-mapped from
the raw dB with the requested offset. Refused rather than guessed: an
``identity`` dataset or one without ``detector_input``, ``--no-verify`` with a
re-map, sources of different mapping files. A non-zero offset is stated in the
manifest's ``detector_input`` and in every tile sidecar; at 0.0 neither changes.

**Classes.** Every dataset defines its own classes from 0 (the object types of its
world, ``sim_labels.classes_for``), so ids differ between datasets and only the name
is stable. This tool joins datasets **by name**: the tile dataset's class list is the
sorted union of the names of all input datasets (every split, so train / val / test
share one id space; ``--classes FILE`` fixes the list instead) and each label is
remapped through its own dataset's map. A box whose ``type`` disagrees with its
dataset's name for that id is refused (a corrupt dataset); a class with no train
example is reported. A dataset without labels (``label_source: none``, e.g. a world
that failed to load) is refused unless ``--unlabelled``.

**Aug Studio.** Tile sidecars carry only the intensity declaration
(``intensity_mapping: log``, ``log_range_db``) and the along-track facts: a
tile's first column is not the nadir, so the Aug Studio's range map
(``core/image.py``, range from the nadir edge) would be wrong on it. Run the
Aug Studio on the full-picture dataset, never on tiles (schema versioned).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PKG = Path(__file__).resolve().parents[1] / "blueboat_perception"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blueboat_perception import __version__  # noqa: E402
from blueboat_perception.core.dataroot import claim_dir, data_root, safe_name  # noqa: E402
from blueboat_perception.core.image import SeabedImageInput  # noqa: E402
from blueboat_perception.core.preprocess import make_preprocessor, near_range_mask  # noqa: E402
from blueboat_perception.core.tiling import TilingConfig, cut_tiles  # noqa: E402
from label_visibility import (DEFAULT_MIN_SHADOW_M, DEFAULT_THRESHOLD_DB,  # noqa: E402
                              box_contrast, classify)

MANIFEST_SCHEMA = "blueboat_perception/tile_dataset_manifest/1"
SIDECAR_SCHEMA = "blueboat_perception/tile_sidecar/1"
SPLITS = ("train", "val", "test")
#: AcquisitionMeta fields that stay true for a tile (no across-track geometry)
#: Options added 2026-11-30: left out of the manifest's ``config`` when not given,
#: so a run without them writes the manifest it wrote before.
NEW_OPTIONS = ("min_ground_range_m", "min_truncated_fraction", "min_truncated_rows",
               "exclude_pictures", "level_offset_db")
#: Working state kept on the namespace, never configuration.
RUNTIME_KEYS = ("exclusions", "exclusions_matched", "detector_input_block")
TILE_META_FIELDS = ("intensity_mapping", "log_range_db", "altitude_m", "res_along_m",
                    "speed_mps", "heading_deg", "depth_m", "prf_hz", "timestamp")


#: Two boxes of one object and side lie in the same pass when their row times are
#: less than this apart (owner, 2026-11-30).
SAME_PASS_S = 10.0


class DatasetRefused(RuntimeError):
    pass


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_version() -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                    capture_output=True, text=True, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        sha, dirty = "", None
    return {"perception_version": __version__, "git_commit": sha or None, "dirty": dirty}


def load_split(path: Path) -> Dict[str, str]:
    """{world or dataset name: split}; a name in two splits is refused."""
    text = path.read_text(encoding="utf-8")
    try:
        doc = json.loads(text)
    except ValueError:
        import yaml
        doc = yaml.safe_load(text) or {}
    out: Dict[str, str] = {}
    for split, names in (doc or {}).items():
        if split not in SPLITS:
            raise DatasetRefused(f"{path}: unknown split {split!r} (use {SPLITS})")
        for n in names or []:
            if str(n) in out:
                raise DatasetRefused(f"{path}: {n!r} is in {out[str(n)]} and {split}")
            out[str(n)] = split
    return out


def split_of(ds: Path, manifest: dict, split: Dict[str, str]) -> Tuple[str, str]:
    """(split, the key that matched)."""
    world = Path(manifest.get("world_dir") or "").name
    hits = {k: split[k] for k in (world, ds.name) if k and k in split}
    if not hits:
        raise DatasetRefused(f"{ds.name}: neither its world {world!r} nor its name is in "
                             f"the split file")
    if len(set(hits.values())) > 1:
        raise DatasetRefused(f"{ds.name}: world and name fall in different splits {hits}")
    key = world if world in hits else ds.name
    return hits[key], key


def dataset_names(ds: Path) -> Dict[int, str]:
    """{local id: class name} from the dataset's own ``data.yaml``."""
    import yaml
    doc = yaml.safe_load((ds / "data.yaml").read_text(encoding="utf-8")) or {}
    names = doc.get("names") or {}
    return ({int(k): str(v) for k, v in names.items()} if isinstance(names, dict)
            else {i: str(v) for i, v in enumerate(names)})


def check_classes(ds: Path, manifest: dict, unlabelled: bool) -> Optional[Dict[int, str]]:
    """The dataset's {id: name}, or None for an unlabelled one (refused without the flag)."""
    names = dataset_names(ds)
    if not names or manifest.get("label_source") in (None, "none"):
        if not unlabelled:
            raise DatasetRefused(f"{ds.name}: no labels (label_source "
                                 f"{manifest.get('label_source')!r}); pass --unlabelled to "
                                 "write background-only tiles")
        return None
    return names


def unify_classes(sources, fixed: Optional[List[str]] = None) -> List[str]:
    """The tile dataset's class list: the sorted union of the datasets' names (or the
    fixed list, which must contain every name); sets each source's ``remap``."""
    union = sorted({n for s in sources if s["names"] for n in s["names"].values()})
    if fixed is not None:
        missing = [n for n in union if n not in fixed]
        if missing:
            raise DatasetRefused(f"--classes lacks {missing}, present in the datasets")
        union = list(fixed)
    ids = {n: i for i, n in enumerate(union)}
    for s in sources:
        s["remap"] = ({k: ids[n] for k, n in s["names"].items()} if s["names"] else {})
    return union


def check_box_class(ds: Path, stem: str, b: dict, names: Dict[int, str]) -> None:
    cid = int(b["class_id"])
    if names.get(cid) != b.get("type"):
        raise DatasetRefused(f"{ds.name}/{stem}: box class {cid} {b.get('type')!r} is not "
                             f"{names.get(cid)!r} in the dataset's own data.yaml")


def picture(ds: Path, stem: str, manifest: dict):
    """(SeabedImageInput with raw dB, stored grey picture, valid, sidecar)."""
    import cv2
    sidecar = json.loads((ds / "images" / f"{stem}.json").read_text(encoding="utf-8"))
    db = np.load(ds / "raw" / f"{stem}_db.npz")["db"]
    meta = sidecar["gcs_metadata"]
    img = SeabedImageInput.from_metadata(meta, db,
                                         stream_id=(sidecar.get("perception") or {})
                                         .get("stream_id") or "dataset")
    gray = cv2.imread(str(ds / "images" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != db.shape:
        raise DatasetRefused(f"{ds.name}/{stem}: training image missing or of the wrong size")
    di = manifest.get("detector_input") or {}
    mask_m = float((di.get("params") or {}).get("near_range_mask_m", 0.0))
    valid = np.isfinite(db)
    cols = near_range_mask(img, mask_m)
    if cols is not None:
        valid[:, cols] = False
    return img, gray, valid, sidecar


def dataset_level_offset(manifest: dict) -> Optional[float]:
    """The level offset a ``fixed_gray`` dataset was made with (absent = 0.0), or
    None when its detector input is not ``fixed_gray`` (or not stated)."""
    di = manifest.get("detector_input") or {}
    if di.get("name") != "fixed_gray":
        return None
    return float((di.get("params") or {}).get("level_offset_db", 0.0) or 0.0)


def fixed_gray_of(manifest: dict, level_offset_db: float):
    """``fixed_gray`` with the dataset's mapping and mask and the given offset."""
    p = (manifest.get("detector_input") or {}).get("params") or {}
    return make_preprocessor("fixed_gray", mapping=p.get("mapping", "fixed_gray_v1"),
                             near_range_mask_m=float(p.get("near_range_mask_m", 0.0)),
                             level_offset_db=float(level_offset_db))


def plan_levels(sources, a) -> Optional[Dict[str, Any]]:
    """Sets each source's ``remap`` offset (None = tile the stored picture) and
    ``level_offset_db``; returns the manifest's ``detector_input`` block when the
    offset is non-zero (else None: the manifest stays as before)."""
    offs = {s["dir"].name: dataset_level_offset(s["manifest"]) for s in sources}
    for s in sources:
        s["remap_level"] = None
        s["level_offset_db"] = offs[s["dir"].name]
    if a.level_offset_db is None:
        known = sorted({o for o in offs.values() if o is not None})
        if len(known) > 1:
            raise DatasetRefused(f"datasets made with different level offsets {offs}; "
                                 "choose one with --level-offset-db")
        level = known[0] if known else 0.0
    else:
        level = float(a.level_offset_db)
        for s in sources:
            if offs[s["dir"].name] is None:
                raise DatasetRefused(f"{s['dir'].name}: detector input is not fixed_gray "
                                     "(or not stated): a level offset cannot be applied")
            s["level_offset_db"] = level
            if level != offs[s["dir"].name]:
                if a.no_verify:
                    raise DatasetRefused("--no-verify with a level re-map: the stored "
                                         "picture must be checked before re-mapping")
                s["remap_level"] = level
    if level == 0.0:
        return None
    fixed = [s for s in sources if s["level_offset_db"] is not None]
    shas = {(s["manifest"]["detector_input"].get("params") or {}).get("mapping_sha256")
            for s in fixed}
    if len(shas) != 1:
        raise DatasetRefused(f"a level offset over datasets of different mapping files {shas}")
    p = fixed[0]["manifest"]["detector_input"].get("params") or {}
    return {"mapping": p.get("mapping"), "sha256": p.get("mapping_sha256"),
            "level_offset_db": level,
            "source": ("re-mapped from the raw dB" if any(s["remap_level"] is not None
                                                          for s in sources)
                       else "the datasets' stored detector input")}


def unit_gray(src: dict, img, gray: np.ndarray) -> np.ndarray:
    """The picture to tile: the stored one, or its re-map with the requested offset."""
    if src.get("remap_level") is None:
        return gray
    return src["_pre"].run(img).gray


def verify_gray(ds: Path, stem: str, img, gray, manifest: dict) -> None:
    di = manifest.get("detector_input") or {}
    if di.get("name") != "fixed_gray":
        return
    p = di.get("params") or {}
    pre = fixed_gray_of(manifest, dataset_level_offset(manifest) or 0.0)
    if pre.params.get("mapping_sha256") != p.get("mapping_sha256"):
        raise DatasetRefused(f"{ds.name}: made with another {p.get('mapping')} file "
                             "(SHA-256 differs)")
    if not np.array_equal(pre.run(img).gray, gray):
        raise DatasetRefused(f"{ds.name}/{stem}: stored training image != fixed_gray of the "
                             "raw dB (not the detector input of this code)")


def load_exclusions(path: Path) -> Dict[Tuple[str, str], str]:
    """{(dataset folder name, picture stem): reason} from ``dataset,picture,reason``."""
    import csv
    out: Dict[Tuple[str, str], str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if not {"dataset", "picture", "reason"} <= set(rows.fieldnames or []):
            raise DatasetRefused(f"{path}: needs the header dataset,picture,reason")
        for r in rows:
            out[(r["dataset"].strip(), r["picture"].strip())] = (r["reason"] or "").strip()
    return out


def _box_rows(b: dict) -> int:
    return int(b["rows"]) if b.get("rows") is not None else \
        int(b["box_px"]["r1"]) - int(b["box_px"]["r0"]) + 1


def _truncated(b: dict) -> bool:
    return bool(b.get("truncated_top")) or bool(b.get("truncated_bottom"))


def truncation_active(a) -> bool:
    return a.min_truncated_fraction is not None or a.min_truncated_rows is not None


def pass_index(ds: Path, stems: List[str]) -> Dict[Tuple[str, int], Tuple[int, bool]]:
    """{(stem, box index): (largest rows in its pass, the pass has an untruncated
    box)} over the given pictures of one dataset. A pass = the boxes of one
    object and side whose row-time spans lie less than ``SAME_PASS_S`` apart
    (chained in time order); times from the sidecar's GCS ``rows_data``."""
    spans: Dict[Tuple[Any, str], List[tuple]] = {}
    for stem in stems:
        sc = json.loads((ds / "images" / f"{stem}.json").read_text(encoding="utf-8"))
        boxes = ((sc.get("perception") or {}).get("labels") or {}).get("boxes") or []
        if not boxes:
            continue
        t = [float(r["t_s"]) for r in (sc.get("gcs_metadata") or {}).get("rows_data") or []]
        for i, b in enumerate(boxes):
            for k in ("truncated_top", "truncated_bottom"):
                if k not in b:
                    raise DatasetRefused(f"{ds.name}/{stem}: box without {k!r}: the "
                                         "truncation rule needs the simulator's box JSON")
            p = b["box_px"]
            ts = t[max(int(p["r0"]), 0): min(int(p["r1"]), len(t) - 1) + 1]
            if not ts:
                raise DatasetRefused(f"{ds.name}/{stem}: no row times for box {i}")
            spans.setdefault((b["object_id"], b["side"]), []).append(
                (min(ts), max(ts), _box_rows(b), _truncated(b), stem, i))
    out: Dict[Tuple[str, int], Tuple[int, bool]] = {}
    for items in spans.values():
        items.sort()
        group: List[tuple] = []
        end = -math.inf

        def close(g):
            ref = max(x[2] for x in g)
            whole = any(not x[3] for x in g)
            for x in g:
                out[(x[4], x[5])] = (ref, whole)
        for it in items:
            if group and it[0] - end >= SAME_PASS_S:
                close(group)
                group, end = [], -math.inf
            group.append(it)
            end = max(end, it[1])
        if group:
            close(group)
    return out


def rule_drop(b: dict, key: Tuple[str, int], passes, a) -> Tuple[Optional[str], bool]:
    """(the rule that drops box ``b`` -- ``near_range`` / ``truncated`` -- or None;
    whether the truncation rule ran on N only)."""
    if a.min_ground_range_m is not None:
        if b.get("ground_m") is None:
            raise DatasetRefused(f"box {key} has no ground_m: the near-range rule needs "
                                 "the simulator's box JSON")
        if float(b["ground_m"]) < float(a.min_ground_range_m):
            return "near_range", False
    if truncation_active(a) and _truncated(b):
        rows = _box_rows(b)
        n = int(a.min_truncated_rows or 0)
        f = float(a.min_truncated_fraction or 0.0)
        ref, whole = passes.get(key, (rows, False))
        if not whole:
            return ("truncated" if rows < n else None), True
        if rows < n or rows < f * ref:
            return "truncated", False
    return None, False


def tile_labels(boxes: List[dict], vis: List[str], c0: int, cols: int, rows: int, T: int,
                a) -> Tuple[List[str], Dict[str, int], bool]:
    """YOLO lines of one tile, drop counts, and whether a faint box excludes it."""
    lines: List[str] = []
    n = {"labels": 0, "dropped_partial": 0, "dropped_narrow": 0}
    c1t = c0 + cols - 1
    exclude = False
    for b, v in zip(boxes, vis):
        p = b["box_px"]
        bc0, bc1 = int(p["c0"]), int(p["c1"])
        lc0, lc1 = max(bc0, c0), min(bc1, c1t)
        if lc1 < lc0 or int(p["r0"]) >= rows:
            continue                                          # not in this tile
        if v == "faint":
            if (lc1 - lc0 + 1) >= a.faint_unit_fraction * (bc1 - bc0 + 1):
                exclude = True
            continue
        h0, h1 = int(b["highlight_cols"][0]), int(b["highlight_cols"][1])
        inside = max(0, min(h1, c1t) - max(h0, c0) + 1)
        if inside < a.min_highlight_fraction * (h1 - h0 + 1):
            n["dropped_partial"] += 1
            continue
        if lc1 - lc0 + 1 < a.min_width_px:
            n["dropped_narrow"] += 1
            continue
        r0, r1 = int(p["r0"]), min(int(p["r1"]), rows - 1)
        x0, x1 = lc0 - c0, lc1 - c0
        lines.append(f"{int(b['class_id'])} {(x0 + x1 + 1) / 2 / T:.6f} {(r0 + r1 + 1) / 2 / T:.6f} "
                     f"{(x1 - x0 + 1) / T:.6f} {(r1 - r0 + 1) / T:.6f}")
        n["labels"] += 1
    return lines, n, exclude


def full_labels(boxes: List[dict], vis: List[str], H: int, W: int):
    lines, exclude = [], False
    for b, v in zip(boxes, vis):
        if v == "faint":
            exclude = True
            continue
        p = b["box_px"]
        lines.append(f"{int(b['class_id'])} {(p['c0'] + p['c1'] + 1) / 2 / W:.6f} "
                     f"{(p['r0'] + p['r1'] + 1) / 2 / H:.6f} {(p['c1'] - p['c0'] + 1) / W:.6f} "
                     f"{(p['r1'] - p['r0'] + 1) / H:.6f}")
    return lines, {"labels": len(lines), "dropped_partial": 0, "dropped_narrow": 0}, exclude


def plan_units(sources, a, counts) -> List[dict]:
    """Pass 1: every unit (tile or picture) with its labels, nothing written."""
    cfg = TilingConfig(a.tile, a.stride, a.min_valid_fraction)
    units: List[dict] = []
    for src in sources:
        ds, manifest, split, labelled = src["dir"], src["manifest"], src["split"], src["labelled"]
        c = counts[split]
        stems = [js.stem for js in sorted((ds / "images").glob("*.json"))]
        if a.exclude_pictures is not None:
            kept = []
            for stem in stems:
                why = a.exclusions.get((ds.name, stem))
                if why is None:
                    kept.append(stem)
                    continue
                a.exclusions_matched.add((ds.name, stem))
                c["pictures_excluded"] += 1
                c["pictures_excluded_by_reason"][why] = \
                    c["pictures_excluded_by_reason"].get(why, 0) + 1
            stems = kept
        rules = a.min_ground_range_m is not None or truncation_active(a)
        passes = pass_index(ds, stems) if labelled and truncation_active(a) else {}
        for stem in stems:
            img, gray, valid, sidecar = picture(ds, stem, manifest)
            if not a.no_verify:
                verify_gray(ds, stem, img, gray, manifest)
            gray = unit_gray(src, img, gray)
            boxes = (((sidecar.get("perception") or {}).get("labels") or {}).get("boxes") or []
                     if labelled else [])
            for b in boxes:
                check_box_class(ds, stem, b, src["names"])
            boxes = [dict(b, class_id=src["remap"][int(b["class_id"])]) for b in boxes]
            if rules:
                keep = []
                for i, b in enumerate(boxes):
                    why, n_only = rule_drop(b, (stem, i), passes, a)
                    if n_only:
                        c["truncated_no_whole_box"] += 1
                    if why is not None:
                        c["dropped_" + why] += 1
                    keep.append(why is None)
                # a dropped box still marks its rows as not background for the others
                vis = [classify(box_contrast(img.db, boxes, b), float(b.get("shadow_m") or 0.0),
                                a.visibility_db, DEFAULT_MIN_SHADOW_M)
                       for b, k in zip(boxes, keep) if k]
                boxes = [b for b, k in zip(boxes, keep) if k]
            else:
                vis = [classify(box_contrast(img.db, boxes, b), float(b.get("shadow_m") or 0.0),
                                a.visibility_db, DEFAULT_MIN_SHADOW_M) for b in boxes]
            for v in vis:
                c["boxes_" + v] += 1
            c["pictures"] += 1
            H, W = gray.shape
            if a.mode == "full":
                parts = [(0, W, H)]
            else:
                parts = []
                for t in cut_tiles(gray, valid, cfg):
                    if t.skipped:
                        c["tiles_skipped"] += 1
                        continue
                    parts.append((t.c0, t.cols, t.rows))
            for c0, cols, rows in parts:
                if a.mode == "full":
                    lines, n, exclude = full_labels(boxes, vis, H, W)
                else:
                    lines, n, exclude = tile_labels(boxes, vis, c0, cols, rows, a.tile, a)
                for k, v in n.items():
                    c[k] += v
                if exclude:
                    c["units_excluded_faint"] += 1
                    continue
                units.append({"source": src["index"], "stem": stem, "c0": c0, "cols": cols,
                              "rows": rows, "split": split, "lines": lines,
                              "unit": f"{safe_name(ds.name)}__{stem}"
                                      + ("" if a.mode == "full" else f"_c{c0:04d}")})
    return units


def sample_empty(units: List[dict], fraction: float, seed: int, counts) -> List[dict]:
    """Cap the share of empty units in train (seeded, deterministic)."""
    train = [u for u in units if u["split"] == "train"]
    empty = sorted((u for u in train if not u["lines"]), key=lambda u: u["unit"])
    full = len(train) - len(empty)
    if fraction >= 1.0:
        keep = len(empty)
    else:
        keep = min(len(empty), int(math.floor(fraction / (1.0 - fraction) * full)))
    kept = set(u["unit"] for u in random.Random(seed).sample(empty, keep))
    counts["train"]["empty_dropped"] = len(empty) - keep
    return [u for u in units if u["split"] != "train" or u["lines"] or u["unit"] in kept]


def write_units(out: Path, units: List[dict], sources, a, counts) -> None:
    import cv2
    by_src: Dict[int, List[dict]] = {}
    for u in units:
        by_src.setdefault(u["source"], []).append(u)
    for si, us in sorted(by_src.items()):
        src = sources[si]
        cache: Dict[str, Any] = {}
        cfg = TilingConfig(a.tile, a.stride, a.min_valid_fraction)
        for u in us:
            if u["stem"] not in cache:                 # one picture at a time
                cache.clear()
                img, gray, valid, sidecar = picture(src["dir"], u["stem"], src["manifest"])
                gray = unit_gray(src, img, gray)
                tiles = ({} if a.mode == "full" else
                         {t.c0: t for t in cut_tiles(gray, valid, cfg)})
                cache[u["stem"]] = (img, gray, sidecar, tiles)
            img, gray, sidecar, tiles = cache[u["stem"]]
            arr = gray if a.mode == "full" else tiles[u["c0"]].gray
            split = u["split"]
            ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr, np.uint8))
            if not ok:
                raise RuntimeError("PNG encoding failed")
            with open(out / "images" / split / f"{u['unit']}.png", "xb") as f:
                f.write(buf.tobytes())
            with open(out / "labels" / split / f"{u['unit']}.txt", "x", encoding="utf-8") as f:
                f.write("".join(ln + "\n" for ln in u["lines"]))
            meta = {k: sidecar[k] for k in TILE_META_FIELDS if k in sidecar}
            H, W = gray.shape
            meta.update({"schema": SIDECAR_SCHEMA,
                         "aug_studio": "not an Aug Studio input: a tile does not start at the "
                                       "nadir; augment the full-picture dataset instead",
                         "perception_tile": {"source_dataset": src["dir"].name,
                                             "source_stem": u["stem"], "mode": a.mode,
                                             "c0": u["c0"], "cols": u["cols"], "rows": u["rows"],
                                             "picture_shape": [H, W],
                                             "nadir_col_in_tile": (W // 2 - u["c0"]
                                                                   if a.mode == "tiles" else W // 2),
                                             "bin_pitch_m": img.bin_pitch_m,
                                             "key": (sidecar.get("perception") or {}).get("key")}})
            if a.detector_input_block is not None:      # non-zero offset only
                meta["detector_input"] = a.detector_input_block
            with open(out / "images" / split / f"{u['unit']}.json", "x", encoding="utf-8") as f:
                json.dump(meta, f, indent=1, sort_keys=True)
            c = counts[split]
            c["units"] += 1
            c["units_with_labels"] += bool(u["lines"])
            for ln in u["lines"]:
                cid = int(ln.split()[0])
                c["by_class"][cid] = c["by_class"].get(cid, 0) + 1


def data_yaml(names: List[str], splits: List[str], channels: int) -> str:
    head = ("# BlueBoat-Perception tile dataset (simulated data). Split by world: see\n"
            "# manifest.json. 'path' is omitted: Ultralytics then uses this file's folder.\n")
    lines = [f"{s}: images/{s}" for s in splits]
    if channels == 1:
        lines.append("channels: 1")
    if not names:
        return head + "\n".join(lines) + "\nnc: 0\nnames: {}\n"
    return (head + "\n".join(lines) + f"\nnc: {len(names)}\nnames:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))


def add_rule_args(ap) -> None:
    """The three label rules (shared with ``evaluate_detector.py``; all off by default)."""
    ap.add_argument("--min-ground-range-m", type=float, default=None,
                    help="drop boxes with ground_m below this (owner: 5.0)")
    ap.add_argument("--min-truncated-fraction", type=float, default=None,
                    help="keep a box cut by the picture edge only if its rows >= this x the "
                         "largest of its object in the same pass (owner: 0.4)")
    ap.add_argument("--min-truncated-rows", type=int, default=None,
                    help="... and its rows >= this (owner: 8)")
    ap.add_argument("--exclude-pictures", type=Path, default=None,
                    help="CSV dataset,picture,reason: pictures left out entirely")


def prepare_rules(a) -> None:
    a.exclusions = load_exclusions(a.exclude_pictures) if a.exclude_pictures else {}
    a.exclusions_matched = set()


def rules_record(a) -> Dict[str, Any]:
    """The rules' entries for the manifest / results (only those given)."""
    out: Dict[str, Any] = {}
    if a.min_ground_range_m is not None:
        out["min_ground_range_m"] = a.min_ground_range_m
        out["near_range"] = "drop boxes with ground_m < min_ground_range_m (negative included)"
    if truncation_active(a):
        out.update({"min_truncated_fraction": a.min_truncated_fraction,
                    "min_truncated_rows": a.min_truncated_rows, "same_pass_s": SAME_PASS_S,
                    "truncated": "a box with truncated_top/bottom is kept only if rows >= "
                                 "min_truncated_rows and rows >= min_truncated_fraction x the "
                                 "largest rows of its object and side in the same pass; with "
                                 "no untruncated box in the pass, on min_truncated_rows only"})
    if a.exclude_pictures is not None:
        out["exclude_pictures"] = {
            "file": str(a.exclude_pictures),
            "sha256": hashlib.sha256(Path(a.exclude_pictures).read_bytes()).hexdigest(),
            "rows": len(a.exclusions)}
    return out


def exclusions_record(a, dataset_names) -> Optional[Dict[str, Any]]:
    if a.exclude_pictures is None:
        return None
    mine = {k for k in a.exclusions if k[0] in dataset_names}
    by: Dict[str, int] = {}
    for k in a.exclusions_matched:
        by[a.exclusions[k]] = by.get(a.exclusions[k], 0) + 1
    return {"rows": len(a.exclusions), "rows_for_these_datasets": len(mine),
            "matched": len(a.exclusions_matched), "by_reason": dict(sorted(by.items())),
            "unmatched_for_these_datasets": len(mine - a.exclusions_matched)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-dir", default="", help="data root (as the node's data_dir)")
    ap.add_argument("--mode", choices=("tiles", "full"), default="tiles",
                    help="tiles (256 x 256) or full pictures (the squeeze baseline)")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--min-valid-fraction", type=float, default=0.001)
    ap.add_argument("--min-highlight-fraction", type=float, default=0.5)
    ap.add_argument("--min-width-px", type=int, default=4)
    ap.add_argument("--visibility-db", type=float, default=DEFAULT_THRESHOLD_DB)
    ap.add_argument("--faint-unit-fraction", type=float, default=0.5)
    ap.add_argument("--empty-fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unlabelled", action="store_true")
    ap.add_argument("--classes", type=Path, default=None,
                    help="YAML/JSON list (or {names: [...]}) fixing the class list and order "
                         "instead of the union of the datasets' names")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the bit-exact check of the stored detector input")
    add_rule_args(ap)
    ap.add_argument("--level-offset-db", type=float, default=None,
                    help="re-map every picture from the raw dB with this declared level "
                         "offset [dB] (simulated data; owner 2026-11-30: -2.0); default: "
                         "each dataset's own detector input")
    a = ap.parse_args(argv)
    prepare_rules(a)

    split = load_split(a.split)
    sources = []
    for i, ds in enumerate(a.datasets):
        ds = ds.expanduser().resolve()
        mtext = (ds / "manifest.json").read_text(encoding="utf-8")
        manifest = json.loads(mtext)
        s, key = split_of(ds, manifest, split)
        names = check_classes(ds, manifest, a.unlabelled)
        sources.append({"index": i, "dir": ds, "manifest": manifest, "split": s, "key": key,
                        "labelled": names is not None, "names": names,
                        "manifest_sha256": hashlib.sha256(mtext.encode()).hexdigest()})
    a.detector_input_block = plan_levels(sources, a)
    for s in sources:
        if s["remap_level"] is not None:
            s["_pre"] = fixed_gray_of(s["manifest"], s["remap_level"])
    fixed = None
    if a.classes:
        import yaml
        doc = yaml.safe_load(a.classes.read_text(encoding="utf-8"))
        fixed = [str(n) for n in (doc.get("names") if isinstance(doc, dict) else doc)]
    classes = unify_classes(sources, fixed)
    used = sorted({s["split"] for s in sources}, key=SPLITS.index)
    if "train" not in used or "val" not in used:
        print("warning: no train or no val dataset", file=sys.stderr)

    def zero():
        return {"pictures": 0, "units": 0, "units_with_labels": 0, "labels": 0,
                "dropped_partial": 0, "dropped_narrow": 0, "units_excluded_faint": 0,
                "boxes_visible": 0, "boxes_faint": 0, "boxes_unmeasurable": 0,
                "tiles_skipped": 0, "empty_dropped": 0, "by_class": {}}

    def zero_rules():
        z = zero()
        if a.min_ground_range_m is not None:
            z["dropped_near_range"] = 0
        if truncation_active(a):
            z.update(dropped_truncated=0, truncated_no_whole_box=0)
        if a.exclude_pictures is not None:
            z.update(pictures_excluded=0, pictures_excluded_by_reason={})
        return z
    counts = {s: zero_rules() for s in SPLITS}
    units = plan_units(sources, a, counts)
    units = sample_empty(units, a.empty_fraction, a.seed, counts)

    root = data_root(a.data_dir)
    out = claim_dir(root / "data" / "Tile_data", safe_name(a.name))
    for s in used:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    write_units(out, units, sources, a, counts)
    trained = {classes[k] for k in counts["train"]["by_class"] if k < len(classes)}
    for n in classes:
        if n not in trained:
            print(f"warning: class {n!r} has no train example", file=sys.stderr)
    (out / "data.yaml").write_text(data_yaml(classes, used, 3), encoding="utf-8")
    (out / "data_gray1.yaml").write_text(data_yaml(classes, used, 1), encoding="utf-8")
    manifest = {
        "schema": MANIFEST_SCHEMA, "name": out.name, "created_utc": _utc(),
        "code": code_version(), "seed": a.seed, "mode": a.mode,
        "data": "simulated" if all(s["manifest"].get("world_dir") for s in sources)
                else "mixed or real",
        "tiling": TilingConfig(a.tile, a.stride, a.min_valid_fraction).to_json(),
        "rules": {"visibility_db": a.visibility_db, "min_shadow_m": DEFAULT_MIN_SHADOW_M,
                  "faint_unit_fraction": a.faint_unit_fraction,
                  "tile_edge": "B + (i): keep if >= min_highlight_fraction of the highlight "
                               "columns are inside and the clipped box >= min_width_px wide; "
                               "else drop the label, keep the tile",
                  "min_highlight_fraction": a.min_highlight_fraction,
                  "min_width_px": a.min_width_px, "empty_fraction_train": a.empty_fraction,
                  **rules_record(a)},
        "classes": {"source": "union_by_name" if fixed is None else "classes_file",
                    "nc": len(classes), "names": classes,
                    "per_dataset": {s["dir"].name: {str(k): n for k, n in (s["names"] or {}).items()}
                                    for s in sources}},
        "splits": {s: sorted({src["key"] for src in sources if src["split"] == s})
                   for s in used},
        "sources": [{"dir": str(s["dir"]), "name": s["dir"].name, "split": s["split"],
                     "world_dir": s["manifest"].get("world_dir"),
                     "label_source": s["manifest"].get("label_source"),
                     "detector_input": s["manifest"].get("detector_input"),
                     "manifest_sha256": s["manifest_sha256"]} for s in sources],
        "counts": {s: dict(c, by_class={classes[k] if k < len(classes) else str(k): n
                                         for k, n in sorted(c["by_class"].items())})
                   for s, c in counts.items()},
        "config": {k: (str(v) if isinstance(v, Path) else
                                         [str(x) for x in v] if isinstance(v, list) else v)
                                     for k, v in vars(a).items()
                   if k not in RUNTIME_KEYS and not (k in NEW_OPTIONS and v is None)}}
    if a.detector_input_block is not None:
        manifest["detector_input"] = a.detector_input_block
    excl = exclusions_record(a, {s["dir"].name for s in sources})
    if excl is not None:
        manifest["exclusions"] = excl
        if excl["unmatched_for_these_datasets"]:
            print(f"warning: {excl['unmatched_for_these_datasets']} listed picture(s) of these "
                  "datasets not found", file=sys.stderr)
    with open(out / "manifest.json", "x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(f"{sum(c['units'] for c in counts.values())} unit(s) -> {out}")
    for s in used:
        c = counts[s]
        print(f"  {s}: {c['units']} units ({c['units_with_labels']} labelled), {c['labels']} "
              f"labels, {c['dropped_partial']} cut labels dropped, {c['boxes_faint']} faint "
              f"boxes, {c['units_excluded_faint']} units left out")
        extra = {k: c[k] for k in ("dropped_near_range", "dropped_truncated",
                                   "truncated_no_whole_box", "pictures_excluded") if k in c}
        if extra:
            print("    rules: " + ", ".join(f"{k} {v}" for k, v in extra.items())
                  + (f" {c['pictures_excluded_by_reason']}" if "pictures_excluded" in c else ""))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DatasetRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        sys.exit(2)
