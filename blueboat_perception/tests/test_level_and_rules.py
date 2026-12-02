"""Session 18 (2026-11-30): the declared detector-input level offset (change A),
the three label rules of the tile writer and the evaluation (change B), and the
YOLO26n model card / adapter points (change C).

Every default must stay byte-identical: the offset only appears when it is
non-zero, the rules only when given."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import numpy as np
import pytest

from blueboat_perception.core.dataset import DatasetWriter
from blueboat_perception.core.image import SeabedImageInput
from blueboat_perception.core.pipeline import Pipeline, PipelineConfig
from blueboat_perception.core.preprocess import (LEVEL_OFFSET_WARNING, FixedGray, Identity,
                                                 level_offset_warning, make_preprocessor)
from blueboat_perception.core.records import canonical_json
from conftest import PKG_ROOT, envelope, make_db, make_metadata

TOOLS = PKG_ROOT.parent / "tools"
NEEDS = [m for m in ("cv2", "yaml") if importlib.util.find_spec(m) is None]
needs_tools = pytest.mark.skipif(bool(NEEDS), reason=f"needs {NEEDS}")
H, W = 256, 1200
PITCH = 20.0 / (W // 2)


def _tools():
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import evaluate_detector
    import make_tile_dataset
    return make_tile_dataset, evaluate_detector


def _img(db=None, **kw):
    meta = make_metadata(**kw)
    if db is None:
        db = make_db(meta["rows"], meta["cols"])
    return SeabedImageInput.from_wire(envelope(meta), db)


# ============================================================ A: preprocessing
def test_offset_zero_is_the_old_mapping_and_old_params():
    img = _img()
    old, zero = FixedGray(), FixedGray(level_offset_db=0.0)
    np.testing.assert_array_equal(old.map_db(img), zero.map_db(img))
    assert old.params == zero.params and "level_offset_db" not in zero.params
    assert zero.run(img).notes == old.run(img).notes


def test_offset_is_added_to_the_raw_db_before_the_mapping():
    meta = make_metadata()
    db = make_db(meta["rows"], meta["cols"])
    img = SeabedImageInput.from_wire(envelope(meta), db)
    shifted = SeabedImageInput.from_wire(envelope(meta), (db.astype(np.float64) - 2.0))
    off = FixedGray(level_offset_db=-2.0)
    np.testing.assert_array_equal(off.map_db(img), FixedGray().map_db(shifted))
    assert not np.array_equal(off.map_db(img), FixedGray().map_db(img))
    assert off.params["level_offset_db"] == -2.0
    assert off.params["mapping"] == "fixed_gray_v1"          # not a refit
    assert off.params["mapping_sha256"] == FixedGray().params["mapping_sha256"]


def test_identity_refuses_an_offset_and_nan_is_refused():
    with pytest.raises(ValueError):
        Identity(level_offset_db=-2.0)
    with pytest.raises(ValueError):
        make_preprocessor("identity", level_offset_db=-2.0)
    assert make_preprocessor("identity", level_offset_db=0.0).name == "identity"
    with pytest.raises(ValueError):
        FixedGray(level_offset_db=float("nan"))


def test_pipeline_config_and_records_state_the_offset_only_when_used():
    assert "detector_input_level_offset_db" not in PipelineConfig().to_json()
    assert PipelineConfig().to_json() == PipelineConfig(
        detector_input_level_offset_db=0.0).to_json()
    cfg = PipelineConfig.from_params(detector_input_level_offset_db=-2.0)
    assert cfg.to_json()["detector_input_level_offset_db"] == -2.0
    img = _img()
    rec0, _ = Pipeline().run(img)
    rec00, _ = Pipeline(PipelineConfig(detector_input_level_offset_db=0.0)).run(img)
    assert canonical_json(rec0) == canonical_json(rec00)
    rec2, _ = Pipeline(cfg).run(img)
    assert rec2["processing"]["preprocess"]["params"]["level_offset_db"] == -2.0
    info = Pipeline(cfg).detector_input_info()
    assert info["params"]["level_offset_db"] == -2.0


def test_warning_only_for_a_non_zero_offset_on_undeclared_data():
    assert level_offset_warning(0.0, False) is None
    assert level_offset_warning(-2.0, True) is None
    assert level_offset_warning(-2.0, False) == LEVEL_OFFSET_WARNING


def test_offline_cli_offset_and_provenance_warning(tmp_path, synthetic_session):
    from blueboat_perception.cli import offline
    assert offline.main([str(synthetic_session), "--out", str(tmp_path / "o0")]) == 0
    assert offline.main([str(synthetic_session), "--out", str(tmp_path / "o2"),
                         "--level-offset-db", "-2.0", "--data-dir", str(tmp_path / "root"),
                         "--dataset", "ds2"]) == 0
    r0 = [json.loads(x) for x in (tmp_path / "o0" / "records.jsonl").read_text().splitlines()]
    r2 = [json.loads(x) for x in (tmp_path / "o2" / "records.jsonl").read_text().splitlines()]
    assert all("warnings" not in r["provenance"] for r in r0)
    assert all(r["provenance"]["warnings"] == [LEVEL_OFFSET_WARNING] for r in r2)
    assert all(r["processing"]["preprocess"]["params"]["level_offset_db"] == -2.0 for r in r2)
    s0 = json.loads((tmp_path / "o0" / "summary.json").read_text())
    assert "detector_input_level_offset_db" not in s0["pipeline"]
    # dataset mode: the training image is the detector input with the offset
    ds = tmp_path / "root" / "data" / "Dataset_data" / "ds2"
    man = json.loads((ds / "manifest.json").read_text())
    assert man["detector_input"]["params"]["level_offset_db"] == -2.0
    assert "level offset of -2.00 dB" in man["intensity_mapping"]
    side = json.loads(next((ds / "images").glob("*.json")).read_text())
    assert side["perception"]["detector_input"]["params"]["level_offset_db"] == -2.0


# ======================================================= fixtures for the tools
def vbox(db, c0, c1, h0, h1, r0, r1, oid, side="port", cls=4, ground=10.0,
         top=False, bottom=False):
    """A visible box (bright highlight, dark shadow written into ``db``)."""
    import test_tile_dataset as T
    b = T.box(c0, c1, h0, h1, r0, r1, cls=cls, side=side, oid=oid)
    b.update(ground_m=ground, slant_m=ground, truncated_top=top, truncated_bottom=bottom)
    db[r0:r1 + 1, h0:h1 + 1] += 15.0
    sc = b["shadow_cols"]
    db[r0:r1 + 1, sc[0]:sc[1] + 1] -= 15.0
    return b


def base_db(seed):
    rng = np.random.default_rng(seed)
    db = (30.0 + 1.0 * rng.standard_normal((H, W))).astype(np.float32)
    db[:, W // 2 - 3: W // 2 + 3] = np.nan
    return db


def make_pics(root, name, pics, world="/worlds/world_a", offset=0.0, preprocess="fixed_gray"):
    """A dataset of several pictures: ``pics`` = [(image_id, t0, db, boxes)]."""
    import test_tile_dataset as T
    pipe = Pipeline(PipelineConfig(preprocess=preprocess,
                                   detector_input_level_offset_db=offset))
    by_id = {iid: boxes for iid, _t0, _db, boxes in pics}
    w = DatasetWriter.create(root, name, world_dir=world, label_source=T.FakeLabels(by_id),
                             detector_input=pipe.detector_input_info())
    for iid, t0, db, _boxes in pics:
        meta = make_metadata(H=H, W=W, pitch=PITCH, image_id=iid, t0=t0)
        img = SeabedImageInput.from_wire(envelope(meta), db, np.zeros((H, W), np.uint8))
        rec, _d, inp = pipe.run_full(img)
        assert w.write(img, rec, inp)
    w.close()
    return w.dir


def run_tiles(tmp_path, datasets, split_doc, *extra, name="t"):
    import test_tile_dataset as T
    m, _ = _tools()
    rc = m.main([*map(str, datasets), "--split", str(T.split_file(tmp_path, split_doc)),
                 "--name", name, "--data-dir", str(tmp_path / "root"), *extra])
    assert rc == 0
    out = tmp_path / "root" / "data" / "Tile_data" / name
    return out, json.loads((out / "manifest.json").read_text())


def sliver_dataset(root, name="w"):
    """Three overlapping pictures (12.75 s each, 6.4 s apart) and one far later.

    object 5 (port): bottom-cut 6 rows | whole 40 rows | top-cut 20 rows
    object 6 (stbd): bottom-cut 10 rows, top-cut 5 rows, never whole
    object 7 (port, far cols): whole 50 rows at t~100, top-cut 12 rows at t~200
    object 8 (port): at 3 m ground range (near range), whole"""
    d0, d1, d2, d3 = (base_db(k) for k in range(4))
    b0 = [vbox(d0, 300, 470, 430, 470, 250, 255, 5, bottom=True),
          vbox(d0, 700, 860, 700, 740, 246, 255, 6, side="starboard", bottom=True),
          vbox(d0, 100, 250, 210, 250, 20, 69, 7),
          vbox(d0, 480, 560, 540, 560, 100, 140, 8, ground=3.0)]
    b1 = [vbox(d1, 300, 470, 430, 470, 100, 139, 5)]
    b2 = [vbox(d2, 300, 470, 430, 470, 0, 19, 5, top=True),
          vbox(d2, 700, 860, 700, 740, 0, 4, 6, side="starboard", top=True)]
    b3 = [vbox(d3, 100, 250, 210, 250, 0, 11, 7, top=True)]
    # row 0 = newest, 0.05 s per row: the cut and whole views of objects 5 and 6
    # lie within 10 s of each other; object 7's second view is 100 s later
    pics = [(0, 100.0, d0, b0), (1, 93.6, d1, b1), (2, 87.2, d2, b2), (3, 200.0, d3, b3)]
    return make_pics(root, name, pics), pics


def full_label_count(out, split="val"):
    return {p.stem.rsplit("_", 1)[1]: len(p.read_text().split("\n")[:-1])
            for p in sorted((out / "labels" / split).glob("*.txt"))}


# ============================================================ B: tile writer
@needs_tools
def test_default_run_has_no_new_keys(tmp_path):
    ds, _ = sliver_dataset(tmp_path / "root")
    _out, man = run_tiles(tmp_path, [ds], {"val": ["world_a"]}, "--mode", "full")
    assert "detector_input" not in man and "exclusions" not in man
    for k in ("min_ground_range_m", "min_truncated_fraction", "min_truncated_rows",
              "exclude_pictures", "level_offset_db", "exclusions", "exclusions_matched",
              "detector_input_block"):
        assert k not in man["config"]
    assert set(man["rules"]) == {"visibility_db", "min_shadow_m", "faint_unit_fraction",
                                 "tile_edge", "min_highlight_fraction", "min_width_px",
                                 "empty_fraction_train"}
    assert "dropped_near_range" not in man["counts"]["val"]
    assert full_label_count(_out) == {"00000": 4, "00001": 1, "00002": 2, "00003": 1}


@needs_tools
def test_near_range_drops_the_label_and_keeps_the_unit(tmp_path):
    ds, _ = sliver_dataset(tmp_path / "root")
    out, man = run_tiles(tmp_path, [ds], {"val": ["world_a"]}, "--mode", "full",
                         "--min-ground-range-m", "5")
    assert man["counts"]["val"]["dropped_near_range"] == 1
    assert full_label_count(out) == {"00000": 3, "00001": 1, "00002": 2, "00003": 1}
    assert man["rules"]["min_ground_range_m"] == 5.0
    # negative ground range (across the track) is near range too
    m, _ = _tools()
    a = argparse.Namespace(min_ground_range_m=5.0, min_truncated_fraction=None,
                           min_truncated_rows=None)
    assert m.rule_drop({"ground_m": -7.0}, ("s", 0), {}, a)[0] == "near_range"
    assert m.rule_drop({"ground_m": 5.0}, ("s", 0), {}, a)[0] is None


@needs_tools
def test_truncated_slivers_against_the_largest_box_of_the_same_pass(tmp_path):
    ds, _ = sliver_dataset(tmp_path / "root")
    out, man = run_tiles(tmp_path, [ds], {"val": ["world_a"]}, "--mode", "full",
                         "--min-truncated-fraction", "0.4", "--min-truncated-rows", "8")
    c = man["counts"]["val"]
    # obj 5: 6 rows dropped (< 8), 20 rows kept (>= 0.4 x 40)
    # obj 6: no whole box -> N only: 10 kept, 5 dropped (2 counted N-only)
    # obj 7: the cut box at t~200 is another pass (> 10 s): N only, 12 kept
    assert c["dropped_truncated"] == 2
    assert c["truncated_no_whole_box"] == 3
    assert full_label_count(out) == {"00000": 3, "00001": 1, "00002": 1, "00003": 1}
    r = man["rules"]
    assert (r["min_truncated_fraction"], r["min_truncated_rows"], r["same_pass_s"]) == \
        (0.4, 8, 10.0)


@needs_tools
def test_same_pass_uses_the_fraction(tmp_path):
    m, _ = _tools()
    ds, pics = sliver_dataset(tmp_path / "root")
    stems = sorted(p.stem for p in (ds / "images").glob("*.json"))
    idx = m.pass_index(ds, stems)
    s0, s1, s2, s3 = stems
    assert idx[(s0, 0)] == (40, True) and idx[(s2, 0)] == (40, True)
    assert idx[(s0, 1)] == (10, False)
    assert idx[(s0, 2)] == (50, True) and idx[(s3, 0)] == (12, False)   # two passes
    a = argparse.Namespace(min_ground_range_m=None, min_truncated_fraction=0.4,
                           min_truncated_rows=8)
    cut = {"rows": 15, "truncated_top": True, "truncated_bottom": False}
    assert m.rule_drop(cut, ("x", 0), {("x", 0): (40, True)}, a)[0] == "truncated"
    assert m.rule_drop(cut, ("x", 0), {("x", 0): (30, True)}, a)[0] is None


@needs_tools
def test_excluded_pictures_are_left_out_and_counted(tmp_path):
    ds, _ = sliver_dataset(tmp_path / "root")
    stems = sorted(p.stem for p in (ds / "images").glob("*.json"))
    csv = tmp_path / "excl.csv"
    csv.write_text("dataset,picture,reason\n"
                   f"{ds.name},{stems[1]},stall\n"
                   f"{ds.name},{stems[3]},altitude\n"
                   f"other_run,{stems[0]},stall\n")
    out, man = run_tiles(tmp_path, [ds], {"val": ["world_a"]}, "--mode", "full",
                         "--exclude-pictures", str(csv),
                         "--min-truncated-fraction", "0.4", "--min-truncated-rows", "8")
    c = man["counts"]["val"]
    assert c["pictures"] == 2 and c["pictures_excluded"] == 2
    assert c["pictures_excluded_by_reason"] == {"stall": 1, "altitude": 1}
    assert sorted(full_label_count(out)) == ["00000", "00002"]
    # the whole box of obj 5 was excluded: its cut boxes go on N only (6 dropped)
    assert c["truncated_no_whole_box"] == 4 and c["dropped_truncated"] == 2
    e = man["exclusions"]
    assert e["matched"] == 2 and e["rows"] == 3 and e["unmatched_for_these_datasets"] == 0
    assert e["by_reason"] == {"altitude": 1, "stall": 1}
    assert len(man["rules"]["exclude_pictures"]["sha256"]) == 64


@needs_tools
def test_a_rule_needs_the_box_fields(tmp_path):
    import test_tile_dataset as T
    m, _ = _tools()
    db, boxes = T.scene()                      # fixture boxes: no ground_m / truncated_*
    ds = T.make_dataset(tmp_path / "root", "w", boxes, db, world="/worlds/world_a")
    split = T.split_file(tmp_path, {"val": ["world_a"]})
    for extra in (["--min-ground-range-m", "5"], ["--min-truncated-rows", "8"]):
        with pytest.raises(m.DatasetRefused):
            m.main([str(ds), "--split", str(split), "--name", "x",
                    "--data-dir", str(tmp_path / "root"), *extra])


# ====================================================== A: tile writer offset
def _tiles_of(gray, valid):
    from blueboat_perception.core.tiling import cut_tiles
    return {t.c0: t.gray for t in cut_tiles(gray, valid) if not t.skipped}


@needs_tools
def test_level_offset_remaps_from_the_raw_db(tmp_path):
    import cv2
    ds, pics = sliver_dataset(tmp_path / "root")
    out, man = run_tiles(tmp_path, [ds], {"val": ["world_a"]}, "--level-offset-db", "-2.0")
    di = man["detector_input"]
    assert di["level_offset_db"] == -2.0 and di["mapping"] == "fixed_gray_v1"
    assert di["source"] == "re-mapped from the raw dB" and len(di["sha256"]) == 64
    assert man["config"]["level_offset_db"] == -2.0
    iid, t0, db, _ = pics[0]
    meta = make_metadata(H=H, W=W, pitch=PITCH, image_id=iid, t0=t0)
    inp = FixedGray(level_offset_db=-2.0).run(SeabedImageInput.from_wire(envelope(meta), db))
    ref = _tiles_of(inp.gray, inp.valid)
    checked = 0
    for p in (out / "images" / "val").glob("*_00000_c*.png"):
        c0 = int(p.stem.rsplit("_c", 1)[1])
        np.testing.assert_array_equal(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), ref[c0])
        side = json.loads(p.with_suffix(".json").read_text())
        assert side["detector_input"]["level_offset_db"] == -2.0
        checked += 1
    assert checked > 0


@needs_tools
def test_a_dataset_made_with_an_offset_is_checked_with_its_own(tmp_path):
    import cv2
    d = base_db(0)
    pics = [(0, 100.0, d, [vbox(d, 300, 470, 430, 470, 40, 89, 1)])]
    ds = make_pics(tmp_path / "root", "w2", pics, offset=-2.0)
    out, man = run_tiles(tmp_path, [ds], {"val": ["world_a"]})          # stored as is
    assert man["detector_input"]["level_offset_db"] == -2.0
    assert man["detector_input"]["source"] == "the datasets' stored detector input"
    out0, man0 = run_tiles(tmp_path, [ds], {"val": ["world_a"]}, "--level-offset-db", "0",
                           name="t0")
    assert "detector_input" not in man0
    meta = make_metadata(H=H, W=W, pitch=PITCH, image_id=0, t0=100.0)
    inp = FixedGray().run(SeabedImageInput.from_wire(envelope(meta), d))
    ref = _tiles_of(inp.gray, inp.valid)
    for p in (out0 / "images" / "val").glob("*.png"):
        c0 = int(p.stem.rsplit("_c", 1)[1])
        np.testing.assert_array_equal(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), ref[c0])
        assert "detector_input" not in json.loads(p.with_suffix(".json").read_text())
    # a manifest that hides the offset fails the bit check
    mf = ds / "manifest.json"
    m = json.loads(mf.read_text())
    m["detector_input"]["params"].pop("level_offset_db")
    mf.write_text(json.dumps(m))
    mt, _ = _tools()
    import test_tile_dataset as T
    with pytest.raises(mt.DatasetRefused):
        mt.main([str(ds), "--split", str(T.split_file(tmp_path, {"val": ["world_a"]})),
                 "--name", "t9", "--data-dir", str(tmp_path / "root")])


@needs_tools
def test_unclear_level_cases_are_refused(tmp_path):
    import test_tile_dataset as T
    m, _ = _tools()
    d = base_db(0)
    pics = [(0, 100.0, d, [vbox(d.copy(), 300, 470, 430, 470, 40, 89, 1)])]
    a = make_pics(tmp_path / "root", "a", pics, world="/worlds/wa")
    b = make_pics(tmp_path / "root", "b", pics, world="/worlds/wb", offset=-2.0)
    c = make_pics(tmp_path / "root", "c", pics, world="/worlds/wc", preprocess="identity")
    split = T.split_file(tmp_path, {"train": ["wa", "wc"], "val": ["wb"]})

    def go(*args):
        return m.main([*args, "--split", str(split), "--name", "r",
                       "--data-dir", str(tmp_path / "root")])
    with pytest.raises(m.DatasetRefused, match="different level offsets"):
        go(str(a), str(b))
    with pytest.raises(m.DatasetRefused, match="not fixed_gray"):
        go(str(c), "--level-offset-db", "-2")
    with pytest.raises(m.DatasetRefused, match="no-verify"):
        go(str(a), "--level-offset-db", "-2", "--no-verify")


# ============================================================ B: evaluation
@needs_tools
def test_evaluation_rules_are_ignore_regions_and_exclusions_skip(tmp_path):
    _, ev = _tools()
    import test_tile_dataset as T
    ds, _ = sliver_dataset(tmp_path / "root")
    stems = sorted(p.stem for p in (ds / "images").glob("*.json"))
    csv = tmp_path / "excl.csv"
    csv.write_text(f"dataset,picture,reason\n{ds.name},{stems[3]},stall\n")
    split = T.split_file(tmp_path, {"test": ["world_a"]})
    base = [str(ds), "--split", str(split), "--on", "test", "--detector", "dummy_center",
            "--data-dir", str(tmp_path / "root")]
    assert ev.main([*base, "--name", "e0"]) == 0
    assert ev.main([*base, "--name", "e1", "--min-ground-range-m", "5",
                    "--min-truncated-fraction", "0.4", "--min-truncated-rows", "8",
                    "--exclude-pictures", str(csv)]) == 0
    root = tmp_path / "root" / "data" / "Perception_eval"
    r0 = json.loads((root / "e0" / "results.json").read_text())
    r1 = json.loads((root / "e1" / "results.json").read_text())
    assert r0["metrics"]["pictures"] == 4 and r0["rules"] == {}
    assert r0["metrics"]["gt_boxes"] == 8 and r0["metrics"]["ignored_boxes"] == 0
    assert r1["metrics"]["pictures"] == 3
    assert r1["metrics"]["ignored_by_reason"] == {"near_range": 1, "truncated": 2}
    assert r1["metrics"]["gt_boxes"] == 7 - 3 and r1["metrics"]["ignored_boxes"] == 3
    assert r1["exclusions"]["matched"] == 1 and r1["rules"]["min_ground_range_m"] == 5.0
    gb = r1["metrics"]["operating_point"]["recall_by_ground_range_m"]
    assert [x["band_m"] for x in gb] == [[5.0, 8.0], [8.0, 14.0], [14.0, 20.0]]
    assert gb[1]["n_gt"] == 4
    assert r1["level"]["level_offset_db"] == 0.0 and r1["level"]["refused"] is None
    assert len((root / "e1" / "per_picture.jsonl").read_text().splitlines()) == 3


@needs_tools
def test_recall_by_ground_range_band():
    _, ev = _tools()
    g = [{"box": [0.0, 0.0, 10.0, 50.0], "class_id": 0, "ignore": False, "slant_m": 7.0,
          "ground_m": 6.0},
         {"box": [100.0, 0.0, 110.0, 50.0], "class_id": 0, "ignore": False, "slant_m": 16.0,
          "ground_m": 15.0}]
    d = [{"box": [0.0, 0.0, 10.0, 50.0], "class_id": 0, "score": 0.9}]
    m = ev.evaluate([{"dets": d, "gts": g, "latency_ms": 1.0}], ["a"], [0, 10, 20], 0.1)
    gb = m["operating_point"]["recall_by_ground_range_m"]
    assert [(x["n_gt"], x["recall"]) for x in gb] == [(1, 1.0), (0, None), (1, 0.0)]


def _card(tmp_path, level=None, name="m"):
    w = tmp_path / name / "weights" / "best.pt"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"weights")
    card = {"name": name, "family": "yolo26n"}
    if level is not None:
        card["detector_input"] = {"mapping": "fixed_gray_v1", "level_offset_db": level}
    (tmp_path / name / "model.json").write_text(json.dumps(card))
    return str(w)


@needs_tools
def test_evaluation_level_must_match_the_model_card(tmp_path):
    _, ev = _tools()

    def chk(model, level, allow=False):
        return ev.level_check(argparse.Namespace(detector="yolo", detector_model=model,
                                                 level_offset_db=level,
                                                 allow_level_mismatch=allow))
    m2 = _card(tmp_path, -2.0, "m2")
    assert chk(m2, -2.0)["refused"] is None
    assert chk(m2, 0.0)["refused"] and "differs" in chk(m2, 0.0)["refused"]
    ok = chk(m2, 0.0, allow=True)
    assert ok["refused"] is None and ok["allowed_mismatch"] is True
    old = _card(tmp_path, None, "old")                 # a card from before 2026-11-30
    assert chk(old, 0.0)["refused"] is None and chk(old, 0.0)["model_card_level_offset_db"] == 0.0
    assert chk(old, -2.0)["refused"]
    w = tmp_path / "bare.pt"
    w.write_bytes(b"x")
    assert chk(str(w), 0.0)["refused"] is None and chk(str(w), -2.0)["refused"]


# ============================================================ C: model card / adapter
def test_the_card_offset_is_in_the_yolo_record_only_when_non_zero(tmp_path):
    from blueboat_perception.core.detectors.yolo import YoloDetector, card_level_offset
    from test_yolo import FakeRuntime
    d2 = YoloDetector(model_path=_card(tmp_path, -2.0, "a"), runtime=FakeRuntime())
    d0 = YoloDetector(model_path=_card(tmp_path, 0.0, "b"), runtime=FakeRuntime())
    dn = YoloDetector(model_path=_card(tmp_path, None, "c"), runtime=FakeRuntime())
    assert d2.params["model"]["card"]["level_offset_db"] == -2.0
    assert "level_offset_db" not in d0.params["model"]["card"]
    assert "level_offset_db" not in dn.params["model"]["card"]
    assert card_level_offset(None) is None and card_level_offset({"detector_input": {}}) is None


class OneToOneRuntime:
    """An NMS-free (one-to-one) head: exactly one box per object per tile, no
    duplicates -- what YOLO26 gives with ``nms=False``."""

    def info(self):
        return {"runtime": "fake-end2end", "channels": 3, "names": {0: "obj"}}

    def predict(self, images, imgsz, conf, iou, max_det):
        out = []
        for img in images:
            ys, xs = np.nonzero(img > 200)
            rows = ([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.5 + xs.size / 1e6, 0]]
                    if xs.size else [])
            out.append(np.asarray(rows, np.float64).reshape(-1, 6))
        return out


def test_nms_free_output_goes_through_shift_and_merge_unchanged():
    from blueboat_perception.core.detectors.yolo import YoloDetector
    from test_yolo import picture
    meta, db = picture(obj=(300, 470))                 # across the tile edges
    det = YoloDetector(runtime=OneToOneRuntime(), merge="greedy_nmm")
    rec, dets = Pipeline(PipelineConfig(detector="yolo"), detector=det).run(
        SeabedImageInput.from_wire(envelope(meta), db))
    assert [d["bbox_px"] for d in dets] == [[40, 300, 89, 469]]
    t = rec["summary"]["detector_tiles"]
    assert t["boxes_before_merge"] > t["boxes_after_merge"] == 1


@needs_tools
def test_train_yolo_lists_the_nano_models_and_the_card_input():
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import train_yolo
    for m in ("yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolo26s.pt"):
        assert m in train_yolo.__doc__
    assert "project's choice is ``yolo26n.pt``" in train_yolo.__doc__
    man = {"sources": [{"detector_input": {"params": {"mapping": "fixed_gray_v1",
                                                      "mapping_sha256": "ab"}}}]}
    assert train_yolo.detector_input(man)["level_offset_db"] == 0.0
    assert train_yolo.detector_input(man)["mapping"] == "fixed_gray_v1"
    man["detector_input"] = {"mapping": "fixed_gray_v1", "sha256": "ab",
                             "level_offset_db": -2.0}
    assert train_yolo.detector_input(man)["level_offset_db"] == -2.0
