# BlueBoat-Perception — design

**Status: built in Phase 2 (2026-10-16), as approved with your answers of 2026-10-16
(§2).** Where the build refined a Phase 1 detail, this file says what was built.

Companion documents:
- [`topics.md`](topics.md): the interface contract, every field;
- [`PREPROCESSING_STUDY.md`](PREPROCESSING_STUDY.md);
- [`REFERENCES.md`](REFERENCES.md);
- [`REQUESTS.md`](REQUESTS.md);
- on the SSS side, `BlueBoat-SSS/blueboat_sss/blueboat_gcs/docs/PERCEPTION_INTEGRATION.md`.

## 1. Purpose and scope

Perception turns **seabed images made by BlueBoat-SSS** into **detection data**:
- detections for the station map;
- one record per image for the future Belief module (P1 §5.1: the belief layer is the only
  object the replanner reads, CM-9).

It is deliberately small:

```
images + metadata  →  [preprocess: fixed_gray]  →  detector: dummy | YOLO over tiles  →  [calibrate: identity]  →  records
```

| In scope now | Later (designed for, not built) |
|---|---|
| ROS-free core; thin ROS node; offline CLI over recorded sessions | Confidence calibration on held-out simulated worlds (temperature / Platt, R11) |
| Dummy detector reproducing the GCS dummy, labelled dummy everywhere (still the default) | Labels from real imagery (an annotation source) |
| **YOLO detector over across-track tiles** (Ultralytics, YOLO11s / YOLO26s; 2026-10-23, §4.4, §4.10; project choice YOLO26n since 2026-11-30, §15) | Trained weights: built by the owner's simulated worlds (§15) |
| Detections on `/sss_ai/detections` (existing GCS slot) + per-image records | |
| Dataset-creation **mode** and writer, with YOLO labels from simulator ground truth (2026-10-16, §7); **tile datasets**, training and evaluation tools (2026-10-23, §7.1, §15) | |
| Identity preprocessing stage + the study | Any image-changing preprocessing, after your Phase 4 decision |

**Not Perception's job:**
- reading pings (raw or processed);
- forming images (SSS keeps image formation, the PNG, the display model and the
  windowing);
- reading simulator ground truth for anything but dataset labels (2026-10-16, §7);
- writing into recording sessions (CM-7).

## 2. Decisions (owner's answers, 2026-10-15)

| # | Decision | Consequence here |
|---|---|---|
| Q1 | The GCS publishes every image on ROS topics, recording or not | §3 |
| Q2 | Standard types + JSON; no new interfaces package (CM-1 intact) | §3, §5 |
| Q3 | Dataset mode now; MCS offers *Normal session* / *Dataset creation* on sim launches | §7, §8 |
| Q4 | Preprocessing split by data need: per-ping / geometry steps in SSS, per-image steps in Perception | §4.3 |
| Q5 | Accessible sources only | REFERENCES |
| Q6 | SSS fixes its pixel→world (convention 2: `bottom_m` + 0.285 m lever arm), versioned in the metadata; since 2026-11-15 convention 3 adds the fore/aft arm (`lever_arm_m.x`, −0.345 m adopted, not measured), placed from the transducers' point | §4.2 |
| Q7 | MCS starts Perception for personalized-world Gazebo runs (Normal/Dataset) and real-robot sessions (Normal) | §8 |
| Q8 | SSS adds per-row roll / pitch / yaw rate (from `/mavros/imu/data`) and device ping numbers | §4.1, topics.md |

Phase 2 answers (2026-10-16):

| # | Decision | Consequence here |
|---|---|---|
| 1 | The SSS profile-miss fallback fix, separate and labelled | SSS `PERCEPTION_INTEGRATION.md` §5 |
| 2 | Dataset mode also records the simulator ground truth (an archival bag). **Revised 2026-10-16:** in dataset mode in a world, the node reads it for the labels only | §7, `launch/perception_launch.py`, `core/sim_labels.py` |
| 3 | **One detection source: Perception.** The station's own dummy and any source choice are removed | §3, §8; the dummy (§4.4) is the station's former one, reproduced exactly |
| 4 | MCS changes in this session, additions only, compatible with a later "Replanner mode" row | §8 |
| 5 | Control's live-path-update work must not be affected; Control not edited | it touches nothing Perception uses |
| 6 | Simulation not modified; the simulator and yaw requests withdrawn | `REQUESTS.md` |
| 7 | Dropped sources stay dropped unless Phase 4 needs one | `REFERENCES.md` |

## 3. Data flow and transport

```
BlueBoat-SSS GCS (image formation unchanged; Q6 world-grid fix; Q8 metadata)
  SeabedImager._finish → image_ready → MainWindow._on_seabed_image   (no detector in the GCS)
     ├─ /sss_ai/seabed_analysis (unchanged topic, detections: [])
     └─ every image, recording or not: one single-thread publish job
          /sss_ai/seabed_image            sensor_msgs/Image 32FC1   raw float dB, bit-exact
          /sss_ai/seabed_image/png        sensor_msgs/Image mono8   the session PNG
          /sss_ai/seabed_image/metadata   std_msgs/String JSON      SeabedImage.metadata() + envelope
  GCS map / waterfall markers / left panel / detections.csv  ←  /sss_ai/detections only
  GCS replay "Run AI"  →  this core, in-process, through the same envelope
BlueBoat-Perception node
     JoinBuffer(key) → core.Pipeline.run(image) → ImageRecord (+ DetectionArray)
          /sss_ai/detections        vision_msgs/Detection2DArray  → GCS DetectionsListener (existing)
          /sss_ai/image_records     std_msgs/String JSON          → Belief (future), analysis
          /sss_ai/perception/status std_msgs/String JSON          → operator / tests (1 Hz)
          <data>/Perception_data/live/<stream_id>.jsonl           (record log)
          [dataset mode] <data>/Dataset_data/<name>/              (§7)
Offline CLI: same core over <session>/seabed_images/ → <data>/Perception_data/offline/<session>/
```

### 3.1 Why this transport (Q1/Q2)
- **Pixel-exact.** The 32FC1 image is the same float32 array the GCS saves as
  `_world.npz:intensity_db`. Offline input (npz + JSON) is therefore bit-identical to live
  input, which makes "offline gives the same records as live" a property of the design,
  not a hope.
- **The PNG travels too,** as mono8. Dataset mode *copies* the session picture instead of
  re-implementing the display model (§7). It is also what an annotation tool shows.
- **Standard types only.** `sensor_msgs/Image` for arrays, JSON for evolving metadata
  (the project's pattern for new data, CM-1; `/sss_ai/seabed_analysis` already does this).
  The cost is a three-part join (§3.3), which is unit-tested and counted.
- **QoS: RELIABLE, KEEP_LAST 32, VOLATILE, at both ends (CM-4).** Large samples fragment;
  BEST_EFFORT would lose a whole image to one lost fragment. 32 images is at least 90 s
  of buffer at the measured 0.1–0.36 Hz (STUDY §5).
- **Out of run bags.** Control's run bag excludes `^/(side_scan_sonar|sss_processor|sss_ai)`
  (`run_bag.py:52`), so MB-sized images never enter it. The sonar's archival record stays
  the session (`.svlog` + seabed images), and offline replay regenerates the records (§6).
- **NC #9** ("data leaves the GCS only through recording sessions") concerns persisted
  exports. A live stream is not one; `/sss_ai/seabed_analysis` already streams outside
  sessions. The GCS writes nothing new to disk.

### 3.2 Budget
- One image is 256 × W float32 with W = 1200–2402: **1.2–2.5 MB**, plus 0.3–0.6 MB mono8
  and ~0.1 MB JSON.
- At ≤ 0.36 Hz measured (≈ 1 Hz worst case at 2 m/s, finest pitch) that is **≤ 3 MB/s on
  loopback**, all on the laptop (P2 §1.1).
- `to_png8` + publish run on a dedicated single-thread pool (order kept, GUI thread free);
  Phase 3 measures the cost.

### 3.3 Key, join and loss accounting
- **Key:** `"<stream_id>/<image_id>"`. It is in `Image.header.frame_id` (documented as an
  image key; no module reads TF, P2 §4.6) and in the metadata JSON.
- **`stream_id`:** generated by the GCS at every `SeabedImager.reset()` (START), e.g.
  `gcs-20261015T140231Z-3f9a`. `image_id` restarts at 0 per stream.
- **JoinBuffer (ROS-free, `core/join.py`):**
  - releases a key when `image` and `metadata` are present (and `png` in dataset mode);
  - a key incomplete after `join_timeout_s` (5 s) is released partially:
    - metadata without pixels gives a record with `detector.status = "no_pixels"` and
      `detections: null`. That means *unknown*, not *negative*, for Belief;
    - pixels without metadata cannot be georeferenced: counted and dropped with a warning;
  - counts `completed`, `partial_no_pixels`, `partial_no_png`, `dropped_no_metadata`,
    `duplicates`, `late_parts` (a part arriving after its key was released without it), and
    per-stream `image_id` gaps. They are reported in the status topic, the node log and
    each record's `provenance.stream_stats`.

## 4. Core (ROS-free, deterministic)

Package `blueboat_perception.core`. It imports numpy and the standard library only: no
rclpy, no Qt, no OpenCV in `core/` (PNG encoding happens in the dataset writer via
OpenCV/PIL, lazily). A test sweeps the imports.

### 4.1 Input model — `core/image.py`
`SeabedImageInput` (frozen dataclass), built either `from_wire(meta_json, db_array,
png=None)` or `from_session_files(json_path, npz_path, png_path=None)`. It holds:
- `key`, `stream_id`, `image_id`, `schema`;
- `db: float32[H, W]`, with NaN meaning no sample;
- `png: uint8[H, W] | None`;
- `meta` (the parsed metadata dict);
- per-row arrays extracted once:
  - always: `t, x, y, yaw, altitude, bottom, speed, along, ping_index, gain_p, gain_s`;
  - optional (schema ≥ 5): `roll, pitch, yaw_rate, attitude_age, port_pn, stbd_pn`;
- `bin_pitch_m`, `row_geometry`, and `georef` (convention 1 if absent, else from the
  metadata).

Rules:
- Unknown or newer schemas are accepted when the required keys are present. Missing
  optional keys become `None`, never invented.
- Time ordering: row 0 is the **newest** row; `t_start_s` is the newest time (P4
  convention). Records always report `t_min_s` / `t_max_s`.

### 4.2 Geometry — `core/geometry.py`
- **Pixel → world, one function, three conventions** read from `meta["georef"]`:
  - column `j` of width `W`: `k = W/2 − 1 − j` (port, `j < W/2`) or `j − W/2`
    (starboard); `s = (k + 0.5)·bin_pitch_m`; sign `+` port, `−` starboard;
  - **convention 1** (all sessions before the Q6 fix; `georef` absent):
    `y = sign·sqrt(max(s² − altitude_m², 0))`;
  - **convention 2** (Q6): `y = sign·(lever_y_side + sqrt(max(s² − bottom_m², 0)))`, with
    `lever_y_side` from `georef.lever_arm_m`;
  - **convention 3** (GCS, 2026-11-15): the lateral rule of 2, placed from the
    transducers' point `(sx, sy) = (x, y_row) + R(yaw)·(a, 0)`, `a = georef.lever_arm_m.x`
    (+ forward); `a = 0` under conventions 1 and 2. `(x, y_row, yaw)` stays the navigation
    pose (`rows_data`); the arm is never folded into it;
  - all: `wx = sx − sin(yaw)·y`, `wy = sy + cos(yaw)·y` (the flat-seabed projection,
    R1 eq. 3.2; R6 eq. 2 with hp = 0);
  - the grids and the record's edge points (`polygon_xy`, `outline_xy`) go through one
    definition, `geometry.to_world` / `sensor_point`, in the station's operation order
    (`models/sonar.py` `sensor_point`, `seabed_imager.waterfall_pixel_to_world`). An arm of
    exactly 0 returns the row pose untouched, as the station's does: `x + cos(yaw)·0.0` would
    turn a −0.0 into +0.0 and change conventions 1 and 2 in canonical JSON;
  - any other convention is rejected at input (`InputError`, topics.md §2).
- **Why convention 3 (2026-11-15).** The transducers sit 0.345 m aft of the
  navigation point. Placed as convention 2, every world position Perception output for a
  convention-3 picture was 0.345 m along the heading off the station's grid, so one object
  passed on opposite headings came out 0.69 m apart.
- **Tested against the station's own conversion.**
  - Convention 1: the `world_x/world_y` grids of the `_world.npz` files on disk. This
    covers real `beach_sept/seabed_images_object_boiteVsDistance` and
    `merged_sessions/bath1_2`, plus the seven live sim sessions with non-zero altitude.
  - Convention 2: grids produced by the fixed imager (SSS test fixtures and a fresh sim
    session).
  - Convention 3 (2026-11-15): the GCS's own `rebuild_session` of two simulated recordings
    with the arm at −0.345 m (b3a_sea_validation, 73 pictures; the object ladder, 186):
    bit-exact on 259/259 pictures, and every detection's `world_xy` equal to the grid at its
    pixel. The same recordings rebuilt with the arm at 0 (convention 2) give records
    byte-identical to the code before the change. Evidence:
    `~/ros2_ws/sim_runs/sim_acceptance/06_sss_followup_perception/handoff_perception.md`
    (outside every repository).
  - Tolerance ≤ 1 float32 ulp, with the exact-match share reported. The GCS venv runs
    numpy 2.x, tests run numpy 1.26, so `sin`/`cos` may differ in the last bit.
- **Derived per row and side:**
  - the valid-seabed column span: finite `db` and `s ≥ altitude`;
  - `slant_range_m [min, max]` and `ground_range_m [min, max]`;
  - the footprint polygon (near / far edges every `footprint_row_step` rows, ends kept);
  - look azimuth: port `yaw + π/2`, starboard `yaw − π/2`, ENU CCW from +x;
  - row yaw rate: from the Q8 field when present, else the finite difference of the
    unwrapped row yaw over row time, labelled `derived`.
- **Per detection:**
  - side, slant and ground range;
  - grazing angle `asin(min(h/s, 1))` (R6 eq. 1, flat floor);
  - look azimuth;
  - boat heading, speed, altitude, roll and pitch at its row.

### 4.3 Preprocessing — `core/preprocess.py` (decisions of 2026-10-16, STUDY §6)
- **Protocol:** `Preprocessor.run(img) -> DetectorInput`, plus `name`, `params`
  (recorded in every record). `DetectorInput` carries the originals untouched (`db`,
  `png`), the detector's uint8 input picture `gray`, and `valid` (real, unmasked samples).
- **`fixed_gray` (the default, 6.4):** one fixed mapping of the raw dB,
  `gray = round(255·clip((db − g − R(s) − lo)/(hi − lo), 0, 1))`.
  - The parameters come from a versioned file (`core/data/fixed_gray_v1.json`), fitted
    once on real data by `tools/fit_detector_input.py`.
  - No per-image statistics and no TVG law.
- **`identity` (the baseline, 6.1):** the detector input is the GCS display PNG as is.
- **`near_range_mask_m` (6.5):** independent of the mapping; 0.0 (off) or e.g. 0.75.
- **Declared level offset `level_offset_db` (owner, 2026-11-30; `fixed_gray` only).**
  `gray = round(255·clip((db + level_offset_db − g − R(s) − lo)/(hi − lo), 0, 1))`: the
  offset is added to the raw dB before the gain step, the range reference and the window.
  - *Why.* Simulated seabed is brighter than real: +1 to +2 dB at 8–20 m inside the
    validated envelope [P12 §4]. Dataset trial 01 measured +4.1 dB against the Makurazaki
    recordings at matched grazing angle [P13 §5.1], but those are at about 10 m altitude,
    where the simulator is known to be too bright (+6 to +16 dB [P14 §2.3]), so that figure
    is an upper bound. With `fixed_gray_v1`, 4–7 % of the simulated seabed at 8–20 m clips
    at 255 [P13 §5.1], and a highlight on bright seabed is then lost in the 8-bit picture.
    The owner's value for simulated data is **−2.0 dB**, with brightness augmentation in
    training covering the rest of the uncertainty.
  - *Not a refit* (non-negotiable 7): the parameter file and its name stay `fixed_gray_v1`.
    The offset is a separate, declared input in `params` (`level_offset_db`), so it is in
    every record, dataset manifest and sidecar, tile manifest and sidecar
    (`detector_input: {mapping, sha256, level_offset_db}`), model card and evaluation that
    used it. It is written **only when non-zero**: at 0.0 the code path and every output
    are byte-identical to before.
  - *Simulation only.* Real data use 0.0. A non-zero value is not refused on undeclared
    data. Instead the node, when the run has no `world_dir` and `use_sim_time` is off, and
    the offline CLI, without `--world`, write `LEVEL_OFFSET_WARNING` into
    `provenance.warnings`. That is the run-dependent part of a record, so offline still
    equals live. `identity` refuses a non-zero offset (it maps no dB).
  - *Where.* Node parameter `detector_input_level_offset_db` (topics §6; launch argument of
    the same name), `cli/offline.py --level-offset-db`, dataset mode (the training image
    is the detector input), `tools/make_tile_dataset.py --level-offset-db` and
    `tools/evaluate_detector.py --level-offset-db` (§7.1, §15).
- **Disabled boundaries (6.6, 6.7):** `roll_correction=True` and the deferred options
  (geometric correction, despeckling, histogram equalisation, Retinex) raise.
- **Placement (Q4).** Options needing per-ping data or changing geometry belong to SSS's
  imager, so the saved images are the detector input's source. Per-image options live
  here and run identically live, offline and in dataset mode.
- **Rule.** A preprocessor never modifies its input arrays and never invents samples
  without exposing a mask (P5 §5).

### 4.4 Detectors — `core/detectors/`
- **Protocol:** `Detector.detect(inp) -> list[RawDetection]`.
  - `RawDetection = {bbox_px (r0, c0, r1, c1), center_px (row, col), class_id,
    class_name, score_raw, logit (optional)}`.
  - Also `name`, `version`, `is_dummy`.
- **`DummyCenter` (now):**
  - centre pixel `(H//2, W//2)`, class `dummy_center`, score 0.5, a zero-size box;
  - **reproduces `dummy_center_analyzer` exactly** (pixel, then world through the same
    convention, then row time). A test checks this against `detections` in the saved
    metadata on all on-disk sessions;
  - `is_dummy = True` puts `"dummy": true` in every record and detection.
- **`YoloDetector` (2026-10-23; `detectors/yolo.py`).** Ultralytics (PyTorch) behind the
  same protocol, over across-track tiles (§4.10). The stub's parameter names are kept
  (`model_path`, `input_size`, `tile_stride`, `score_threshold`, `nms_iou`), plus
  `tiling` (`tiles` | `full`), `tile_size`, `min_valid_fraction`, `merge`,
  `merge_threshold`, `max_det_tile`, `device`, `seed`.
  - YOLO resizes its input to a fixed square [R10 fig. 1]; the picture is 256 × W
    (W up to 2402), so the adapter **tiles** across track at native resolution and merges
    across tiles; `tiling: full` letterboxes the whole strip (the comparison baseline);
  - its score is `Pr(Object)·IOU` or `Pr(Class)·IOU`, **not a calibrated probability**
    [R10 §2 eq. 1], hence §4.5; the detector threshold is low (0.01) on purpose, and
    only the GCS map applies a display cut (`map_min_confidence` 0.10, §5);
  - weaker on small objects and groups [R10 §2.4];
  - `ultralytics` and `torch` are imported only when a YOLO detector is built (the import
    sweep blocks them); tests inject a fake `runtime`. Ultralytics becomes a superproject
    dependency later (owner, 2026-10-23); a weights file is `detector_model`.
  - Both families predict through the one-to-many head with NMS by default [S1
    `models/yolo26`], so the in-tile NMS (`nms_iou` 0.7, Ultralytics' default) applies to
    YOLO11 and YOLO26 alike.

### 4.5 Calibration — `core/calibration.py`
- **Protocol:** `Calibrator.calibrate(score_raw, logit, class_id) -> float in [0, 1]`,
  plus `name`, `params`. Default `Identity` (returns `score_raw`, sets
  `calibrated = false`).
- **Future (R11):** temperature scaling (§4.2 eq. 9), Platt or isotonic (§4.1), fitted on
  a **held-out set from the same distribution** (§4). Practical consequences:
  - fit separately for sim-trained-on-sim and real deployments;
  - evaluate with reliability diagrams and ECE/MCE (§2 eq. 3, 5);
  - R11 covers classification; applying it to detector scores is an extension to
    validate, not assume.
- P1 §8.2 ⚠: raw scores must not feed a Bayesian belief grid as probabilities. So every
  detection carries `confidence_raw`, `confidence` and `calibrated`, and Belief must use
  `confidence` only when `calibrated` is true.

### 4.6 Localisation uncertainty — `core/uncertainty.py` (model `geometric_v1`)
The covariance is computed in the boat frame (across = look direction, along = heading)
and rotated to the world frame:
- `σ_across² = pitch²/12 + ((h/g)·σ_h)² + σ_nav²` — bin quantisation; the altitude error
  propagated through `g = sqrt(s² − h²)` (R6 eq. 2);
- `σ_along² = (s·sin θh)²/12 + row_pitch²/12 + (g·σ_ψ)² + σ_nav²` — beam footprint
  R1 eq. 2.10 / R12 eq. 1 with θh = 0.5° (P1 §1); row quantisation; heading error;
- plus the pixel extent of the box for non-point detections.
- Parameters `σ_h` (0.10 m), `σ_ψ` (2°) and `σ_nav` (1.0 m) are **assumptions, not
  measurements**. They are recorded with the covariance (`covariance_model`) and flagged
  in `topics.md` §6 as missing data, to be measured against USBL ground truth (P1 §8.4).
  The flat-floor misplacement of tall objects (STUDY §1.2) is a bias, noted, not added.

### 4.7 Records — `core/records.py`
- One `ImageRecord` per input image, **with or without detections**.
- Fields are given in `topics.md` §4: identity, provenance, time, track per row,
  footprint, per-side ranges, summary, detections.
- **Canonical JSON:** `sort_keys=True`, compact separators, `allow_nan=False`
  (NaN → `null`), Python's shortest-round-trip float repr.
- Everything run-dependent (wall time, latency, host, stream counters) lives under
  `provenance`.
- **Equality** (live vs offline, run vs run) compares records with `provenance` and
  `source` removed. A test asserts byte equality of the rest.

### 4.8 Pipeline — `core/pipeline.py`
`Pipeline(PipelineConfig, *, preprocessor=, detector=, calibrator=).run(img) ->
(record, detections | None)`; `run_full(img)` also returns the `DetectorInput` (the
dataset writer's training image). It is pure: same input and config give the same
output. There is no randomness, wall time or global state.

### 4.9 Offline reader — `core/session.py`
Iterates a GCS session (`<session>/seabed_images/`), a merged session, or a "Save
pictures" folder (`seabed_images_<log>/`) in `image_id` order. It builds
`SeabedImageInput` from `metadata/*.json` + `*_world.npz` (+ PNG). `stream_id` comes from
the metadata (schema ≥ 5), else `session:<folder name>`. Read-only (CM-7, NC #6).

### 4.10 Tiling and merging — `core/tiling.py`, `core/merge.py` (owner's decisions, 2026-10-23)
- **Tiles.** 256 × 256 px at native resolution, never resized; a tile spans the picture
  height (256 rows), so tiling is across track only — the GCS already overlaps
  consecutive pictures by 50 % along track. Starts `0, S, 2S, …` while `start + T ≤ W`,
  plus a flush tile at `W − T`, so no column is lost (W = 2400: 18 tiles, the last at
  2144). The nadir stays in the tiles (one continuous strip). Stride 128 (50 %) by
  default; 64 is a comparison arm. Sliding square windows across track with overlap are
  established practice for SSS detection [R23 §2.1.2: 320 × 320, 40 % overlap] and for
  tiled detection generally [R13 §3; R25 §4.2–4.3].
- **Short or narrow pictures.** The last picture of a run has 2–255 rows (the GCS's
  flush): tiles are padded below the oldest row with invalid zeros, detections wholly in
  padding are dropped and the rest clipped; the record is produced as for any picture.
  A picture narrower than a tile is padded on the right the same way.
- **Skips.** A tile is skipped only when its valid share is below `min_valid_fraction`
  (0.001); the nadir band is valid data. Skips are counted (`summary.detector_tiles`).
- **One picture in, one record out.** Each tile's boxes are shifted by the tile's column
  offset, merged, turned into inclusive integer pixel boxes (edges rounded half up), and
  then go through the existing calibration, georeferencing (box **centre** = object +
  shadow, so `world_xy` sits mid-box, i.e. outward of the object by half its shadow —
  accepted, owner 2026-10-23), turn flags, uncertainty and record path unchanged. No
  tracking across pictures (Belief's job). At most 999 detections per picture
  (`MAX_DETECTIONS`, the uid range), in descending score; the cut is counted
  (`processing.detector.capped`).
- **Merging (two rules, chosen by evidence).** An object up to 129 px wide lies whole in
  at least one tile, but a highlight + shadow box can be wider [R13 §3: larger objects
  "may not fit within a slice"], so it appears as partial boxes in neighbouring tiles.
  - `nms`: per-class NMS at IoU 0.5 — the SAHI paper's merge [R13 §3–4] and Yu et al.'s
    [R23 §3.3.2]. A piece cut by a tile edge can have IoU < 0.5 with the whole box and
    survive as a duplicate (tested).
  - `greedy_nmm`: greedy merging on intersection-over-smaller ≥ 0.5, merged box = union,
    **score = max** of the group (the SAHI software [S2]; not in the paper, so
    `[engineering]`). Ünel et al. merge on a 25 % intersection [R25 §4.3]. Known
    limitation: the anchor of a group is its best-scored box; if a cut piece outscores the
    whole box, a far piece that does not overlap that piece stays separate (tested with a
    tie). At a low detector threshold, weak boxes can also join a group and widen the
    union (seen in the smoke run, not a result).
  - **Decision: pending the comparison** on held-out simulated worlds (§15); `nms` is
    the default until then. The decision and its evidence go here.
- **Determinism (offline = live).** Same picture + same weights + same machine → the same
  record: tiles in column order, one batch per picture, seed fixed,
  `torch.use_deterministic_algorithms` (warn-only), CPU by default; boxes rounded to
  1e-3 px and scores to 1e-6 before merging, inclusive integer boxes after. Byte equality
  is tested on CPU with real Ultralytics (YOLO11n / YOLO26n, untrained) and with a fake
  runtime. GPU inference, or another CPU, may differ in the last bits of a score; the
  record states the device.
- **What the record names** (additive, `topics.md` §4): `processing.detector.params` —
  weights file name and SHA-256, the model card (family, dataset, seed) from
  `model.json`, runtime and library versions, device, tiling, input size, thresholds,
  merge rule and rounding; `summary.detector_tiles` — tiles cut / skipped, boxes in
  padding, before / after merge; `processing.detector.capped`. A YOLO detector without
  a detector input (`identity` without its PNG) gives `status: no_detector_input` and
  `detections: null` (unknown, never "searched, nothing found"). The dummy's records are
  byte-identical to before (checked against the unmodified code).

## 5. Outputs (summary; full contract in `topics.md`)
- **`/sss_ai/detections`** (`vision_msgs/Detection2DArray`, one array per image, possibly
  empty) is the GCS's existing slot (`detections_listener.py`). Contents:
  - `bbox.center.position` = world x/y in odom metres; `bbox.size_x/y` = extent in metres
    (≥ 0.5 m for drawing, as the listener clamps);
  - `results[0].hypothesis` = class name and **calibrated** confidence;
  - `results[0].pose` = world position + 2×2 covariance (indices 0, 1, 6, 7);
  - per-detection `header.stamp` = the detection's **row time**;
  - `id` = decimal string uid `2_000_000 + 16·image_id + k` (k < 16; a 17th detection of
    one image takes `1_000_000_000 + 1000·image_id + k`), distinct from the station's
    former in-process range `1_000_000 + …`.
- **Map filter (owner, 2026-10-23):** only detections with `confidence >=
  map_min_confidence` (0.10) are put on `/sss_ai/detections`; the record keeps every
  detection above the detector threshold, with the same uids (`pipeline.on_map`).
- **`/sss_ai/image_records`** (JSON, RELIABLE / KEEP_LAST 100) carries the Belief record
  (§4.7).
- **`/sss_ai/perception/status`** (JSON, TRANSIENT_LOCAL depth 1, 1 Hz) carries mode,
  counters and latency percentiles.
- **Record log:** `<data>/Perception_data/live/<stream_id>.jsonl`, one canonical record per
  line (`record_log: true` by default), so live and offline can be compared (§9).

`<data>` is `<root>/data/`, `<root>` resolved exactly like Control's
`custom_functions.data_root` (`core/dataroot.py`): parameter `data_dir`, then
`$BLUEBOAT_DATA_DIR`, then the parent of the first `$COLCON_PREFIX_PATH` entry, then the
cwd. Normally `~/ros2_ws/data/` (file-interfaces skill). Names are claimed exclusively
(`-2`, `-3`, … on a clash), never overwritten.

## 6. ROS node (thin) and offline CLI
- **`perception_node`** (`ros/perception_node.py`): subscriptions per §3 (RELIABLE /
  KEEP_LAST 32); `JoinBuffer` → `Pipeline` → publish; wall-clock latency measured from
  the receipt of the last part to publish; status at 1 Hz.
  - **Parameters:** `mode` (normal|dataset), `dataset_name`, `world_dir`, `data_dir`,
    `record_log`, `join_timeout_s`, `detector` (dummy), `preprocess` (fixed_gray | identity),
    `detector_input_mapping` (fixed_gray_v1), `near_range_mask_m` (0.0), `turn_window_s` (1.0),
    `calibration` (identity), `sigma_h_m`, `sigma_heading_deg`, `sigma_nav_m`,
    `footprint_row_step`, `label_source` (auto | none), `label_min_rows` (3),
    `label_wait_s` (3.0); since 2026-10-23 `map_min_confidence` (0.10) and the YOLO
    parameters (`detector_model`, `detector_device`, `detector_tiling`, `tile_size`,
    `tile_stride`, `tile_min_valid_fraction`, `detector_input_size`,
    `detector_score_threshold`, `detector_nms_iou`, `merge`, `merge_threshold`,
    `detector_max_det_tile`; `topics.md` §6). The CLI takes the same names as options.
  - **Ground truth only for the dataset labels (owner's decision, 2026-10-16).** The
    node subscribes to `/side_scan_sonar/ground_truth/{contacts,sensor}` only in
    `mode:=dataset` with a `world_dir`, from `_open_labels`, through
    `ros/ground_truth.py` (the one online file naming them). Their data reach only the
    dataset label source; the pipeline never sees them. It never subscribes to
    `/sim/sea_state/*`. Tests: the source sweep, the AST check of where the
    subscription is made, the detection path's imports, records identical with and
    without labels.
  - SIGINT flushes the record log and the dataset manifest.
- **Launch** `launch/perception_launch.py`:
  - arguments `mode`, `dataset_name`, `world_dir`, `data_dir`;
  - in `mode:=dataset` only, it also starts the archival ground-truth recorder (§7);
  - `use_sim_time` is not used: the node uses the image's own stamps for data and the wall
    clock for latency only.
- **Offline CLI** `blueboat-perception-offline SESSION [--out DIR] [--dataset NAME
  [--world DIR --ground-truth-bag BAG]]`:
  - the same `Pipeline` over `core/session.py`;
  - with `--world` and `--ground-truth-bag`, the dataset is labelled from a recorded
    ground-truth bag by the same label source as live;
  - writes `records.jsonl` + `detections.json` + `summary.json` to
    `<data>/Perception_data/offline/<session>/` by default;
  - refuses an `--out` inside the session tree (CM-7).

## 7. Dataset-creation mode (structure; Q3)
- **Switch:** `mode:=dataset`. Normal processing continues (detections still reach the map)
  and `DatasetWriter` (`core/dataset.py`) also writes each completed image to
  `<data>/Dataset_data/<name>/`. `<name>` comes from MCS:
  `<YYYY_MM_DD-HH_MM_SS>-<note>`.

```
<name>/
  manifest.json          blueboat_perception/dataset_manifest/1: versions, mode, world_dir, stream ids,
                         image count, label source, created (UTC), the run's config
  data.yaml              Ultralytics: train/val placeholders (the whole set) + names (the object types of
                         the world, sorted, ids from 0); names: {} without a label source
  images/<stem>.png      the DETECTOR INPUT (the configured preprocessor's `gray`; stem = <stream_id>_<image_id:05d>)
  display/<stem>.png     the GCS display PNG, preserved verbatim
  images/<stem>.json     sidecar: Aug-Studio AcquisitionMeta fields (layout "dual", altitude_m, slant_range_m,
                         res_across_m, res_along_m, speed_mps, heading_deg, prf_hz, depth_m, timestamp)
                         + "gcs_metadata": the full seabed metadata (ignored by the Aug Studio, extra="ignore")
                         + "perception.labels": every box's detail (below)
  labels/<stem>.txt      YOLO: one line per object (highlight + shadow box); empty = no object
  raw/<stem>_db.npz      raw float32 dB (lossless)
  ground_truth_bag/      sim only: archival `ros2 bag record /side_scan_sonar/ground_truth/{contacts,sensor}`
```

- **Labels (2026-10-16): `core/sim_labels.py` `SimGroundTruthLabelSource`.** It is used
  in dataset mode with a simulator world (else `NullLabelSource`, empty labels).
  - **Inputs:**
    - the world folder's objects (`metadata.yaml`, else `scene_manifest.yaml`) and its
      terrain (`depth.npz`, else `scene.npz` read around each object);
    - the simulator's per-ping ground truth: the transducer pose each side was rendered
      from (`.../sensor`, with its `altitude_m`), and the renderer's contacts (`.../contacts`:
      which objects a ping saw and whether they are visible; a contact never sets a box
      extent, 2026-11-18).
  - **Join:** each picture row → its source ping `(side, device ping_number)`, the
    nearest stamp resolving counter restarts.
  - **Per ping, the renderer's own geometry:**
    - the object's oriented footprint clipped to the beam strip `|along| <= min(3σ,
      R_max·θ/2)`, σ = R·θ/2.355, θ = 0.5°;
    - highlight from the nearest top point to the far top edge;
    - shadow end = the flat-floor tip from the object's metadata and the seabed under it
      (2026-11-18; before, the longer of that tip and the renderer's mask length, which on the
      production ray-cast runs 5–35 bins past the picture's shadow: superproject
      `SIM_VALIDITY_CONDITIONS.md` §5.5). Measured on the c2 campaign mission against the acceptance report's picture-based shadow ends (`~/ros2_ws/sim_runs/sim_acceptance/05_report/c2/c5_mission_dense_high_s1.json`): label end minus picture end
      +9.1 / +35.2 bins before, +9.1 / +14.4 after (concrete block / mooring block);
    - ±2 bins for the pulse envelope;
    - device bins `L/N` (the GCS pitch is `L/(N − 1)`).
  - **Box:** one per object, side and contiguous row run = the union over its rows,
    kept with ≥ `label_min_rows` rows.
  - **Not labelled (counted in the manifest):** multipath ghosts, wall echoes, and
    pings where the object is not visible or outside the beam.
  - **Classes (owner, 2026-10-24):** defined per dataset from 0 = the sorted object types
    of the world (`classes_for`), so a simulator update that removes, renames or adds a
    class needs no Perception change. Ids are local to a dataset; datasets are joined by
    name in `tools/make_tile_dataset.py`. The 2026-10-16 frozen `yolo_classes_v1` list
    (append-only, checked against the simulator's source) is retired; the file stays as
    a legacy reference. Consequence: a model's class list is the union of its training
    datasets' names (`model.json` `dataset.classes`), and a class absent from every
    training world cannot be learnt.
  - **Checked against the simulator's renderer** (`LIVE_CHECKS.md` check 6): noise-free
    renders of the recorded pings, with and without the objects. Over 178 pings of a
    live run, the label interval encloses the object's influence at the near edge in
    87 % (median slack 4 bins) and at the far edge in 94 % (median 8 bins). It misses
    the object in 1 ping where the render shows it. Live labels equal the offline
    re-labelling from the bag byte for byte (20 / 20).
- **Timing:** a picture waits (in order) until its rows' ground truth and the next ping
  have arrived (`ready`), at most `label_wait_s`. `shutdown()` writes what is waiting,
  and the sidecar records `ground_truth_coverage`.
- **The ground-truth recorder** (answer 2) is a separate `ros2 bag record -o
  <dataset>/ground_truth_bag --topics /side_scan_sonar/ground_truth/{contacts,sensor}`
  process started by `launch/perception_launch.py` in `mode:=dataset` when `world_dir` is
  set (a simulated world run). The launch file claims the dataset folder and passes it to
  the node (`dataset_path`), so both write into the same folder. The bag is the archival
  copy: `blueboat-perception-offline --world --ground-truth-bag` re-labels from it, and
  equals the live labels (check 6).
- **Intensity mapping (2026-10-16).** Under `fixed_gray` the training image is a linear dB
  window after the fixed range normalisation: the sidecar declares `intensity_mapping:
  log` with `log_range_db = hi − lo`, which the Aug Studio's `log` inversion matches
  exactly (R-3 resolved for this path). Under `identity`, the gap below remains.
- **Intensity mapping gap (identity).** The GCS PNG is the display model's `power` transfer, which the
  Aug Studio's `IntensityMapping` vocabulary (`linear | gamma | log`, `core/meta.py`)
  cannot express. The sidecar therefore does **not** set `intensity_mapping`, which would
  mis-declare it, and the manifest records `"intensity_mapping": "gcs_display_power
  (not expressible in Aug Studio; REQUESTS R-3)"`. Until R-3 is resolved, Aug Studio
  intensity-domain families must not be run on these datasets. The raw dB in `raw/` keeps
  the dataset invertible.
- **Splits are not made by the writer.** Split by session or site later, never by image:
  consecutive images overlap 50 % (R12 §4 splits by site for the same reason). The tile
  dataset writer does it, by world (§7.1).
- Nothing is ever written into a session folder (CM-7). Re-running the same name gets a
  `-2`, `-3`, … suffix (O_EXCL), never an overwrite.

### 7.1 Tile datasets — `tools/make_tile_dataset.py` (2026-10-23)
- **Input:** dataset-mode folders + a split file (world → `train` / `val` / `test`), never
  by image [R12 §4]; a world in two splits is refused. The held-out `test` worlds are
  never used to tune anything.
- **Same function as inference:** tiles come from `core/tiling.py` applied to the dataset's
  own training image (the detector input), `valid` rebuilt from the raw dB and the
  near-range mask; a `fixed_gray` dataset's stored picture must equal the re-mapping of
  its raw dB bit for bit (else refused).
- **Visibility rule (owner, 2026-10-23, provisional):** per box, the raw-dB contrast of its
  highlight and shadow against the background (`tools/label_visibility.py`, shared with
  `draw_labels.py --stats`): visible if highlight ≥ +2 dB or shadow ≤ −2 dB. Faint boxes
  are dropped and a unit (tile) holding ≥ 50 % of one is left out of the tile dataset, so
  the model is never told "faint object = background"; in evaluation they are ignore
  regions. The simulator's `visible` flag only means taller than 5 mm and lit (renderer
  `GroundTruthContact`), not a contrast. The 2 dB is to be tuned on the first datasets.
- **Tile edges, rule B + (i) (owner, 2026-10-23):** a box cut by a tile edge keeps its
  clipped label when ≥ 50 % of its **highlight** columns are inside and the clipped box is
  ≥ 4 px wide; otherwise the label is dropped and the tile kept. A highlight up to 129 px
  wide is whole in some tile at stride 128, so no object is lost. Literature check: the
  Ultralytics training pipeline does the same on its own crops (boxes keeping < 10 % of
  their area are dropped, the image kept; S1 `box_candidates`); Ünel et al. train on
  tiles and accept losing the annotations of objects that do not fit [R25 §4.2]; the
  SAHI paper and the two sonar papers state no rule [R13, R23, R24]. One tension, noted:
  Ultralytics' tips page says "All instances … must be labeled. Partial labeling will not
  work" [S1]; a fragment with < 50 % of its highlight in a tile is such an unlabelled
  instance. Expected to be rare on a surface vessel (short shadows, owner).
- **Label rules for the first training (owner, 2026-11-29/30; off by default, recorded in
  the manifest's `rules` only when given).** They act on the box JSON of `sim_labels`
  (`ground_m`, `truncated_top` / `truncated_bottom`, `rows`, `object_id`, `side`). A box
  they drop loses its label, the tile is kept, and the box still counts as "not
  background" when the other boxes' visibility is measured. Counts are per picture box.
  - *Near range* `--min-ground-range-m 5`: a box with `ground_m < 5` is dropped,
    negative values included (the object across the track, often boxed on both sides of
    the water column). Why: the simulator's validated ground range starts at 5 m [P12 §2],
    and under the boat the labels are wrong. Dataset trial 01 moved 2 310 such boxes, 727
    of them with a negative ground range [P13 §5.1].
  - *Along-track slivers* `--min-truncated-fraction 0.4 --min-truncated-rows 8`: a box
    cut by the picture's top or bottom edge is kept only if `rows ≥ 8` and `rows ≥ 0.4 ×`
    the largest `rows` of the same object on the same side in the same pass. A pass is the
    boxes of the dataset whose row times lie less than 10 s apart, chained in time order;
    times come from the sidecar's `rows_data`. Why: the GCS overlaps consecutive pictures
    by 50 % along track, so the whole object is normally in a neighbouring picture and the
    sliver adds only a misleading label. A pass with no untruncated box keeps the rule on
    N only (`truncated_no_whole_box`).
  - *Excluded pictures* `--exclude-pictures FILE` (CSV `dataset,picture,reason`, with the
    dataset's folder name and the picture's stem): the pictures are left out entirely,
    also from the pass reference, and counted by reason (`exclusions`). The trial's list
    covers stop-and-go stalls, altitude outside 4.5–7.0 m and parts after an
    interruption [P13 §5, §5.1].
  - The evaluation (§15) applies the same three options to the full-picture ground truth.
- **Level offset** (§4.3): without `--level-offset-db` each dataset's own detector input
  is tiled, and datasets of different offsets are refused. With it, the stored picture is
  first checked bit for bit against `fixed_gray` with the offset the dataset was made with
  (`manifest.detector_input.params.level_offset_db`, absent = 0.0), then re-mapped from
  the raw dB with the requested one. Unclear cases are refused, not guessed: an `identity`
  dataset or one without `detector_input`, `--no-verify` with a re-map, or sources of
  different mapping files.
- **Background:** empty tiles are capped at 10 % of the **train** units (seeded;
  Ultralytics' "about 0–10 % background images" [S1]); val and test keep every unit.
- **Classes:** datasets are joined **by name**: the tile dataset's list is the sorted union
  of the names of all input datasets (every split, one id space; `--classes FILE` fixes
  it) and each label is remapped through its dataset's own `data.yaml`. A box whose type
  disagrees with its dataset's name for that id, and an unlabelled dataset (unless
  `--unlabelled`), are refused; a class with no train example is reported. The evaluation
  compares predicted `class_name` with the ground truth's `type`, never ids.
- **Output:** `<root>/data/Tile_data/<name>/` — `data.yaml` (3-channel), `data_gray1.yaml`
  (`channels: 1`), `images|labels/{train,val,test}`, `manifest.json` (configuration, split,
  seed, sources with manifest SHA-256, code version, counts, every drop). `--mode full`
  writes whole pictures for the squeeze baseline.
- **Aug Studio:** a tile does not start at the nadir, so the Aug Studio's range map (range
  from the nadir edge) would be wrong on it. Tile sidecars are a new schema
  (`tile_sidecar/1`) declaring only the intensity mapping and along-track facts; run the
  Aug Studio on the full-picture dataset.

## 8. MCS changes (ordered by you, Q3/Q7 and answer 4; built 2026-10-16, additions only)
- **`LaunchDialog`, Gazebo + Controller source:** a new **Session** row with *Normal
  session* / *Dataset creation*, its own row after *Robot file*. It is stored as
  `LaunchParameters.perception_mode`, which is **not a launch argument**: `to_cli()`,
  `launch_target()` and the sea companion are unchanged for every launch (smoke-pinned).
  A later "Replanner mode" / path-source row can be added beside it the same way. The
  world is chosen after this dialog, so the row shows for every Gazebo controller run; the
  companion decides at launch (§ below). The dataset name is
  `<YYYY_MM_DD-HH_MM_SS>-<note>` from the launch time and the run's wire note
  (`sim-<note>`), `perception_dataset_name`.
- **`launch_manager.perception_command(cfg, params)`:** a new companion beside the sea and
  guardian ones.
  - It runs for `simulation and world_dir and not replay_bag` (personalized worlds: the
    only sim runs with a sonar) in the chosen mode, and for **every real-robot launch** in
    `normal`.
  - Never for the empty world (no sonar; the console says so) or a bag replay.
  - Command: `ros2 launch blueboat_perception perception_launch.py mode:=…
    dataset_name:=… world_dir:=…`.
  - Best-effort: a missing package (ament index) gives a console line, never an aborted
    mission. It is signalled with the other companions on stop (N1 unaffected: Perception
    has no actuators).
- **Settings:** `mcs/config/settings.py` gets `PerceptionConfig` (`enabled`, `package`,
  `launch_file`).
- **Tests:** `smoke_test.py` gets a `perception ok` block covering which launches get the
  companion, the CLI, the dialog row and the dataset name. `ruff check .` must stay clean.
- **Docs:** `docs/03_ros_integration.md`, `docs/04_user_guide.md`, and MCS `CLAUDE.md` §2
  (companions, launch-argument checklist).
- Nothing in `mcs/` imports Perception.
- **The GCS is separate.** It is started by the operator, not by MCS. It has no detector
  of its own since answer 3, so with Perception running its map shows Perception's
  detections, and only those; there is nothing to configure.

## 9. Live / offline equivalence
For any image saved in a session, the offline input is bit-identical to the live input.
`intensity_db` is lossless in the npz, and the metadata JSON round-trips Python floats
exactly. With `Pipeline` pure (§4.8), the records are identical apart from `provenance`
and `source`. Tests:
- (a) core: wire-path vs file-path construction of the same image gives identical records;
- (b) Phase 3: a live sim run with `record_log`, then the offline CLI over its session,
  compared record by record.

Images produced while no session was recording exist only live; their records exist only
in the live log, and the comparison reports their count.

## 10. Performance
- **Target:** per-image processing (join complete → publish) ≪ the image period, with
  ≥ 10× margin. That is < 250 ms against the ≥ 2.8 s measured period.
- The dummy and geometry are vectorised numpy. The footprint uses `footprint_row_step`
  rows.
- Measured and reported in Phase 3 as p50/p95/max over a run, split into join wait /
  pipeline / publish.

## 11. Testing (Phase 2 gate)
pytest, ROS-free core, run with `/usr/bin/python3` (SSS conftest pattern: ROS blocked on
`sys.meta_path` for the import sweep; node tests skipped via `find_spec` + `skipif`, never
a module-level `importorskip`). Tests:
- geometry vs the station (§4.2), all three conventions;
- dummy equals the station dummy on all on-disk sessions;
- one record per image, including images with no detection, and `no_pixels` records;
- record completeness and types against the `topics.md` schema;
- determinism (two runs → byte-identical JSONL);
- wire vs file equivalence;
- JoinBuffer (ordering, timeout, gaps, duplicates);
- dataset writer layout + manifest, suffix on name clash, never inside a session;
- import sweep (no rclpy/Qt in `core/`);
- no ground-truth subscription in the online sources.
- (2026-10-23) tiling (starts, coverage, padding, skips), merging (split boxes, order),
  the YOLO adapter with a fake runtime and, when installed, real Ultralytics (offline =
  live byte equality), the 999 cap, the map filter, the tile dataset writer (rule B + (i),
  visibility, background share, class union by name), the evaluation (AP, matching, ignore).

Corpus tests skip cleanly without `$BLUEBOAT_DATA_DIR` data.

## 12. Project rules, how each is met

| Rule | How |
|---|---|
| CM-1 | No new message type; standard types + schema-tagged JSON; new topics additive |
| CM-2 | Same topics, types and QoS in sim and real. The GCS is the producer in both graphs, and Q8 attitude comes from `/mavros/imu/data`, present in both (mavros / shim). The ping quaternion (yaw-only on the real boat, full in sim) is never used |
| CM-3 | Perception's package never imports or patches another module. The SSS (task B, Q6, Q8) and MCS (Q3/Q7) edits are made inside those modules by your order and documented there |
| CM-4 | Image topics RELIABLE / KEEP_LAST 32 at both ends; detections keep the listener's default profile |
| CM-7 | Never writes into session folders; dataset and offline outputs in their own roots, O_EXCL names |
| CM-9 | Records are designed for Belief as the only consumer of evidence (footprint, look directions, empty-image records) |
| CM-10 | Input is the boat-relative waterfall tile, never a mosaic crop |
| CM-11 | (Revised 2026-10-20, root `CLAUDE.md`.) The headline detector is a YOLO model trained on simulated datasets (dataset mode → tile datasets), calibrated on held-out simulated worlds; split and calibrate by world. Real data validates later; results are stated "on simulated data" (CM-13) |
| CM-14 | Offline CLI over recorded sessions gives the same records as live |
| "Online code never reads sim ground truth" (revised 2026-10-16: except the dataset labels) | Only `ros/ground_truth.py` names the topics, subscribed from the dataset set-up only; the detection path never imports the labeller; records identical with or without labels; test-enforced |

## 13. Alternatives considered and rejected
- **File spool + notification** (GCS writes npz/json per image, Perception watches):
  writes data outside sessions (NC #9 strain); ~50 ms of disk/zlib per image; the current
  `_finish` publishes paths before the asynchronous save completes (a race).
- **Perception rebuilds images from pings:** duplicates image formation and makes
  Perception read pings, against the brief.
- **Own interfaces package (typed `SeabedImage` / `ImageRecord`):** atomic and typed, but
  the first message definitions outside `blueboat_interfaces` (a CM-1 exception), with
  both SSS and Belief depending on it. Revisit when Belief freezes its needs, as HANDOVER
  §3.1bis plans for `seabed_analysis`.
- **Base64 pixels inside JSON:** ×1.33 size plus encode cost, and opaque.
- **Re-implementing the display model in Perception** to get the PNG: two implementations
  that can drift; the PNG is transported instead.
- **Labelling after the run from the archival bag only** (the rule as first written):
  rejected on 2026-10-16 by your decision. MCS stops the launch with a SIGINT ladder, so
  a post-run labeller could be killed or race the node's last images. The live label
  source plus the bag's offline re-labelling give the same labels (check 6).
- **A separate labeller process** beside the node: rejected for the same race on the
  last images at shutdown.

## 14. Open items carried to `.claude/TODO.md`
- Phase 4 preprocessing decision (STUDY §6).
- The merge rule decision (§4.10) and the visibility threshold (§7.1), on the first
  simulated datasets; the uid's overflow range (k ≥ 16) and the 999 cap are in place, a
  stream-aware uid is not (uids repeat across GCS streams, as the station's did — SSS
  `TODO.md`).
- Calibration data split and calibrator fit (R11).
- Aug Studio intensity-mapping gap (REQUESTS R-3).
- Measure `σ_nav`, `σ_ψ`, `σ_h` against USBL.
- Typed messages once Belief exists.

## 15. Training and evaluation — `tools/train_yolo.py`, `tools/evaluate_detector.py` (2026-10-23)
- **Model: YOLO26n, COCO-pretrained (owner, 2026-11-30).** `train_yolo.py --model` takes
  `yolo11n.pt | yolo11s.pt | yolo26n.pt | yolo26s.pt`; the project's choice is
  `yolo26n.pt`. Reasons:
  - *Newest Ultralytics family.* Released January 2026 (owner's statement; the docs page
    read on 2026-11-30 gives no date). It has STAL ("Small-Target-Aware Label Assignment
    … maintain positive label coverage for small objects") and an optional one-to-one,
    NMS-free head [S1 `models/yolo26`, read 2026-11-30]. Prediction still defaults to the
    one-to-many head with NMS: Ultralytics' `nms` is "None: external NMS (default)" and
    the adapter never sets it [S1 `default.yaml` 8.4.222]. So the in-tile NMS, the shift
    back into picture pixels and the merge stay as they are (§4.10). A test with an
    NMS-free fake head shows its output goes through shift-and-merge unchanged.
  - *Nano.* The published side-scan comparisons in the project's literature notes find
    the smallest gap between noisy and clean data for the nano models (YOLO26n: mAP50
    0.892 noisy, 0.885 clean; 2.375 M parameters), and model size correlates with
    overfitting [P11 §2, Liu D. et al. 2026]. The risk here is simulation-to-real
    transfer, not capacity.
  - *COCO-pretrained.* Transfer learning is the largest lever in the same sources
    (e.g. YOLO11n mAP50:95 0.674 → 0.731) [P11 §2, Liu et al. 2026].
  - *Needs* `ultralytics` ≥ the 8.4 release that ships `yolo26n.pt`. 8.4.184 (the laptop,
    2026-10-23) and 8.4.222 (inspected 2026-11-30) both do; srv11 has no ultralytics or
    torch installed.
- **Training:** YOLO11s or YOLO26s from their pretrained checkpoints, seeded,
  `deterministic=True`, on a tile dataset (`imgsz` 256) or a full-picture dataset (`imgsz`
  640). Output `<root>/data/Perception_models/<name>/` with `model.json` (family,
  checkpoint, dataset + manifest SHA-256 + split, seed, every argument, versions, code
  version, `best.pt` SHA-256; since 2026-11-30 also `detector_input` with
  `level_offset_db`, copied from the tile manifest, or 0.0 stated when it has none).
  Ultralytics trains on `train` and picks `best.pt` on `val`.
- **Augmentation, explicit** (Ultralytics' defaults [S1] are for photographs): no hue /
  saturation (`hsv_h = hsv_s = 0`), mild brightness (`hsv_v` 0.2), no rotation, shear or
  perspective (they mix range and along-track), `mosaic = mixup = cutmix = copy_paste =
  0` (they paste other tiles and break the range ↔ pixel relation and the nadir
  geometry), `scale = 0` (a pixel is one slant bin), `translate = 0` (a shift pads with
  grey no sonar records). **Flips:** whole-tile `fliplr` / `flipud` 0.5. A left-right flip
  mirrors the nadir with the object, so the shadow stays on the side away from the nadir
  (a mirrored port tile is a consistent starboard tile); an up-down flip reverses the
  along-track order (the boat sailing the other way). Limitation: asymmetric or
  aspect-dependent echoes appear at another aspect, so flips are off (`--no-flips`) for the
  heading-response experiment.
- **Evaluation** on whole pictures of held-out worlds, through the real pipeline (tiling,
  merge, cap), against the full-picture labels (faint = ignore): AP50, AP50:95 (COCO
  101-point), per class, recall per slant-range band and per class and false detections
  per picture at 0.10, latency per picture (CPU; GPU if present). Since 2026-11-30:
  recall per **ground-range** band of the box (`ground_m`; 5–8, 8–14, 14–20 m, the
  envelope's bands [P12 §2]); the §7.1 label rules with the same options, where a
  near-range or sliver box is an ignore region like a faint one and an excluded picture
  is skipped; and `--level-offset-db`, which must equal the model card's value (a
  mismatch, or a non-zero offset with no card, is refused unless `--allow-level-mismatch`;
  `results.json` `level` records both). Choices (merge rule and
  threshold, stride) are made on `val`; `test` is report-only and flagged so.
- **Arms**, each with YOLO11s and YOLO26s: (a) whole strip letterboxed at 640; (b) tiles
  256 / stride 128; (c) tiles 256 / stride 64; on (b): merge `nms` vs `greedy_nmm`; and
  3-channel grey vs single channel. Every result is "on simulated data" (CM-13).
- **Not now:** upscaled tiles (2× to 512), ground-range resampling [R26: features of
  consistent width across range; evaluated on matching, not detection], a calibrator.
