"""The pipeline: preprocess -> detect -> calibrate -> georeference -> record.

``Pipeline.run(img)`` is pure: the same input and configuration give the
same record, byte for byte (no randomness, no wall clock, no global
state). The caller (node or CLI) adds ``source`` and ``provenance``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from .. import __version__
from . import geometry as geo
from .calibration import Calibrator, make_calibrator
from .detectors import Detector, RawDetection, make_detector
from .image import SeabedImageInput
from .preprocess import Preprocessor, make_preprocessor
from .records import INPUT_SCHEMA, RECORD_SCHEMA, float_list, stats
from .uncertainty import UncertaintyParams, covariance_xy

#: Station uid of detection k of an image (``docs/topics.md`` §3), the range
#: after the GCS's former in-process ``1_000_000 + 16·image_id + k``.
UID_BASE = 2_000_000
UID_PER_IMAGE = 16
#: Detections past the 16th of one image take a second, non-overlapping
#: range rather than colliding.
UID_OVERFLOW_BASE = 1_000_000_000
#: At most this many detections per image (owner, 2026-10-23): the overflow
#: range holds k < 1000 per image, so a 1000th detection would collide with
#: the next image's uids. The detector's order decides which are kept (the
#: YOLO adapter: descending score); the cut is counted in the record.
MAX_DETECTIONS = 999


class _Turn(NamedTuple):
    """Per-row turn evidence of one image (decision 6.2)."""

    yaw_rate: np.ndarray
    imu: bool                   # yaw_rate from the IMU, else derived from yaw
    smoothed: np.ndarray
    rstar: np.ndarray
    inner: np.ndarray
    backscan: np.ndarray


class _ImageGeometry(NamedTuple):
    """Per-image arrays every detection of the image reads, computed once."""

    grids: Tuple[np.ndarray, np.ndarray]
    port_cols: np.ndarray
    slant_cols: np.ndarray
    altitude: np.ndarray
    look_port: np.ndarray
    look_stbd: np.ndarray
    row_pitch: float


def on_map(detections, min_confidence: float) -> list:
    """The detections drawn on the GCS map (``/sss_ai/detections``): those
    with ``confidence >= min_confidence`` (``map_min_confidence``, owner
    2026-10-23). The record keeps every detection; uids are unchanged."""
    return [d for d in (detections or []) if d["confidence"] >= float(min_confidence)]


def station_uid(image_id: int, k: int) -> int:
    if k < UID_PER_IMAGE:
        return UID_BASE + UID_PER_IMAGE * int(image_id) + int(k)
    return UID_OVERFLOW_BASE + 1000 * int(image_id) + int(k)


@dataclass(frozen=True)
class PipelineConfig:
    #: Detector-input mapping (decision 6.4): ``fixed_gray`` (default) or the
    #: baseline ``identity`` (the GCS display PNG as is).
    preprocess: str = "fixed_gray"
    #: ``fixed_gray`` parameter file (packaged name or a path).
    detector_input_mapping: str = "fixed_gray_v1"
    #: Decision 6.5: detector-input mask below this slant range [m]; 0 = off.
    near_range_mask_m: float = 0.0
    #: Declared dB offset added to the raw dB before ``fixed_gray`` (simulated data
    #: only, owner 2026-11-30: -2.0; real data 0.0). Stated only when non-zero.
    detector_input_level_offset_db: float = 0.0
    #: Decision 6.2: yaw rate averaged over this many seconds of row time for
    #: the turn flags (Phase 4 M1 used 1 s; an engineering choice, not validated).
    turn_window_s: float = 1.0
    detector: str = "dummy_center"
    detector_args: Dict[str, Any] = field(default_factory=dict)
    calibration: str = "identity"
    uncertainty: UncertaintyParams = field(default_factory=UncertaintyParams)
    footprint_row_step: int = 16
    #: Drawn extent of a point detection on the map [m] (the station's
    #: in-process dummy drew 1.0 m).
    point_extent_m: float = 1.0
    #: Cap on the detections of one image (uid range, ``MAX_DETECTIONS``).
    max_detections: int = MAX_DETECTIONS

    @classmethod
    def from_params(cls, *, preprocess="fixed_gray", detector="dummy_center",
                    calibration="identity", sigma_h_m=0.10, sigma_heading_deg=2.0,
                    sigma_nav_m=1.0, footprint_row_step=16,
                    detector_input_mapping="fixed_gray_v1", near_range_mask_m=0.0,
                    turn_window_s=1.0, detector_args=None,
                    detector_input_level_offset_db=0.0) -> "PipelineConfig":
        return cls(preprocess=str(preprocess), detector=str(detector),
                   detector_args=dict(detector_args or {}),
                   calibration=str(calibration),
                   detector_input_mapping=str(detector_input_mapping),
                   near_range_mask_m=float(near_range_mask_m),
                   detector_input_level_offset_db=float(detector_input_level_offset_db),
                   turn_window_s=float(turn_window_s),
                   uncertainty=UncertaintyParams(
                       sigma_h_m=float(sigma_h_m),
                       sigma_heading_rad=math.radians(float(sigma_heading_deg)),
                       sigma_nav_m=float(sigma_nav_m)),
                   footprint_row_step=int(footprint_row_step))

    def to_json(self) -> dict:
        out = self._json()
        if self.detector_input_level_offset_db != 0.0:   # 0.0: byte-identical to before
            out["detector_input_level_offset_db"] = self.detector_input_level_offset_db
        return out

    def _json(self) -> dict:
        return {"preprocess": self.preprocess,
                "detector_input_mapping": self.detector_input_mapping,
                "near_range_mask_m": self.near_range_mask_m,
                "turn_window_s": self.turn_window_s, "detector": self.detector,
                "detector_args": dict(self.detector_args),
                "calibration": self.calibration,
                "uncertainty": self.uncertainty.to_json(),
                "footprint_row_step": self.footprint_row_step,
                "point_extent_m": self.point_extent_m,
                "max_detections": self.max_detections}


class Pipeline:
    def __init__(self, config: Optional[PipelineConfig] = None, *,
                 preprocessor: Optional[Preprocessor] = None,
                 detector: Optional[Detector] = None,
                 calibrator: Optional[Calibrator] = None) -> None:
        self.config = config or PipelineConfig()
        self.preprocessor = preprocessor or make_preprocessor(
            self.config.preprocess, mapping=self.config.detector_input_mapping,
            near_range_mask_m=self.config.near_range_mask_m,
            **({"level_offset_db": self.config.detector_input_level_offset_db}
               if self.config.detector_input_level_offset_db != 0.0 else {}))
        self.detector = detector or make_detector(self.config.detector,
                                                  **self.config.detector_args)
        self.calibrator = calibrator or make_calibrator(self.config.calibration)

    # ---- public ------------------------------------------------------------------
    def detector_input_info(self) -> dict:
        """What the training images are, for the dataset writer's manifest."""
        info = {"name": self.preprocessor.name, "params": dict(self.preprocessor.params)}
        window = info["params"].get("window_db")
        if window:
            info["log_range_db"] = float(window[1]) - float(window[0])
        return info

    def run(self, img: SeabedImageInput) -> Tuple[Dict[str, Any], Optional[List[dict]]]:
        """(record, detections). ``detections`` is None when the image has
        no pixels (the detector could not run); else a list, maybe empty."""
        record, dets, _inp = self.run_full(img)
        return record, dets

    def run_full(self, img: SeabedImageInput):
        """(record, detections, DetectorInput or None) -- the detector input
        too, for the dataset writer (training images = the detector input)."""
        turn = self._turn(img)
        record = self._base_record(img, turn)
        if img.db is None:
            record["processing"]["detector"]["status"] = "no_pixels"
            return record, None, None
        inp = self.preprocessor.run(img)
        record["summary"]["detector_input"] = {
            "gray": inp.gray is not None,
            "valid_share": (None if inp.valid is None else
                            float(np.count_nonzero(inp.valid)) / inp.valid.size)}
        raw = self.detector.detect(inp)
        stats = getattr(self.detector, "last_stats", None)
        if stats is not None:
            # A detector that reports counters (the YOLO adapter) gets them in
            # the record; the dummy has none, so its records are unchanged.
            record["summary"]["detector_tiles"] = dict(stats)
            if stats.get("ran") is False:
                # No detector input (identity without its PNG): not searched,
                # so unknown -- never "searched, nothing found".
                record["processing"]["detector"]["status"] = "no_detector_input"
                self._add_coverage(record, img)
                return record, None, inp
        capped = max(len(raw) - self.config.max_detections, 0)
        if capped:
            raw = raw[:self.config.max_detections]
        if capped or stats is not None:
            record["processing"]["detector"]["capped"] = capped
        geom = self._image_geometry(img)
        dets = [self._detection(img, geom, d, k, turn) for k, d in enumerate(raw)]
        self._add_coverage(record, img)
        record["detections"] = dets
        return record, dets, inp

    # ---- record parts ------------------------------------------------------------
    def _turn(self, img: SeabedImageInput) -> _Turn:
        """Decision 6.2: turn evidence per row -- flags only, every row kept.
        The yaw rate is the IMU's when any row has one, else derived from yaw."""
        r = img.rows
        imu = r.yaw_rate is not None and bool(np.isfinite(r.yaw_rate).any())
        yaw_rate = r.yaw_rate if imu else geo.derived_yaw_rate(r.t, r.yaw)
        rate_s = geo.smooth_in_time(r.t, yaw_rate, self.config.turn_window_s)
        rstar, inner, back = geo.turn_geometry(r.speed, rate_s, r.range)
        return _Turn(yaw_rate, imu, rate_s, rstar, inner, back)

    def _add_coverage(self, record: Dict[str, Any], img: SeabedImageInput) -> None:
        """``sides``, ``footprint`` and ``summary.one_sided_rows`` (needs pixels)."""
        spans = geo.side_spans(img)
        record["sides"], record["footprint"] = self._coverage(img, spans)
        pp, ps = spans["port"]["present"], spans["starboard"]["present"]
        record["summary"]["one_sided_rows"] = int(np.count_nonzero(pp ^ ps))

    def _base_record(self, img: SeabedImageInput, turn: _Turn) -> Dict[str, Any]:
        """The record without detector output: ``sides``, ``footprint``,
        ``one_sided_rows`` and ``detections`` are None (= no pixels)."""
        r = img.rows
        h = geo.row_altitude(img)
        look_p, look_s = geo.look_azimuths(r.yaw)
        yaw_rate, imu, rate_s, rstar, inner, back = turn
        finite_t = r.t[np.isfinite(r.t)]
        rate_f = np.abs(yaw_rate[np.isfinite(yaw_rate)])
        cfg = self.config
        n_rows = max(r.n, 1)
        return {
            "schema": RECORD_SCHEMA,
            "key": img.key, "stream_id": img.stream_id, "image_id": img.image_id,
            "input": {"schema": INPUT_SCHEMA, "metadata_schema": img.schema,
                      "georef_convention": img.georef.convention,
                      "georef": img.georef.to_json(),
                      "row_geometry": img.row_geometry,
                      "rows": img.shape[0], "cols": img.shape[1],
                      "bin_pitch_m": img.bin_pitch_m},
            "processing": {
                "perception_version": __version__,
                "preprocess": {"name": self.preprocessor.name,
                               "params": dict(self.preprocessor.params)},
                "detector": self._detector_info(),
                "calibration": {"name": self.calibrator.name,
                                "params": dict(self.calibrator.params),
                                "calibrated": bool(self.calibrator.calibrated)},
                "uncertainty": cfg.uncertainty.to_json(),
            },
            "time": {"t_min_s": float(finite_t.min()) if finite_t.size else None,
                     "t_max_s": float(finite_t.max()) if finite_t.size else None,
                     "n_rows": r.n, "clock": "ros_time_of_sonar_profiles"},
            "track": {"t_s": float_list(r.t), "x_m": float_list(r.x),
                      "y_m": float_list(r.y), "heading_rad": float_list(r.yaw),
                      "speed_mps": float_list(r.speed),
                      "altitude_m": float_list(r.altitude),
                      "bottom_m": float_list(r.bottom),
                      "georef_altitude_m": float_list(h),
                      "roll_rad": float_list(r.roll), "pitch_rad": float_list(r.pitch),
                      "yaw_rate_rad_s": float_list(yaw_rate),
                      "yaw_rate_source": "imu" if imu else "derived",
                      "look_port_rad": float_list(look_p),
                      "look_stbd_rad": float_list(look_s),
                      "port_ping_number": (None if r.port_ping_number is None
                                           else [int(v) for v in r.port_ping_number]),
                      "stbd_ping_number": (None if r.stbd_ping_number is None
                                           else [int(v) for v in r.stbd_ping_number]),
                      "yaw_rate_smoothed_rad_s": float_list(rate_s),
                      "turn_radius_m": float_list(rstar),
                      "turn_inner_side": ["port" if v > 0 else "starboard" if v < 0 else None
                                          for v in inner],
                      "backscan_from_m": float_list(back)},
            "sides": None,
            "footprint": None,
            "summary": {"speed_mps": stats(r.speed), "altitude_m": stats(h),
                        "heading_rad": {"start": float(r.yaw[-1]), "end": float(r.yaw[0])},
                        "max_abs_yaw_rate_rad_s": (float(rate_f.max()) if rate_f.size
                                                   else None),
                        "one_sided_rows": None,
                        "display_model_ready": img.display_model_ready,
                        "turn": {"window_s": cfg.turn_window_s,
                                 "criterion": "r* = v/|w| < range: inner-side backscan "
                                              "beyond r* (Cobra et al. 1992 sec. I.A)",
                                 "rows_rstar_lt_range": int(np.count_nonzero(
                                     np.isfinite(back))),
                                 "rows_rstar_lt_half_range": int(np.count_nonzero(
                                     np.isfinite(rstar) & (rstar < r.range / 2.0))),
                                 "share_rstar_lt_range": float(np.count_nonzero(
                                     np.isfinite(back))) / n_rows}},
            "detections": None,
            "provenance": {},
        }

    def _detector_info(self) -> Dict[str, Any]:
        info = {"name": self.detector.name, "version": self.detector.version,
                "dummy": bool(self.detector.is_dummy), "status": "ran"}
        params = getattr(self.detector, "params", None)
        if params is not None:
            # weights + SHA-256, model family, versions, tiling, merge rule
            info["params"] = params
        return info

    def _coverage(self, img: SeabedImageInput, spans) -> Tuple[dict, Optional[dict]]:
        rows_idx = geo.decimated_rows(img.shape[0], self.config.footprint_row_step)
        h = geo.row_altitude(img)
        sides = {}
        far_pts = {}
        for name, is_port in (("port", True), ("starboard", False)):
            sp = spans[name]
            near, far = sp["near"], sp["far"]
            ok = np.isfinite(near)
            if ok.any():
                ground_near = [geo.ground_range(img, near[i], h[i], is_port)
                               for i in np.flatnonzero(ok)]
                ground_far = [geo.ground_range(img, far[i], h[i], is_port)
                              for i in np.flatnonzero(ok)]
                near_pts = geo.edge_points(img, rows_idx, near, is_port)
                far_p = geo.edge_points(img, rows_idx, far, is_port)
                poly = near_pts + far_p[::-1]
                if poly:
                    poly.append(list(poly[0]))
                sides[name] = {
                    "present_rows": int(np.count_nonzero(sp["present"])),
                    "seabed_rows": int(np.count_nonzero(ok)),
                    "slant_range_m": [float(np.nanmin(near)), float(np.nanmax(far))],
                    "ground_range_m": [float(min(ground_near)), float(max(ground_far))],
                    "polygon_xy": poly}
                far_pts[name] = far_p
            else:
                sides[name] = {"present_rows": int(np.count_nonzero(sp["present"])),
                               "seabed_rows": 0, "slant_range_m": None,
                               "ground_range_m": None, "polygon_xy": None}
                far_pts[name] = []
        outline = far_pts["port"] + far_pts["starboard"][::-1]
        if outline:
            outline.append(list(outline[0]))
        footprint = ({"outline_xy": outline, "row_step": self.config.footprint_row_step}
                     if outline else None)
        return sides, footprint

    @staticmethod
    def _row_pitch(img: SeabedImageInput) -> float:
        a = img.rows.along
        if a.size >= 2:
            d = np.abs(np.diff(a))
            d = d[np.isfinite(d)]
            if d.size:
                return float(np.median(d))
        return float(img.bin_pitch_m)

    def _image_geometry(self, img: SeabedImageInput) -> _ImageGeometry:
        port_cols, slant_cols = geo.column_slant(img.shape[1], img.bin_pitch_m)
        look_p, look_s = geo.look_azimuths(img.rows.yaw)
        return _ImageGeometry(geo.world_grids(img), port_cols, slant_cols,
                              geo.row_altitude(img), look_p, look_s, self._row_pitch(img))

    def _detection(self, img: SeabedImageInput, g: _ImageGeometry, d: RawDetection,
                   k: int, turn: _Turn) -> Dict[str, Any]:
        H, W = img.shape
        row = int(min(max(d.center_px[0], 0), H - 1))
        col = int(min(max(d.center_px[1], 0), W - 1))
        r = img.rows
        is_port = bool(g.port_cols[col])
        s = float(g.slant_cols[col])
        h = float(g.altitude[row])
        yaw = float(r.yaw[row])
        look = float(g.look_port[row] if is_port else g.look_stbd[row])
        wx, wy = float(g.grids[0][row, col]), float(g.grids[1][row, col])
        ground = geo.ground_range(img, s, h, is_port)
        conf_raw = float(d.score_raw)
        conf = float(self.calibrator.calibrate(conf_raw, d.logit, d.class_id))
        r0, c0, r1, c1 = (int(v) for v in d.bbox_px)
        row_pitch = g.row_pitch
        # A degenerate box (one pixel) is a point detection: no extent term
        # in the covariance, drawn at point_extent_m. Otherwise the inclusive
        # box spans (c1 - c0 + 1) bins across and (r1 - r0 + 1) rows along
        # (slant pitch across-track: the image is in the slant domain).
        point = r0 == r1 and c0 == c1
        extent_across = 0.0 if point else (abs(c1 - c0) + 1) * img.bin_pitch_m
        extent_along = 0.0 if point else (abs(r1 - r0) + 1) * row_pitch
        cov = covariance_xy(self.config.uncertainty, slant=s, h=h,
                            pitch=img.bin_pitch_m, row_pitch=row_pitch,
                            look_rad=look, heading_rad=yaw,
                            extent_across_m=extent_across,
                            extent_along_m=extent_along)
        return {
            "detection_id": f"{img.key}/{k}",
            "uid": station_uid(img.image_id, k),
            "image_id": img.image_id, "stream_id": img.stream_id,
            "class_name": d.class_name, "class_id": int(d.class_id),
            "confidence": conf, "confidence_raw": conf_raw,
            "calibrated": bool(self.calibrator.calibrated),
            "dummy": bool(self.detector.is_dummy),
            "pixel": [row, col], "bbox_px": [r0, c0, r1, c1],
            "world_xy": [wx, wy], "covariance_xy": cov,
            "extent_m": [self.config.point_extent_m if point else extent_across,
                         self.config.point_extent_m if point else extent_along],
            "t_row_s": float(r.t[row]),
            "side": "port" if is_port else "starboard",
            "slant_range_m": s,
            "ground_range_m": ground,
            "look_azimuth_rad": look,
            "grazing_angle_rad": geo.grazing_angle(s, h),
            "boat_heading_rad": yaw, "boat_speed_mps": float(r.speed[row]),
            "boat_altitude_m": h,
            "boat_roll_rad": _finite_at(r.roll, row),
            "boat_pitch_rad": _finite_at(r.pitch, row),
            # Decision 6.2: a flag, never a rejection. True when the detection
            # lies on the inner side of a turn beyond r* (scanned backwards).
            "turn_radius_m": _finite_at(turn.rstar, row),
            "turn_backscan": bool(np.isfinite(turn.backscan[row])
                                  and turn.inner[row] == (1 if is_port else -1)
                                  and ground > turn.rstar[row]),
        }


def _finite_at(a: Optional[np.ndarray], i: int) -> Optional[float]:
    """``float(a[i])``, or None when ``a`` is absent or ``a[i]`` is not finite."""
    if a is None or not np.isfinite(a[i]):
        return None
    return float(a[i])
