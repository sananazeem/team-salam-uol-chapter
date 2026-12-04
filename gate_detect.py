#!/usr/bin/env python3
"""
Gate detection pipeline for an AUV/ROV — Raspberry Pi 5 companion computer.

This merges two near-identical scripts that were in circulation (one had a
V4L2 camera fix + warm-up retry, the other had more explanatory comments)
and fixes several bugs found in both — see CHANGELOG below. Every default
matches the original behaviour, so `python gate_detect.py` on your existing
hardware should look and feel the same, just steadier.

PIPELINE
--------
capture -> (letterbox/stretch resize) -> raw NCNN inference -> threshold +
vectorized NMS -> reflection filter (adaptive water-surface line) -> size
filter -> temporal confirmation (N-frame persistence) -> two-pole pairing
-> telemetry + overlay

CHANGELOG vs the two original scripts
--------------------------------------
Fixes:
  * SurfaceTracker no longer biases its first reading 75% toward the
    fallback constant — it snaps to the first real observation, then
    EMA-smooths from frame 2 onward.
  * VideoWriter now uses source_fps / (frame_skip + 1), so a --frame-skip
    run plays back at correct speed instead of running fast.
  * VideoWriter checks isOpened() and falls back through a codec list
    instead of silently no-op'ing if mp4v isn't available.
  * Model loading checks the file paths exist and checks ncnn's load
    return codes, instead of silently continuing with a half-loaded net.
  * cv2.imshow is only attempted if DISPLAY/WAYLAND_DISPLAY is actually
    set, with a try/except fallback besides. Verified in testing: some
    OpenCV+Qt builds don't raise a catchable Python exception when there's
    no display — they hard-abort the whole process. On a monitor-less Pi
    (the normal case for a submerged vehicle) this previously killed the
    run on the very first frame unless you remembered --headless.
  * A single bad frame no longer kills the whole run: per-frame processing
    is wrapped in try/except with a consecutive-error cap.
  * Camera reads distinguish "just warming up", "file really ended", and
    "camera disappeared mid-mission" (the last one now attempts a handful
    of reconnects instead of exiting).
  * Camera backend is now platform-aware. The original forced CAP_V4L2
    unconditionally — correct and deliberate on the Pi, but V4L2 doesn't
    exist on Windows/macOS, so cap.isOpened() silently fails there and the
    whole script dies in FrameSource before ever loading a frame. Now
    CAP_V4L2 is only forced on Linux; elsewhere OpenCV picks its own
    platform default. Override with --capture-backend if needed.
  * SIGINT/SIGTERM trigger a clean shutdown (flush + close the video
    writer) instead of only Ctrl+C being handled reliably.

Additions:
  * Previously hard-coded constants (MIN_HITS, TRACK_IOU, DROPOUT_FRAMES,
    MIN_GATE_SCORE, MAX_POLES, tracker smoothing, capture resolution...)
    are now CLI flags.
  * Optional --letterbox preprocessing (aspect-preserving resize + pad) as
    an alternative to the original's stretch-to-square resize. OFF by
    default because the original was apparently validated against the
    exported model as-is — flip it on and compare if detection looks off
    on non-square capture resolutions.
  * --telemetry json emits one JSON object per frame (fps, inference time,
    pole count, lock state, and normalized dx/dy in [-1,1] relative to
    frame centre) for a downstream autonomy script to consume without
    regex-scraping text.
  * --config some.json to load a base set of options from a file; CLI
    flags still win.
  * --selftest runs the core algorithms (NMS, pairing, tracker, surface
    detector) against synthetic data with no camera/model/ncnn required —
    a good first thing to run on a freshly-flashed SD card.
  * --test-camera opens the camera/source through the real pipeline's
    FrameSource, reads a batch of frames, and reports negotiated
    resolution/fps, read success rate, measured capture fps, brightness
    sanity, and a frozen-feed check, and saves a snapshot to look at.
    No model required — run it the moment the Pi can see the camera.
    Combine with --selftest for one "am I ready" preflight command.
  * --model-dir / GATE_MODEL_DIR env var instead of a hard-coded path.

NOT INCLUDED (ON PURPOSE): MAVLink integration
------------------------------------------------
No pymavlink import or MAVLink code runs anywhere in this file. Get the
camera (--test-camera) and detection (--selftest, then real footage)
validated on hardware first. When you're ready, see the TelemetrySink
class below — run_pipeline() already calls `sink.send(...)` on every
registered sink each frame, so adding a MAVLink sink later is additive:
implement the ~15-line example in that class's docstring and append an
instance to `sinks` in main(). Nothing else changes.

USAGE
-----
    # Preflight, before touching a pool: algorithms + camera hardware
    python gate_detect.py --selftest
    python gate_detect.py --test-camera                    # camera 0, saves a snapshot
    python gate_detect.py --selftest --test-camera          # both, one command

    # Normal use
    python gate_detect.py                                  # camera 0
    python gate_detect.py --source path/to/video.mp4
    python gate_detect.py --source path/to/image.jpg
    python gate_detect.py --source video.mp4 --headless --save out.mp4
    python gate_detect.py --surface-mode fixed --surface-y 140
    python gate_detect.py --capture-scale 0.5
    python gate_detect.py --headless --telemetry json

Run `python gate_detect.py --help` for the full flag list (grouped).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import ncnn
except ImportError:
    ncnn = None  # handled with a clear error at model-load time


# ============================================================================
# CONFIG
# ============================================================================
@dataclass
class PipelineConfig:
    # Model
    model_dir: str = os.environ.get("GATE_MODEL_DIR", "/home/sanan/best_ncnn_model")
    input_name: str = "in0"
    output_name: str = "out0"
    img_size: int = 512
    threads: int = 4
    letterbox: bool = False

    # Detection thresholds
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    min_box_height: float = 40.0

    # Reflection filter
    surface_mode: str = "auto"          # auto | fixed | off
    surface_fixed_y: float = 140.0
    surface_ema: float = 0.25

    # Temporal tracking
    temporal_enabled: bool = True
    min_hits: int = 2
    track_iou: float = 0.30
    dropout_frames: int = 2
    track_smoothing: float = 0.3        # weight given to the newest detection

    # Pairing
    min_gate_score: float = 0.0
    max_poles: int = 8

    # Capture
    capture_scale: float = 1.0
    cap_width: int = 640
    cap_height: int = 480
    cap_fps: Optional[int] = None
    capture_backend: str = "auto"       # auto | v4l2 | dshow | msmf | any

    # Output
    headless: bool = False
    show_fps: bool = True
    debug_draw: bool = True
    frame_skip: int = 0
    save_path: Optional[str] = None
    codec: str = "mp4v"

    # Telemetry / integration
    telemetry_mode: str = "text"        # text | json | both
    log_file: Optional[str] = None

    # Reliability
    max_consecutive_errors: int = 30
    camera_reconnect_attempts: int = 3

    @property
    def param_file(self) -> str:
        return os.path.join(self.model_dir, "model.ncnn.param")

    @property
    def bin_file(self) -> str:
        return os.path.join(self.model_dir, "model.ncnn.bin")


NUM_CLASSES = 1  # informational only — the decode below hardcodes 5 columns
                  # (4 box coords + this many classes). Retraining with more
                  # classes needs more than bumping this number.


# ============================================================================
# SURFACE TRACKER
# ============================================================================
class SurfaceTracker:
    """Finds the water-surface line each frame and tracks it smoothly.

    The surface shows up as a bright, near-horizontal band in the top part
    of the frame. We take the per-row mean brightness and find the
    steepest downward jump — that's where the bright surface ends and the
    darker water begins — then EMA-smooth it so wave motion doesn't make
    it jitter.

    NOTE ON ORIENTATION: this assumes real gate poles sit BELOW the surface
    line and glare/sky sits ABOVE it. If your camera is mounted such that
    reflections show up below the real object instead, flip the comparison
    in GatePipeline.process() (`cy <= surface_y` -> `cy >= surface_y`).
    """

    def __init__(self, mode: str, fixed_y: float, ema: float):
        self.mode = mode
        self.fixed_y = float(fixed_y)
        self.ema = ema
        self.current: Optional[float] = None  # None until the first real read
        self.search_band = 0.45

    def update(self, gray_frame: np.ndarray, frame_height: int) -> float:
        if self.mode == "off":
            return float(frame_height)
        if self.mode == "fixed":
            self.current = self.fixed_y
            return self.current

        h = frame_height
        band = max(16, int(h * self.search_band))
        row_means = gray_frame[:band].mean(axis=1).astype(np.float32)
        diffs = np.diff(row_means)

        fallback = self.current if self.current is not None else self.fixed_y
        if diffs.size == 0:
            detected = fallback
        else:
            idx = int(np.argmax(-diffs))
            detected = idx + 1
            below = row_means[idx + 1:]
            if below.size and below.mean() > row_means.mean() * 0.95:
                detected = fallback  # not actually darker below -> noise
            elif detected < max(4, h * 0.02):
                detected = fallback  # jump at the top edge -> no surface in view

        if self.current is None:
            self.current = float(detected)          # snap on the first real read
        else:
            self.current = self.ema * detected + (1.0 - self.ema) * self.current
        return self.current


# ============================================================================
# MODEL (raw NCNN — reused across frames)
# ============================================================================
class GateModel:
    """Thin wrapper around ncnn.Net. Loaded once; one Extractor per frame
    (Extractors are not thread-safe, but are cheap to create)."""

    def __init__(self, cfg: PipelineConfig):
        if ncnn is None:
            raise SystemExit(
                "ncnn is required. Install it with:  pip install ncnn\n"
                "(Pi 5 / Ubuntu 24.04 Bookworm: add --break-system-packages)"
            )
        for path, label in ((cfg.param_file, "param"), (cfg.bin_file, "bin")):
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Model {label} file not found: {path}\n"
                    f"Check --model-dir (currently: {cfg.model_dir}) or the "
                    f"GATE_MODEL_DIR environment variable."
                )

        self.cfg = cfg
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = cfg.threads

        # ncnn's python binding historically returns an int status code
        # (0 = ok) from load_param/load_model rather than raising on
        # failure. Some binding versions return None instead, so treat
        # both as success and anything else as a hard failure — better
        # than silently running on a half-loaded network.
        rc = self.net.load_param(cfg.param_file)
        if rc not in (0, None):
            raise RuntimeError(f"ncnn failed to load param file (code {rc}): {cfg.param_file}")
        rc = self.net.load_model(cfg.bin_file)
        if rc not in (0, None):
            raise RuntimeError(f"ncnn failed to load bin file (code {rc}): {cfg.bin_file}")

    def infer(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Run inference on a BGR frame of any size.

        Returns Nx5 float32 [cx, cy, w, h, score] in the *input frame's*
        pixel space, score already sigmoid'd by the model.
        """
        cfg = self.cfg
        size = cfg.img_size
        h0, w0 = bgr_frame.shape[:2]
        pad_x = pad_y = 0.0
        scale = 1.0

        if cfg.letterbox:
            scale = min(size / w0, size / h0)
            new_w = max(1, int(round(w0 * scale)))
            new_h = max(1, int(round(h0 * scale)))
            resized = cv2.resize(bgr_frame, (new_w, new_h)).astype(np.float32)
            canvas = np.full((size, size, 3), 114.0, dtype=np.float32)
            pad_x = (size - new_w) / 2.0
            pad_y = (size - new_h) / 2.0
            x0, y0 = int(round(pad_x)), int(round(pad_y))
            canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
            model_in = canvas
            sx = sy = scale
        elif h0 != size or w0 != size:
            # Plain stretch to size x size. This distorts non-square frames
            # (different x/y scale) — see --letterbox above.
            model_in = cv2.resize(bgr_frame, (size, size)).astype(np.float32)
            sx = size / w0
            sy = size / h0
        else:
            model_in = bgr_frame.astype(np.float32)
            sx = sy = 1.0

        # No normalization layer in the exported graph: feed plain 0..1 floats.
        model_in /= 255.0
        model_in = model_in[:, :, ::-1]  # BGR -> RGB
        chw = np.ascontiguousarray(model_in.transpose(2, 0, 1))
        mat_in = ncnn.Mat(chw).clone()

        with self.net.create_extractor() as ex:
            ex.input(cfg.input_name, mat_in)
            _, mat_out = ex.extract(cfg.output_name)

        arr = np.array(mat_out)
        if arr.ndim == 3:
            if arr.shape[0] == 5:
                arr = arr[:, 0, :]
            elif arr.shape[2] == 5:
                arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] == 5 and arr.shape[1] != 5:
            arr = arr.T
        if arr.size % 5 != 0:
            raise RuntimeError(
                f"Unexpected model output size {arr.size} (shape {arr.shape}); "
                f"expected a multiple of 5 (cx,cy,w,h,score)."
            )
        data = arr.reshape(-1, 5).astype(np.float32)
        if data.size == 0:
            return data

        if cfg.letterbox:
            data[:, 0] -= pad_x
            data[:, 1] -= pad_y
            data[:, 0:4] /= scale
        elif sx != 1.0 or sy != 1.0:
            data[:, 0] /= sx
            data[:, 2] /= sx
            data[:, 1] /= sy
            data[:, 3] /= sy

        return data


# ============================================================================
# POST-PROCESSING
# ============================================================================
def nms(boxes: np.ndarray, conf: float, iou_thr: float) -> np.ndarray:
    """Vectorized greedy NMS. boxes: (N,5) [cx,cy,w,h,score] -> kept indices."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)

    scores = boxes[:, 4]
    keep_mask = scores >= conf
    if not keep_mask.any():
        return np.zeros(0, dtype=np.int64)

    selected = boxes[keep_mask]
    idx = np.argsort(-selected[:, 4])

    x1 = selected[:, 0] - selected[:, 2] / 2.0
    y1 = selected[:, 1] - selected[:, 3] / 2.0
    x2 = selected[:, 0] + selected[:, 2] / 2.0
    y2 = selected[:, 1] + selected[:, 3] / 2.0
    areas = selected[:, 2] * selected[:, 3]

    kept = []
    orig_idx = np.flatnonzero(keep_mask)
    while idx.size:
        i = idx[0]
        kept.append(int(orig_idx[i]))
        xx1 = np.maximum(x1[i], x1[idx[1:]])
        yy1 = np.maximum(y1[i], y1[idx[1:]])
        xx2 = np.minimum(x2[i], x2[idx[1:]])
        yy2 = np.minimum(y2[i], y2[idx[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        union = areas[i] + areas[idx[1:]] - inter
        iou = inter / np.maximum(union, 1e-6)
        idx = idx[1:][iou <= iou_thr]

    return np.asarray(kept, dtype=np.int64)


def find_gate_pair(poles: np.ndarray, frame_w: int, min_score: float):
    """Pair the two poles of a gate. poles: (N,5) [cx,cy,w,h,score].
    Returns (pole1, pole2, center_x, center_y, score) or None."""
    n = len(poles)
    if n < 2:
        return None

    cx, cy, w, h, conf = poles[:, 0], poles[:, 1], poles[:, 2], poles[:, 3], poles[:, 4]

    best = None
    best_score = -np.inf

    for i in range(n):
        for j in range(i + 1, n):
            if min(conf[i], conf[j]) < min_score:
                continue

            xi1, xi2 = cx[i] - w[i] / 2, cx[i] + w[i] / 2
            xj1, xj2 = cx[j] - w[j] / 2, cx[j] + w[j] / 2
            inter = max(0.0, min(xi2, xj2) - max(xi1, xj1))
            smaller_w = min(w[i], w[j])
            if smaller_w > 0 and inter / smaller_w > 0.5:
                continue  # same-pole overlap, not two different poles

            dy = abs(cy[i] - cy[j])
            dh = abs(h[i] - h[j])
            d_cx = abs(cx[i] - cx[j])

            if d_cx < w[i] / 2 + w[j] / 2:
                continue
            if d_cx > frame_w * 0.95:
                continue

            rel_h = max(h[i], h[j]) / max(frame_w, 1)
            mismatch = (dy / max(frame_w, 1)) * 1.5 + (dh / max(frame_w, 1)) * 1.0
            pair_score = min(conf[i], conf[j]) - mismatch + 0.1 * rel_h

            if pair_score > best_score:
                best_score = pair_score
                best = (i, j)

    if best is None:
        return None

    i, j = best
    p1, p2 = poles[i], poles[j]
    cx_best = int(round((p1[0] + p2[0]) / 2.0))
    cy_best = int(round((p1[1] + p2[1]) / 2.0))
    return p1, p2, cx_best, cy_best, float(best_score)


# ============================================================================
# TEMPORAL TRACKER
# ============================================================================
class Track:
    __slots__ = ("box", "hits", "misses")

    def __init__(self, box: np.ndarray):
        self.box = box.astype(np.float32)
        self.hits = 1
        self.misses = 0


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * \
        max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a[2] * a[3] + b[2] * b[3] - inter + 1e-6
    return inter / union


class TemporalTracker:
    """Confirms poles across frames. Reflections flicker; real poles persist."""

    def __init__(self, min_hits: int, iou_thr: float, dropout: int, smoothing: float = 0.3):
        self.min_hits = min_hits
        self.iou_thr = iou_thr
        self.dropout = dropout
        self.smoothing = smoothing
        self.tracks: List[Track] = []

    def update(self, detections: np.ndarray) -> np.ndarray:
        dets = detections.astype(np.float32)
        assigned = [False] * len(dets)

        for track in self.tracks:
            best_i, best_iou = -1, self.iou_thr
            for k, d in enumerate(dets):
                if assigned[k]:
                    continue
                iou = box_iou(track.box, d)
                if iou > best_iou:
                    best_iou, best_i = iou, k
            if best_i >= 0:
                assigned[best_i] = True
                a = self.smoothing
                track.box[:4] = track.box[:4] * (1 - a) + dets[best_i][:4] * a
                track.box[4] = max(track.box[4], dets[best_i][4])
                track.hits += 1
                track.misses = 0

        for k, d in enumerate(dets):
            if not assigned[k]:
                self.tracks.append(Track(d))

        surviving = self.tracks
        self.tracks = []
        for t in surviving:
            t.misses += 1
            if t.misses <= self.dropout + 1:
                self.tracks.append(t)

        confirmed = np.array([t.box for t in self.tracks if t.hits >= self.min_hits],
                              dtype=np.float32).reshape(-1, 5)
        return confirmed


# ============================================================================
# RESULT / TELEMETRY
# ============================================================================
@dataclass
class FrameResult:
    frame_idx: int
    timestamp: float
    detections: np.ndarray
    rejects: np.ndarray
    surface_y: float
    pole1: Optional[np.ndarray] = None
    pole2: Optional[np.ndarray] = None
    center_x: Optional[int] = None
    center_y: Optional[int] = None
    pair_score: Optional[float] = None
    infer_ms: float = 0.0
    fps: float = 0.0

    @property
    def locked(self) -> bool:
        return self.center_x is not None

    def to_telemetry_dict(self, frame_w: int, frame_h: int) -> dict:
        d = {
            "frame": self.frame_idx,
            "t": round(self.timestamp, 3),
            "fps": round(self.fps, 1),
            "infer_ms": round(self.infer_ms, 1),
            "n_poles": int(len(self.detections)),
            "locked": self.locked,
            "surface_y": round(self.surface_y, 1),
        }
        if self.locked:
            d["cx"] = self.center_x
            d["cy"] = self.center_y
            d["dx_norm"] = round((self.center_x - frame_w / 2) / max(frame_w / 2, 1e-6), 4)
            d["dy_norm"] = round((self.center_y - frame_h / 2) / max(frame_h / 2, 1e-6), 4)
            d["score"] = round(float(self.pair_score), 3)
        return d


def _json_safe(obj):
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return str(obj)


def emit_telemetry(result: FrameResult, frame_w: int, frame_h: int, cfg: PipelineConfig) -> None:
    if cfg.telemetry_mode in ("text", "both"):
        if result.locked:
            print(f"[NAV LOCK] X={result.center_x} Y={result.center_y} "
                  f"score={result.pair_score:.2f} fps={result.fps:.1f} "
                  f"infer={result.infer_ms:.1f}ms")
        else:
            n = len(result.detections)
            if n == 0:
                print(f"[NAV SEARCH] No poles. fps={result.fps:.1f} infer={result.infer_ms:.1f}ms")
            else:
                print(f"[NAV SEARCH] {n} pole(s), no pair. "
                      f"fps={result.fps:.1f} infer={result.infer_ms:.1f}ms")
    if cfg.telemetry_mode in ("json", "both"):
        print(json.dumps(result.to_telemetry_dict(frame_w, frame_h), default=_json_safe))


class TelemetrySink:
    """Extension point for anything that wants a copy of each frame's result
    — MAVLink, a websocket, a CSV logger, whatever comes later.

    Nothing implements this yet on purpose: MAVLink is intentionally left
    OUT until the camera and detection are validated on real hardware (run
    --test-camera and --selftest first). No pymavlink import happens
    anywhere in this file right now.

    When you're ready to add it, run_pipeline() already calls
    `sink.send(result, frame_w, frame_h)` on every registered sink each
    frame and `sink.close()` once at shutdown — so wiring MAVLink in later
    is additive, not a redesign:

        class MavlinkSink(TelemetrySink):
            '''Publishes GATE_LOCK/GATE_DX/GATE_DY as NAMED_VALUE_FLOAT.
            Only ever *publishes* — never arms, commands, or steers.'''

            def __init__(self, connection_str: str, rate_hz: float = 5.0):
                from pymavlink import mavutil          # pip install pymavlink
                self.conn = mavutil.mavlink_connection(connection_str)
                self.min_interval = 1.0 / max(rate_hz, 0.1)
                self._last_sent = 0.0

            def send(self, result: "FrameResult", frame_w: int, frame_h: int) -> None:
                now = time.time()
                if now - self._last_sent < self.min_interval:
                    return
                self._last_sent = now
                boot_ms = int(now * 1000) & 0xFFFFFFFF
                dx = dy = 0.0
                if result.locked:
                    dx = (result.center_x - frame_w / 2) / max(frame_w / 2, 1e-6)
                    dy = (result.center_y - frame_h / 2) / max(frame_h / 2, 1e-6)
                for name, value in (("GATE_LOCK", 1.0 if result.locked else 0.0),
                                     ("GATE_DX", dx), ("GATE_DY", dy)):
                    self.conn.mav.named_value_float_send(boot_ms, name.encode("ascii"), float(value))

            def close(self) -> None:
                self.conn.close()

        # then in main(), after cfg is built:
        #   sinks.append(MavlinkSink("udp:127.0.0.1:14550"))

    FrameResult.to_telemetry_dict() already has everything a sink would
    need (locked state, normalized dx/dy, score, fps) — see emit_telemetry()
    below for the equivalent stdout/JSON version of the same data.
    """

    def send(self, result: "FrameResult", frame_w: int, frame_h: int) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ============================================================================
# VISUALISATION
# ============================================================================
def draw_detections(frame: np.ndarray, detections: np.ndarray, rejects: np.ndarray,
                     surface_y: float, fps: float, show_fps: bool, debug_draw: bool) -> None:
    w = frame.shape[1]

    if show_fps:
        cv2.putText(frame, f"FPS: {fps:5.1f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    if debug_draw:
        y = int(surface_y)
        cv2.line(frame, (0, y), (w, y), (0, 0, 200), 1)
        cv2.putText(frame, "SURFACE", (6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
        for r in rejects:
            cx, cy = int(r[0]), int(r[1])
            cv2.line(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (0, 0, 255), 2)
            cv2.line(frame, (cx + 10, cy - 10), (cx - 10, cy + 10), (0, 0, 255), 2)

    for d in detections:
        x1, y1 = int(d[0] - d[2] / 2), int(d[1] - d[3] / 2)
        x2, y2 = int(d[0] + d[2] / 2), int(d[1] + d[3] / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(frame, f"{d[4]:.2f}", (x1, max(y1 - 4, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def draw_gate(frame: np.ndarray, p1, p2, cx: int, cy: int, score: float) -> None:
    cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 0), 2)
    cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
    cv2.circle(frame, (cx, cy), 12, (255, 255, 255), 1)
    cv2.putText(frame, f"TARGET ({cx}, {cy}) s={score:.2f}", (max(cx - 90, 0), cy - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)


def draw_center_crosshair(frame: np.ndarray, size: int = 14) -> None:
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    color = (120, 120, 120)
    cv2.line(frame, (cx - size, cy), (cx + size, cy), color, 1)
    cv2.line(frame, (cx, cy - size), (cx, cy + size), color, 1)


def render_frame(frame: np.ndarray, result: FrameResult, cfg: PipelineConfig,
                  camera_status: str) -> None:
    draw_detections(frame, result.detections, result.rejects, result.surface_y,
                     result.fps, cfg.show_fps, cfg.debug_draw)
    if cfg.debug_draw:
        draw_center_crosshair(frame)
        color = (0, 255, 0) if camera_status == "OK" else (0, 165, 255)
        cv2.putText(frame, f"CAM: {camera_status}", (max(frame.shape[1] - 190, 10), 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if result.locked:
        draw_gate(frame, result.pole1, result.pole2, result.center_x, result.center_y,
                  result.pair_score)


def _gui_probably_available() -> bool:
    """Best-effort, side-effect-free check for a usable display, so we never
    even ATTEMPT cv2.imshow() when there's clearly nothing to draw to.

    This matters more than it sounds: on some OpenCV/Qt builds, calling
    imshow() with no display doesn't raise a catchable Python exception at
    all — it hard-aborts the whole process (verified: a Qt "xcb" platform
    plugin failure calls abort(), which no try/except can catch). A quick
    DISPLAY/WAYLAND_DISPLAY check avoids ever hitting that path. On a
    monitor-less Pi doing a real dive, both are normally unset anyway.
    """
    if os.name == "nt":
        return True  # Windows normally has a desktop session
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


_GUI_AVAILABLE = _gui_probably_available()


def _safe_imshow(window: str, frame: np.ndarray) -> bool:
    global _GUI_AVAILABLE
    if not _GUI_AVAILABLE:
        return False
    try:
        cv2.imshow(window, frame)
        return True
    except (cv2.error, AttributeError):
        logging.warning(
            "GUI display unavailable (headless OpenCV build) — continuing "
            "headless. Pass --headless to skip this check next time."
        )
        _GUI_AVAILABLE = False
        return False


# ============================================================================
# FPS COUNTER
# ============================================================================
class FpsCounter:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.ema = 0.0
        self.last = time.perf_counter()
        self.history = deque(maxlen=15)

    def tick(self) -> float:
        now = time.perf_counter()
        dt = max(now - self.last, 1e-4)
        self.last = now
        fps = 1.0 / dt
        self.ema = self.ema * (1 - self.alpha) + fps * self.alpha if self.ema else fps
        self.history.append(fps)
        return self.ema

    def avg(self) -> float:
        return float(np.mean(self.history)) if self.history else 0.0


# ============================================================================
# PIPELINE
# ============================================================================
class GatePipeline:
    def __init__(self, model: GateModel, cfg: PipelineConfig):
        self.model = model
        self.cfg = cfg
        self.surface = SurfaceTracker(cfg.surface_mode, cfg.surface_fixed_y, cfg.surface_ema)
        self.tracker = TemporalTracker(cfg.min_hits, cfg.track_iou, cfg.dropout_frames,
                                        cfg.track_smoothing)
        self.fps_counter = FpsCounter()
        self.frame_idx = 0

    def reset_temporal_state(self, min_hits: int = 1) -> None:
        """Single-image mode: a lone detection shouldn't need N-frame persistence."""
        self.tracker = TemporalTracker(min_hits, self.cfg.track_iou, self.cfg.dropout_frames,
                                        self.cfg.track_smoothing)

    def process(self, frame: np.ndarray) -> FrameResult:
        self.frame_idx += 1
        t0 = time.perf_counter()
        cfg = self.cfg

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        surface_y = self.surface.update(gray, frame.shape[0])

        raw = self.model.infer(frame)
        detections = np.empty((0, 5), dtype=np.float32)
        rejects = np.empty((0, 5), dtype=np.float32)
        p1 = p2 = center_x = center_y = pair_score = None

        if len(raw):
            kept = nms(raw, cfg.conf_threshold, cfg.iou_threshold)
            if len(kept):
                boxes = raw[kept]
                cy = boxes[:, 1]
                h_px = boxes[:, 3]

                # centre above the surface line -> treated as a reflection
                refl_mask = cy <= surface_y
                rejects = boxes[refl_mask]

                min_h = cfg.min_box_height * (frame.shape[0] / cfg.img_size)
                noise_mask = (~refl_mask) & (h_px < min_h)
                accepts = boxes[(~refl_mask) & (~noise_mask)]

                noise_boxes = boxes[noise_mask]
                if len(noise_boxes):
                    rejects = np.vstack((rejects, noise_boxes)) if len(rejects) else noise_boxes

                candidates = accepts
                if len(candidates) > cfg.max_poles:
                    order = np.argsort(-candidates[:, 4])[:cfg.max_poles]
                    candidates = candidates[order]

                if cfg.temporal_enabled and len(candidates):
                    detections = self.tracker.update(candidates)
                else:
                    detections = candidates

                if len(detections) >= 2:
                    pair = find_gate_pair(detections, frame.shape[1], cfg.min_gate_score)
                    if pair is not None:
                        p1, p2, center_x, center_y, pair_score = pair

        infer_ms = (time.perf_counter() - t0) * 1000.0
        fps = self.fps_counter.tick()

        return FrameResult(frame_idx=self.frame_idx, timestamp=time.time(),
                            detections=detections, rejects=rejects, surface_y=surface_y,
                            pole1=p1, pole2=p2, center_x=center_x, center_y=center_y,
                            pair_score=pair_score, infer_ms=infer_ms, fps=fps)


# ============================================================================
# FRAME SOURCE (camera / video / image, unified)
# ============================================================================
_BACKEND_MAP = {
    "v4l2": getattr(cv2, "CAP_V4L2", None),
    "dshow": getattr(cv2, "CAP_DSHOW", None),
    "msmf": getattr(cv2, "CAP_MSMF", None),
    "any": getattr(cv2, "CAP_ANY", 0),
}


class FrameSource:
    KIND_CAMERA, KIND_VIDEO, KIND_IMAGE = "camera", "video", "image"

    def __init__(self, source: str, cfg: PipelineConfig, forced_kind: str = "auto"):
        self.source_str = source
        self.cfg = cfg
        self.kind = self._detect_kind(source, forced_kind)
        self.cap: Optional[cv2.VideoCapture] = None
        self._single_frame: Optional[np.ndarray] = None
        self._single_served = False
        self._open()

    @staticmethod
    def _detect_kind(source: str, forced: str) -> str:
        if forced != "auto":
            return forced
        if source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            return FrameSource.KIND_IMAGE
        if source.isdigit() or (source.startswith("-") and source[1:].isdigit()):
            return FrameSource.KIND_CAMERA
        return FrameSource.KIND_VIDEO

    def _is_index(self) -> bool:
        s = self.source_str
        return s.isdigit() or (s.startswith("-") and s[1:].isdigit())

    def _resolve_backend(self) -> Optional[int]:
        """CAP_V4L2 is Linux-only — forcing it unconditionally (as the
        original script did) opens the camera fine on a Pi but silently
        fails cap.isOpened() on Windows/macOS, since that backend doesn't
        exist there. Only force it on Linux (where it's a deliberate,
        tested fix for Pi driver quirks); elsewhere let OpenCV pick its own
        platform default (DSHOW/MSMF on Windows, AVFoundation on macOS)
        unless --capture-backend says otherwise.
        """
        choice = self.cfg.capture_backend
        if choice == "auto":
            if sys.platform.startswith("linux"):
                return _BACKEND_MAP.get("v4l2")
            return None  # None -> cv2.VideoCapture(idx) with no explicit backend
        return _BACKEND_MAP.get(choice)

    def _open(self) -> None:
        if self.kind == FrameSource.KIND_IMAGE:
            frame = cv2.imread(self.source_str)
            if frame is None:
                raise RuntimeError(f"Could not read image: {self.source_str}")
            self._single_frame = frame
            return

        if self._is_index():
            idx = int(self.source_str)
            backend = self._resolve_backend()
            cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.cap_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.cap_height)
            if self.cfg.cap_fps:
                cap.set(cv2.CAP_PROP_FPS, self.cfg.cap_fps)
        else:
            cap = cv2.VideoCapture(self.source_str)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open source: {self.source_str}")
        self.cap = cap

    def reopen(self) -> bool:
        if self.cap is not None:
            self.cap.release()
        try:
            self._open()
            return True
        except RuntimeError:
            return False

    @property
    def retry_on_failure(self) -> bool:
        return self.kind == FrameSource.KIND_CAMERA

    @property
    def fps(self) -> float:
        if self.cap is not None:
            f = self.cap.get(cv2.CAP_PROP_FPS)
            if f and f > 0:
                return f
        return 30.0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.kind == FrameSource.KIND_IMAGE:
            if self._single_served:
                return False, None
            self._single_served = True
            return True, self._single_frame.copy()
        ok, frame = self.cap.read()
        return ok, (frame if ok else None)

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


# ============================================================================
# VIDEO WRITER
# ============================================================================
def _open_writer(cfg: PipelineConfig, source: FrameSource, frame: np.ndarray):
    skip = max(cfg.frame_skip, 0)
    effective_fps = source.fps / (skip + 1)
    tried = [cfg.codec] + [c for c in ("mp4v", "avc1", "XVID", "MJPG") if c != cfg.codec]
    for codec in tried:
        writer = cv2.VideoWriter(cfg.save_path, cv2.VideoWriter_fourcc(*codec),
                                  effective_fps, (frame.shape[1], frame.shape[0]))
        if writer.isOpened():
            if codec != cfg.codec:
                logging.warning("Codec %s unavailable, falling back to %s", cfg.codec, codec)
            return writer
        writer.release()
    logging.error("Could not open a video writer for %s; output will not be saved.", cfg.save_path)
    return None


# ============================================================================
# RUN LOOP
# ============================================================================
def run_pipeline(pipeline: GatePipeline, source: FrameSource, cfg: PipelineConfig,
                  sinks: Optional[List["TelemetrySink"]] = None) -> None:
    if source.kind == FrameSource.KIND_IMAGE:
        pipeline.reset_temporal_state(min_hits=1)

    sinks = sinks or []  # empty today — see TelemetrySink for how to add MAVLink etc. later
    writer = None
    stop = {"flag": False}

    def _handle_signal(signum, _frame):
        logging.info("Signal %s received, shutting down...", signum)
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle_signal)
    try:
        signal.signal(signal.SIGTERM, _handle_signal)
    except (ValueError, AttributeError):
        pass

    frame_idx = 0
    empty_reads = 0
    reconnects_used = 0
    ever_read = False
    consecutive_errors = 0
    skip = max(cfg.frame_skip, 0)
    camera_status = "OK"

    try:
        while not stop["flag"]:
            ok, frame = source.read()

            if not ok:
                if source.kind == FrameSource.KIND_IMAGE:
                    break
                if not source.retry_on_failure:
                    logging.info("End of source reached.")
                    break

                empty_reads += 1
                camera_status = "WARMING UP" if empty_reads <= 20 else "RECONNECTING"
                if empty_reads <= 20:
                    time.sleep(0.1)
                    continue
                if ever_read and reconnects_used < cfg.camera_reconnect_attempts:
                    reconnects_used += 1
                    logging.warning("[NAV CAMERA LOST] reconnect attempt %d/%d",
                                     reconnects_used, cfg.camera_reconnect_attempts)
                    if source.reopen():
                        empty_reads = 0
                        camera_status = "OK"
                        logging.info("[NAV CAMERA RECOVERED]")
                        continue
                    time.sleep(0.5)
                    continue
                logging.error("Camera/stream produced no frames; stopping.")
                break

            empty_reads = 0
            ever_read = True
            camera_status = "OK"
            frame_idx += 1
            if skip and (frame_idx - 1) % (skip + 1) != 0:
                continue

            if cfg.capture_scale != 1.0:
                frame = cv2.resize(
                    frame,
                    (max(1, int(round(frame.shape[1] * cfg.capture_scale))),
                     max(1, int(round(frame.shape[0] * cfg.capture_scale)))))

            try:
                result = pipeline.process(frame)
            except Exception:
                consecutive_errors += 1
                logging.exception("Frame %d failed (%d/%d consecutive errors)",
                                   frame_idx, consecutive_errors, cfg.max_consecutive_errors)
                if consecutive_errors >= cfg.max_consecutive_errors:
                    logging.error("Too many consecutive frame errors; stopping.")
                    break
                continue
            consecutive_errors = 0

            try:
                render_frame(frame, result, cfg, camera_status)
                emit_telemetry(result, frame.shape[1], frame.shape[0], cfg)
            except Exception:
                logging.exception("Frame %d: render/telemetry failed (continuing)", frame_idx)

            for sink in sinks:
                try:
                    sink.send(result, frame.shape[1], frame.shape[0])
                except Exception:
                    logging.exception("Telemetry sink %s failed (continuing)", type(sink).__name__)

            if source.kind == FrameSource.KIND_IMAGE:
                if cfg.save_path:
                    if not cv2.imwrite(cfg.save_path, frame):
                        logging.error("Failed to write output image to %s", cfg.save_path)
                if not cfg.headless:
                    if _safe_imshow("Gate Detection Pipeline", frame):
                        cv2.waitKey(0)
                logging.info("Single-frame inference: %.1f ms (~%.1f FPS ceiling)",
                             result.infer_ms, 1000.0 / max(result.infer_ms, 1e-3))
                break

            if writer is None and cfg.save_path:
                writer = _open_writer(cfg, source, frame)
            if writer is not None:
                writer.write(frame)
            if not cfg.headless:
                if _safe_imshow("Gate Detection Pipeline", frame):
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
    finally:
        source.release()
        if writer is not None:
            writer.release()
        for sink in sinks:
            try:
                sink.close()
            except Exception:
                pass
        if not cfg.headless:
            try:
                cv2.destroyAllWindows()
            except (cv2.error, AttributeError):
                pass
        if source.kind != FrameSource.KIND_IMAGE:
            logging.info("Average FPS: %.1f", pipeline.fps_counter.avg())


# ============================================================================
# SELF-TEST (no camera / model / ncnn required)
# ============================================================================
def _selftest() -> int:
    failures = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    print("[SELFTEST] NMS")
    boxes = np.array([[100, 100, 20, 40, 0.9],
                       [102, 101, 20, 40, 0.85],
                       [300, 100, 20, 40, 0.8]], dtype=np.float32)
    kept = nms(boxes, conf=0.5, iou_thr=0.45)
    check("near-duplicate suppressed (2 boxes remain)", len(kept) == 2)
    check("highest-confidence duplicate kept", 0 in kept)

    print("[SELFTEST] SurfaceTracker")
    st = SurfaceTracker(mode="auto", fixed_y=140, ema=0.25)
    gray = np.zeros((480, 640), dtype=np.uint8)
    gray[:60, :] = 220
    gray[60:, :] = 40
    y1 = st.update(gray, 480)
    check(f"first reading snaps to the real jump (got {y1:.0f})", 50 <= y1 <= 70)
    y2 = st.update(gray, 480)
    check("second reading is stable", abs(y2 - y1) < 2)

    print("[SELFTEST] reflection rejection")
    above_y, below_y = 30, 300
    check("point above the surface would be rejected", above_y <= y1)
    check("point below the surface would be accepted", below_y > y1)

    print("[SELFTEST] gate pairing")
    poles = np.array([[150, 300, 20, 200, 0.9],
                       [490, 305, 22, 195, 0.88]], dtype=np.float32)
    pair = find_gate_pair(poles, frame_w=640, min_score=0.0)
    check("pairs two well-separated poles", pair is not None)
    if pair is not None:
        _, _, cx, _, _ = pair
        check(f"gate centre roughly frame-centred (got {cx})", 280 <= cx <= 360)

    same_pole = np.array([[150, 300, 20, 200, 0.9],
                           [155, 300, 20, 200, 0.85]], dtype=np.float32)
    check("does not pair two boxes on the same pole",
          find_gate_pair(same_pole, frame_w=640, min_score=0.0) is None)

    print("[SELFTEST] temporal tracker requires min_hits")
    tr = TemporalTracker(min_hits=2, iou_thr=0.3, dropout=2)
    det = np.array([[100, 100, 20, 40, 0.9]], dtype=np.float32)
    out1 = tr.update(det)
    check("not confirmed after 1 hit", len(out1) == 0)
    out2 = tr.update(det)
    check("confirmed after 2 hits", len(out2) == 1)

    print("[SELFTEST] config")
    check("PipelineConfig builds with defaults", PipelineConfig().conf_threshold == 0.25)

    print()
    if failures:
        print(f"[SELFTEST] {len(failures)} check(s) FAILED: {failures}")
        return 1
    print("[SELFTEST] all checks passed.")
    return 0


# ============================================================================
# CAMERA TEST (pure hardware/driver check — no model, no ncnn needed)
# ============================================================================
def _test_camera(cfg: PipelineConfig, source_str: str, forced_kind: str,
                  num_frames: int, snapshot_path: Optional[str]) -> int:
    """Opens the camera through the exact same FrameSource path the real
    pipeline uses, reads a batch of frames, and reports whether it's
    actually usable — resolution/fps actually negotiated (drivers often
    ignore the request), read success rate, measured capture fps, basic
    frame-content sanity, and an optional saved snapshot so you can
    visually check focus/fogging/color on the actual housing. Needs no
    NCNN model at all: run this the moment the Pi can see the camera,
    before you've even exported/copied a model onto it.
    """
    failures: list = []
    warned: list = []

    def report(level: str, msg: str) -> None:
        print(f"  [{level}] {msg}")
        if level == "FAIL":
            failures.append(msg)
        elif level == "WARN":
            warned.append(msg)

    print(f"[CAMERA TEST] opening source '{source_str}'...")
    try:
        source = FrameSource(source_str, cfg, forced_kind=forced_kind)
    except RuntimeError as e:
        report("FAIL", f"could not open source: {e}")
        print("\n[CAMERA TEST] camera did not pass — see message(s) above.")
        return 1
    report("PASS", f"source opened (kind={source.kind})")

    if source.cap is not None:
        actual_w = int(source.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(source.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = source.cap.get(cv2.CAP_PROP_FPS)
        req_fps = f" @ {cfg.cap_fps}fps" if cfg.cap_fps else " @ driver default fps"
        backend_name = None
        try:
            backend_name = source.cap.getBackendName()
        except Exception:
            pass
        print(f"  requested capture: {cfg.cap_width}x{cfg.cap_height}{req_fps}"
              f"{f' via {backend_name}' if backend_name else ''}")
        print(f"  negotiated capture: {actual_w}x{actual_h} @ {actual_fps:.1f}fps")
        if source.kind == FrameSource.KIND_CAMERA and (actual_w, actual_h) != (cfg.cap_width, cfg.cap_height):
            report("WARN", "driver did not honor the requested resolution — common and "
                            "not necessarily a problem, but use the negotiated size above "
                            "for --cap-width/--cap-height if you want them to match")

    print(f"[CAMERA TEST] reading {num_frames} frames...")
    ok_count = 0
    read_times = []
    diff_frames = []
    brightness = []
    last_frame = None

    for _ in range(num_frames):
        t0 = time.perf_counter()
        ok, frame = source.read()
        read_times.append(time.perf_counter() - t0)
        if not ok or frame is None:
            continue
        ok_count += 1
        last_frame = frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness.append(float(gray.mean()))
        if len(diff_frames) < 10:  # cap the cost of the frozen-feed check below
            diff_frames.append(gray)

    source.release()

    success_rate = ok_count / num_frames if num_frames else 0.0
    if ok_count == 0:
        report("FAIL", "0 frames read — camera opened but never delivered a frame")
        print("\n[CAMERA TEST] camera did not pass — see message(s) above.")
        return 1
    elif success_rate < 0.9:
        report("WARN", f"{ok_count}/{num_frames} reads succeeded ({success_rate * 100:.0f}%) "
                        f"— check the USB cable/power, or try a lower --cap-width/--cap-height")
    else:
        report("PASS", f"{ok_count}/{num_frames} reads succeeded ({success_rate * 100:.0f}%)")

    good_times = [t for t in read_times if t > 0]
    if good_times:
        measured_fps = 1.0 / (sum(good_times) / len(good_times))
        report("PASS", f"measured capture rate: ~{measured_fps:.1f} fps")

    if brightness:
        avg_b = sum(brightness) / len(brightness)
        if avg_b < 5:
            report("WARN", f"average brightness is very low ({avg_b:.1f}/255) — lens cap "
                            f"on, no light, or the housing/seal blocking the view?")
        elif avg_b > 250:
            report("WARN", f"average brightness is very high ({avg_b:.1f}/255) — possibly "
                            f"overexposed or pointed straight at a light source")
        else:
            report("PASS", f"average brightness looks reasonable ({avg_b:.1f}/255)")

    if len(diff_frames) >= 2:
        # Fraction of pixels that changed by more than a noise-level amount,
        # not the whole-frame mean — a small moving object (a fish, a gate
        # pole sliding past, water shimmer) against a mostly static
        # background barely moves the mean but clearly moves this fraction.
        # A truly frozen/cached feed sits at ~0% no matter what's in frame.
        changed_frac = [float((np.abs(diff_frames[i].astype(np.int16) -
                                       diff_frames[i - 1].astype(np.int16)) > 10).mean())
                        for i in range(1, len(diff_frames))]
        if max(changed_frac) < 0.001:
            report("WARN", "frames are effectively pixel-identical frame to frame — likely "
                            "a frozen/cached feed, not just a still scene. Wave a hand in "
                            "front of the lens and re-run to confirm.")
        else:
            report("PASS", "frames are actually changing frame to frame (not frozen)")

    if snapshot_path and last_frame is not None:
        if cv2.imwrite(snapshot_path, last_frame):
            print(f"[CAMERA TEST] snapshot saved to {snapshot_path} — pull it off the "
                  f"Pi and check focus/fogging/color for real")
        else:
            report("WARN", f"could not write snapshot to {snapshot_path}")

    print()
    if failures:
        print(f"[CAMERA TEST] {len(failures)} check(s) FAILED.")
        return 1
    if warned:
        print(f"[CAMERA TEST] passed with {len(warned)} warning(s) — see above.")
        return 0
    print("[CAMERA TEST] all checks passed — camera looks ready.")
    return 0


# ============================================================================
# CLI
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    d = PipelineConfig()
    p = argparse.ArgumentParser(description="NCNN gate detection for AUV/ROV (Pi 5 optimised).")

    p.add_argument("--config", help="JSON file of default option overrides (CLI flags still win)")

    g = p.add_argument_group("diagnostics (run these before a real mission)")
    g.add_argument("--selftest", action="store_true",
                    help="run built-in algorithm sanity checks (no camera/model needed) and exit")
    g.add_argument("--test-camera", action="store_true",
                    help="open the camera/source, read frames, report diagnostics, and exit "
                         "(no model needed). Combine with --selftest to run both.")
    g.add_argument("--test-camera-frames", type=int, default=60,
                    help="how many frames to sample for --test-camera (default: %(default)s)")
    g.add_argument("--snapshot-out", default="camera_test_snapshot.jpg",
                    help="where --test-camera saves a sample frame (default: %(default)s)")
    g.add_argument("--no-snapshot", action="store_true",
                    help="don't save a snapshot during --test-camera")

    g = p.add_argument_group("source")
    g.add_argument("--source", default="0", help="camera index, video/image path, or stream URL")
    g.add_argument("--source-kind", choices=["auto", "camera", "video", "image"], default="auto")
    g.add_argument("--cap-width", type=int, default=d.cap_width)
    g.add_argument("--cap-height", type=int, default=d.cap_height)
    g.add_argument("--cap-fps", type=int, default=d.cap_fps)
    g.add_argument("--capture-scale", type=float, default=d.capture_scale)
    g.add_argument("--capture-backend", choices=["auto", "v4l2", "dshow", "msmf", "any"],
                    default=d.capture_backend,
                    help="camera backend. auto = V4L2 on Linux (Pi), OpenCV's own default "
                         "elsewhere (default: %(default)s)")
    g.add_argument("--frame-skip", type=int, default=d.frame_skip)

    g = p.add_argument_group("model")
    g.add_argument("--model-dir", default=d.model_dir)
    g.add_argument("--threads", type=int, default=d.threads)
    g.add_argument("--letterbox", action="store_true", default=d.letterbox)

    g = p.add_argument_group("detection thresholds")
    g.add_argument("--conf", type=float, dest="conf_threshold", default=d.conf_threshold)
    g.add_argument("--iou", type=float, dest="iou_threshold", default=d.iou_threshold)
    g.add_argument("--min-height", type=float, dest="min_box_height", default=d.min_box_height)

    g = p.add_argument_group("reflection filter")
    g.add_argument("--surface-mode", choices=["auto", "fixed", "off"], default=d.surface_mode)
    g.add_argument("--surface-y", type=float, dest="surface_fixed_y", default=d.surface_fixed_y)
    g.add_argument("--surface-ema", type=float, default=d.surface_ema)

    g = p.add_argument_group("temporal tracking / pairing")
    g.add_argument("--no-temporal", dest="temporal_enabled", action="store_false", default=d.temporal_enabled)
    g.add_argument("--min-hits", type=int, default=d.min_hits)
    g.add_argument("--track-iou", type=float, default=d.track_iou)
    g.add_argument("--dropout-frames", type=int, default=d.dropout_frames)
    g.add_argument("--track-smoothing", type=float, default=d.track_smoothing)
    g.add_argument("--min-gate-score", type=float, default=d.min_gate_score)
    g.add_argument("--max-poles", type=int, default=d.max_poles)

    g = p.add_argument_group("output")
    g.add_argument("--headless", action="store_true", default=d.headless)
    g.add_argument("--no-fps", dest="show_fps", action="store_false", default=d.show_fps)
    g.add_argument("--no-debug", dest="debug_draw", action="store_false", default=d.debug_draw)
    g.add_argument("--save", dest="save_path", default=d.save_path)
    g.add_argument("--codec", default=d.codec)

    g = p.add_argument_group("telemetry / integration")
    g.add_argument("--telemetry", dest="telemetry_mode", choices=["text", "json", "both"], default=d.telemetry_mode,
                    help="--telemetry json is the format a future MAVLink bridge (or any other "
                         "consumer) should read from — see TelemetrySink in the source.")
    g.add_argument("--log-file", default=d.log_file)

    g = p.add_argument_group("reliability")
    g.add_argument("--max-consecutive-errors", type=int, default=d.max_consecutive_errors)
    g.add_argument("--camera-reconnect-attempts", type=int, default=d.camera_reconnect_attempts)

    return p


def _setup_logging(log_file: Optional[str]) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                         datefmt="%H:%M:%S", handlers=handlers, force=True)


def main() -> None:
    parser = build_arg_parser()
    pre_args, _ = parser.parse_known_args()
    cfg_fields = {f.name for f in dataclasses.fields(PipelineConfig)}

    # Diagnostic modes need neither the config-file layer nor the NCNN model
    # — they're meant to run standalone on a freshly-flashed SD card. Both
    # can be combined in one call (--selftest --test-camera) as a single
    # "am I ready" preflight; the run fails if either check fails.
    if pre_args.selftest or pre_args.test_camera:
        exit_code = 0
        if pre_args.selftest:
            exit_code = max(exit_code, _selftest())
        if pre_args.test_camera:
            diag_cfg = PipelineConfig(**{k: v for k, v in vars(pre_args).items() if k in cfg_fields})
            snapshot = None if pre_args.no_snapshot else pre_args.snapshot_out
            exit_code = max(exit_code, _test_camera(
                diag_cfg, pre_args.source, pre_args.source_kind,
                pre_args.test_camera_frames, snapshot))
        sys.exit(exit_code)

    if pre_args.config:
        with open(pre_args.config) as f:
            file_cfg = json.load(f)
        unknown = set(file_cfg) - cfg_fields
        if unknown:
            print(f"[WARN] --config has unrecognized keys, ignoring: {sorted(unknown)}", file=sys.stderr)
            file_cfg = {k: v for k, v in file_cfg.items() if k in cfg_fields}
        parser.set_defaults(**file_cfg)

    args = parser.parse_args()
    cfg = PipelineConfig(**{k: v for k, v in vars(args).items() if k in cfg_fields})

    _setup_logging(cfg.log_file)
    logging.info("Loading model from %s (threads=%d, surface=%s, letterbox=%s)",
                 cfg.model_dir, cfg.threads, cfg.surface_mode, cfg.letterbox)

    model = GateModel(cfg)
    pipeline = GatePipeline(model, cfg)
    source = FrameSource(args.source, cfg, forced_kind=args.source_kind)

    # Nothing registered yet — see TelemetrySink above for how to add a
    # MAVLink (or other) sink once the camera + detection are validated.
    sinks: List[TelemetrySink] = []

    logging.info("Source: %s (%s)", args.source, source.kind)
    run_pipeline(pipeline, source, cfg, sinks=sinks)


if __name__ == "__main__":
    main()