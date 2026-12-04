#!/usr/bin/env python3
"""
Full Autonomous Gate Detection & Navigation Pipeline for 6-Thruster AUV.
Integrates NCNN detection, multiple gate sorting, Distance calculation, 
and a Finite State Machine (FSM) via Pymavlink.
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
from enum import Enum, auto
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np

try:
    import ncnn
except ImportError:
    ncnn = None

try:
    from pymavlink import mavutil
except ImportError:
    mavutil = None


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
    surface_mode: str = "auto"
    surface_fixed_y: float = 140.0
    surface_ema: float = 0.25

    # Temporal tracking
    temporal_enabled: bool = True
    min_hits: int = 2
    track_iou: float = 0.30
    dropout_frames: int = 3
    track_smoothing: float = 0.3

    # Pairing & Autonomy
    min_gate_score: float = 0.0
    max_poles: int = 8
    target_gates: int = 3          # Stop after passing 3 gates
    gate_real_width_m: float = 1.5 # Real world width of the gate in meters
    focal_length_px: float = 600.0 # Calibrate this for your specific camera!

    # Capture
    capture_scale: float = 1.0
    cap_width: int = 640
    cap_height: int = 480
    cap_fps: Optional[int] = None

    # Output
    headless: bool = False
    show_fps: bool = True
    debug_draw: bool = True
    frame_skip: int = 0
    save_path: Optional[str] = None
    codec: str = "mp4v"

    # Telemetry / integration
    telemetry_mode: str = "text"
    log_file: Optional[str] = None
    mavlink_conn: str = "udp:127.0.0.1:14550" # Router to QGC

    # Reliability
    max_consecutive_errors: int = 30
    camera_reconnect_attempts: int = 3

    @property
    def param_file(self) -> str:
        return os.path.join(self.model_dir, "model.ncnn.param")

    @property
    def bin_file(self) -> str:
        return os.path.join(self.model_dir, "model.ncnn.bin")

NUM_CLASSES = 1

# ============================================================================
# SURFACE TRACKER (Unchanged)
# ============================================================================
class SurfaceTracker:
    def __init__(self, mode: str, fixed_y: float, ema: float):
        self.mode = mode
        self.fixed_y = float(fixed_y)
        self.ema = ema
        self.current: Optional[float] = None
        self.search_band = 0.45

    def update(self, gray_frame: np.ndarray, frame_height: int) -> float:
        if self.mode == "off": return float(frame_height)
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
                detected = fallback
            elif detected < max(4, h * 0.02):
                detected = fallback

        if self.current is None:
            self.current = float(detected)
        else:
            self.current = self.ema * detected + (1.0 - self.ema) * self.current
        return self.current

# ============================================================================
# MODEL & POST-PROCESSING 
# ============================================================================
class GateModel:
    def __init__(self, cfg: PipelineConfig):
        if ncnn is None:
            raise SystemExit("ncnn is required.")
        for path, label in ((cfg.param_file, "param"), (cfg.bin_file, "bin")):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Model file not found: {path}")

        self.cfg = cfg
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = cfg.threads

        rc = self.net.load_param(cfg.param_file)
        if rc not in (0, None): raise RuntimeError("Failed param")
        rc = self.net.load_model(cfg.bin_file)
        if rc not in (0, None): raise RuntimeError("Failed bin")

    def infer(self, bgr_frame: np.ndarray) -> np.ndarray:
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
        else:
            model_in = cv2.resize(bgr_frame, (size, size)).astype(np.float32)
            sx = size / w0
            sy = size / h0

        model_in /= 255.0
        model_in = model_in[:, :, ::-1]
        chw = np.ascontiguousarray(model_in.transpose(2, 0, 1))
        mat_in = ncnn.Mat(chw).clone()

        with self.net.create_extractor() as ex:
            ex.input(cfg.input_name, mat_in)
            _, mat_out = ex.extract(cfg.output_name)

        arr = np.array(mat_out)
        if arr.ndim == 3:
            if arr.shape[0] == 5: arr = arr[:, 0, :]
            elif arr.shape[2] == 5: arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] == 5 and arr.shape[1] != 5: arr = arr.T
        
        data = arr.reshape(-1, 5).astype(np.float32)
        if data.size == 0: return data

        if cfg.letterbox:
            data[:, 0] -= pad_x; data[:, 1] -= pad_y; data[:, 0:4] /= scale
        else:
            data[:, 0] /= sx; data[:, 2] /= sx; data[:, 1] /= sy; data[:, 3] /= sy

        return data

def nms(boxes: np.ndarray, conf: float, iou_thr: float) -> np.ndarray:
    if len(boxes) == 0: return np.zeros(0, dtype=np.int64)
    scores = boxes[:, 4]
    keep_mask = scores >= conf
    if not keep_mask.any(): return np.zeros(0, dtype=np.int64)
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

def find_all_gate_pairs(poles: np.ndarray, frame_w: int, min_score: float) -> List[Dict]:
    """Finds all valid gate pairs and sorts them by apparent width (nearest first)."""
    n = len(poles)
    if n < 2: return []

    cx, cy, w, h, conf = poles[:, 0], poles[:, 1], poles[:, 2], poles[:, 3], poles[:, 4]
    gates = []

    for i in range(n):
        for j in range(i + 1, n):
            if min(conf[i], conf[j]) < min_score: continue

            xi1, xi2 = cx[i] - w[i] / 2, cx[i] + w[i] / 2
            xj1, xj2 = cx[j] - w[j] / 2, cx[j] + w[j] / 2
            inter = max(0.0, min(xi2, xj2) - max(xi1, xj1))
            smaller_w = min(w[i], w[j])
            if smaller_w > 0 and inter / smaller_w > 0.5: continue

            dy = abs(cy[i] - cy[j])
            dh = abs(h[i] - h[j])
            d_cx = abs(cx[i] - cx[j])

            if d_cx < w[i] / 2 + w[j] / 2: continue
            if d_cx > frame_w * 0.95: continue

            rel_h = max(h[i], h[j]) / max(frame_w, 1)
            mismatch = (dy / max(frame_w, 1)) * 1.5 + (dh / max(frame_w, 1)) * 1.0
            pair_score = min(conf[i], conf[j]) - mismatch + 0.1 * rel_h

            if pair_score > 0: # Valid pair
                p1, p2 = poles[i], poles[j]
                gates.append({
                    "p1": p1, "p2": p2,
                    "cx": int(round((p1[0] + p2[0]) / 2.0)),
                    "cy": int(round((p1[1] + p2[1]) / 2.0)),
                    "pixel_width": d_cx,
                    "score": float(pair_score)
                })

    # Sort descending by pixel_width (widest = nearest)
    gates.sort(key=lambda x: x["pixel_width"], reverse=True)
    return gates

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
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a[2] * a[3] + b[2] * b[3] - inter + 1e-6
    return inter / union

class TemporalTracker:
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
                if assigned[k]: continue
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

        return np.array([t.box for t in self.tracks if t.hits >= self.min_hits], dtype=np.float32).reshape(-1, 5)

# ============================================================================
# RESULTS & PIPELINE
# ============================================================================
@dataclass
class FrameResult:
    frame_idx: int
    timestamp: float
    detections: np.ndarray
    rejects: np.ndarray
    surface_y: float
    gates: List[Dict] = dataclasses.field(default_factory=list)
    infer_ms: float = 0.0
    fps: float = 0.0
    frame_w: int = 640
    frame_h: int = 480

    @property
    def locked(self) -> bool:
        return len(self.gates) > 0

    @property
    def best_gate(self) -> Optional[Dict]:
        return self.gates[0] if self.locked else None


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

class GatePipeline:
    def __init__(self, model: GateModel, cfg: PipelineConfig):
        self.model = model
        self.cfg = cfg
        self.surface = SurfaceTracker(cfg.surface_mode, cfg.surface_fixed_y, cfg.surface_ema)
        self.tracker = TemporalTracker(cfg.min_hits, cfg.track_iou, cfg.dropout_frames, cfg.track_smoothing)
        self.fps_counter = FpsCounter()
        self.frame_idx = 0

    def process(self, frame: np.ndarray) -> FrameResult:
        self.frame_idx += 1
        t0 = time.perf_counter()
        cfg = self.cfg
        h, w = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        surface_y = self.surface.update(gray, h)

        raw = self.model.infer(frame)
        detections, rejects, gates = np.empty((0, 5), dtype=np.float32), np.empty((0, 5), dtype=np.float32), []

        if len(raw):
            kept = nms(raw, cfg.conf_threshold, cfg.iou_threshold)
            if len(kept):
                boxes = raw[kept]
                cy, h_px = boxes[:, 1], boxes[:, 3]

                refl_mask = cy <= surface_y
                rejects = boxes[refl_mask]
                min_h = cfg.min_box_height * (h / cfg.img_size)
                noise_mask = (~refl_mask) & (h_px < min_h)
                accepts = boxes[(~refl_mask) & (~noise_mask)]

                noise_boxes = boxes[noise_mask]
                if len(noise_boxes): rejects = np.vstack((rejects, noise_boxes)) if len(rejects) else noise_boxes

                candidates = accepts
                if len(candidates) > cfg.max_poles:
                    order = np.argsort(-candidates[:, 4])[:cfg.max_poles]
                    candidates = candidates[order]

                detections = self.tracker.update(candidates) if cfg.temporal_enabled else candidates

                if len(detections) >= 2:
                    gates = find_all_gate_pairs(detections, w, cfg.min_gate_score)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        fps = self.fps_counter.tick()

        return FrameResult(self.frame_idx, time.time(), detections, rejects, surface_y, gates, infer_ms, fps, w, h)


# ============================================================================
# AUTONOMY & MAVLINK FSM
# ============================================================================
class TelemetrySink:
    def send(self, result: FrameResult) -> None: pass
    def close(self) -> None: pass

class FSMState(Enum):
    IDLE = auto()
    SEARCHING = auto()
    ALIGNING = auto()
    APPROACHING = auto()
    PASSING = auto()
    SURFACING = auto()

class SearchState(Enum):
    SCAN_LEFT = auto()
    SCAN_RIGHT = auto()
    MOVE_FORWARD = auto()

class MavlinkAutonomyController(TelemetrySink):
    """
    Combines Pymavlink communication and the Autonomy FSM.
    Commands the 6-thruster layout via RC_CHANNELS_OVERRIDE.
    """
    def __init__(self, cfg: PipelineConfig):
        if mavutil is None: raise SystemExit("pymavlink is required for autonomy.")
        self.cfg = cfg
        logging.info(f"Connecting to MAVLink at {cfg.mavlink_conn}...")
        self.conn = mavutil.mavlink_connection(cfg.mavlink_conn)
        self.conn.wait_heartbeat(timeout=5)
        logging.info("MAVLink heartbeat received!")
        
        self.state = FSMState.SEARCHING
        self.search_substate = SearchState.SCAN_LEFT
        self.gates_passed = 0
        self.state_timer = time.time()
        self.search_timer = time.time()
        
        self.lost_gate_time = 0.0
        
        # PID basics (Tweak these in field)
        self.k_yaw = 400.0
        self.k_depth = 400.0
        
        # Arming and setting mode
        self._set_mode("ALT_HOLD")
        self._arm()

    def _set_mode(self, mode: str):
        mode_id = self.conn.mode_mapping()[mode]
        self.conn.set_mode(mode_id)
        
    def _arm(self):
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
        logging.info("ROV Armed.")

    def _disarm(self):
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 0, 0, 0, 0, 0, 0)
        logging.info("ROV Disarmed.")

    def set_rc(self, forward=0, lateral=0, throttle=0, yaw=0):
        """Map normalized inputs (-1.0 to 1.0) to PWM (1100 to 1900)"""
        def pwm(val): return int(1500 + max(-1.0, min(1.0, val)) * 400)
        # Standard ArduSub Channels: 3=Throttle, 4=Yaw, 5=Forward, 6=Lateral
        self.conn.mav.rc_channels_override_send(
            self.conn.target_system, self.conn.target_component,
            65535, 65535, pwm(throttle), pwm(yaw), pwm(forward), pwm(lateral), 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535
        )

    def transition(self, new_state: FSMState):
        if self.state != new_state:
            logging.info(f"FSM TRANSITION: {self.state.name} -> {new_state.name}")
            self.state = new_state
            self.state_timer = time.time()

    def send(self, result: FrameResult) -> None:
        now = time.time()
        
        # 1. State: IDLE / SURFACING
        if self.state == FSMState.SURFACING:
            self.set_rc(throttle=0.8) # Push up to surface
            if now - self.state_timer > 5.0:
                self.set_rc()
                self._disarm()
                self.state = FSMState.IDLE
            return
            
        if self.state == FSMState.IDLE:
            self.set_rc()
            return

        gate = result.best_gate

        # Handle gate disappearing (Blind Spot or false negative)
        if not gate:
            if self.lost_gate_time == 0: self.lost_gate_time = now
            
            # If we were very close to passing and lost it, assume we are inside the gate and PASS
            if self.state == FSMState.APPROACHING and (now - self.lost_gate_time) < 1.0:
                self.transition(FSMState.PASSING)
            elif (now - self.lost_gate_time) > 1.5 and self.state != FSMState.PASSING:
                self.transition(FSMState.SEARCHING)
        else:
            self.lost_gate_time = 0.0

        # Calculate Distance and Normalizations
        distance = -1
        dx = dy = 0
        if gate:
            distance = (self.cfg.gate_real_width_m * self.cfg.focal_length_px) / max(gate["pixel_width"], 1)
            dx = (gate["cx"] - result.frame_w / 2.0) / (result.frame_w / 2.0)
            dy = (gate["cy"] - result.frame_h / 2.0) / (result.frame_h / 2.0)

        # 2. State: SEARCHING (SSM execution)
        if self.state == FSMState.SEARCHING:
            if gate:
                self.transition(FSMState.ALIGNING)
            else:
                s_elapsed = now - self.search_timer
                if self.search_substate == SearchState.SCAN_LEFT:
                    self.set_rc(yaw=-0.3)
                    if s_elapsed > 3.0:
                        self.search_substate = SearchState.SCAN_RIGHT
                        self.search_timer = now
                elif self.search_substate == SearchState.SCAN_RIGHT:
                    self.set_rc(yaw=0.3)
                    if s_elapsed > 6.0:
                        self.search_substate = SearchState.MOVE_FORWARD
                        self.search_timer = now
                elif self.search_substate == SearchState.MOVE_FORWARD:
                    self.set_rc(forward=0.4)
                    if s_elapsed > 3.0:
                        self.search_substate = SearchState.SCAN_LEFT
                        self.search_timer = now

        # 3. State: ALIGNING
        elif self.state == FSMState.ALIGNING:
            if abs(dx) < 0.15 and abs(dy) < 0.15:
                self.transition(FSMState.APPROACHING)
            else:
                yaw_cmd = np.clip(dx * 0.5, -0.4, 0.4)
                depth_cmd = np.clip(dy * 0.5, -0.4, 0.4)
                self.set_rc(yaw=yaw_cmd, throttle=depth_cmd)

        # 4. State: APPROACHING
        elif self.state == FSMState.APPROACHING:
            # If distance is < 1.0 meter OR width is > 85% of screen, we are entering the gate
            if distance > 0 and (distance < 1.0 or gate["pixel_width"] > result.frame_w * 0.85):
                self.transition(FSMState.PASSING)
            else:
                yaw_cmd = np.clip(dx * 0.4, -0.3, 0.3)
                depth_cmd = np.clip(dy * 0.4, -0.3, 0.3)
                self.set_rc(forward=0.4, yaw=yaw_cmd, throttle=depth_cmd)

        # 5. State: PASSING
        elif self.state == FSMState.PASSING:
            # Blindly push forward for 4 seconds to ensure we clear the center of the gate
            self.set_rc(forward=0.6)
            if now - self.state_timer > 4.0:
                self.gates_passed += 1
                logging.info(f"*** GATE {self.gates_passed}/{self.cfg.target_gates} CLEARED ***")
                if self.gates_passed >= self.cfg.target_gates:
                    self.transition(FSMState.SURFACING)
                else:
                    self.transition(FSMState.SEARCHING)
                    self.search_substate = SearchState.MOVE_FORWARD # Move forward to leave gate area before searching
                    self.search_timer = now

    def close(self) -> None:
        self.set_rc()
        self._disarm()
        self.conn.close()

# ============================================================================
# FRAME SOURCE (Camera / Video)
# ============================================================================
class FrameSource:
    def __init__(self, source: str, cfg: PipelineConfig):
        self.source_str = source
        self.cfg = cfg
        self.cap: Optional[cv2.VideoCapture] = None
        self._open()

    def _open(self) -> None:
        if self.source_str.isdigit() or (self.source_str.startswith("-") and self.source_str[1:].isdigit()):
            cap = cv2.VideoCapture(int(self.source_str), cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.cap_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.cap_height)
            if self.cfg.cap_fps: cap.set(cv2.CAP_PROP_FPS, self.cfg.cap_fps)
        else:
            cap = cv2.VideoCapture(self.source_str)

        if not cap.isOpened(): raise RuntimeError(f"Could not open source: {self.source_str}")
        self.cap = cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self.cap.read()

    def release(self) -> None:
        if self.cap: self.cap.release()

# ============================================================================
# VISUALISATION
# ============================================================================
def draw_hud(frame: np.ndarray, result: FrameResult, fsm: MavlinkAutonomyController, cfg: PipelineConfig) -> None:
    if not cfg.debug_draw: return
    
    h, w = frame.shape[:2]
    # Surface line
    y = int(result.surface_y)
    cv2.line(frame, (0, y), (w, y), (0, 0, 200), 1)

    # Rejects
    for r in result.rejects:
        cx, cy = int(r[0]), int(r[1])
        cv2.line(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (0, 0, 255), 2)
        cv2.line(frame, (cx + 10, cy - 10), (cx - 10, cy + 10), (0, 0, 255), 2)

    # All Detections
    for d in result.detections:
        x1, y1 = int(d[0] - d[2] / 2), int(d[1] - d[3] / 2)
        x2, y2 = int(d[0] + d[2] / 2), int(d[1] + d[3] / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    # FSM State & Gates Passed
    state_txt = f"STATE: {fsm.state.name}"
    if fsm.state == FSMState.SEARCHING: state_txt += f" ({fsm.search_substate.name})"
    cv2.putText(frame, state_txt, (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 2)
    cv2.putText(frame, f"GATES: {fsm.gates_passed}/{cfg.target_gates}", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Best Gate (Target)
    gate = result.best_gate
    if gate:
        p1, p2, cx, cy = gate["p1"], gate["p2"], gate["cx"], gate["cy"]
        dist = (cfg.gate_real_width_m * cfg.focal_length_px) / max(gate["pixel_width"], 1)
        cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
        cv2.putText(frame, f"DIST: {dist:.1f}m", (cx - 40, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Crosshair
    cx, cy = w // 2, h // 2
    cv2.line(frame, (cx - 15, cy), (cx + 15, cy), (120, 120, 120), 1)
    cv2.line(frame, (cx, cy - 15), (cx, cy + 15), (120, 120, 120), 1)

# ============================================================================
# RUN LOOP
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Camera index or URL")
    parser.add_argument("--headless", action="store_true")
    args, unknown = parser.parse_known_args()

    cfg = PipelineConfig(headless=args.headless)
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    
    model = GateModel(cfg)
    pipeline = GatePipeline(model, cfg)
    source = FrameSource(args.source, cfg)
    
    try:
        fsm_sink = MavlinkAutonomyController(cfg)
    except Exception as e:
        logging.error(f"FSM init failed: {e}. Check QGC routing.")
        return

    stop = {"flag": False}
    def _sig(signum, _f): stop["flag"] = True
    signal.signal(signal.SIGINT, _sig)

    try:
        while not stop["flag"]:
            ok, frame = source.read()
            if not ok or frame is None:
                time.sleep(0.1)
                continue

            result = pipeline.process(frame)
            fsm_sink.send(result)

            if not cfg.headless:
                draw_hud(frame, result, fsm_sink, cfg)
                cv2.imshow("Autonomy HUD", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        source.release()
        fsm_sink.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()