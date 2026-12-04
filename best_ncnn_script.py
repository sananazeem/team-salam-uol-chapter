#!/usr/bin/env python3
"""
Gate detection pipeline for the AUV / ROV — optimized for Raspberry Pi 5 (4GB).

WHY THIS IS FASTER THAN THE OLD VERSION
---------------------------------------
1. Raw NCNN inference. The old script called the ultralytics wrapper, which adds
   letterboxing + its own Python NMS on top of NCNN. This script drives
   ncnn.Net directly and reuses one Extractor per frame.

2. Zero per-frame Python loops in the hot path. The exported FP16 model already
   decodes anchors in-graph and outputs one matrix of
   [cx, cy, w, h, score] for 5376 anchors, with the score sigmoid'd in-graph
   (confirmed from model.ncnn.param tail: ... Sigmoid -> Concat -> out0).
   "Decode" is just a numpy threshold + a vectorized greedy NMS.

3. Adaptive reflection rejection. Instead of a hard-coded pixel line, we find
   the water surface every frame from the brightness profile (the surface is a
   bright horizon line) and EMA-smooth it so it tracks waves without jitter.
   Boxes whose centre is above the surface line are rejected.

4. Temporal flicker rejection. Real poles persist frame-to-frame; reflections
   pop in and out. A tiny IoU tracker requires a pole to be seen MIN_HITS
   frames before it is trusted.

5. FPS overlay + telemetry. EMA frame rate is shown on screen; the gate centre
   is printed for piping to Pymavlink / autonomy logic.

USAGE
-----
    # Live camera (default, camera index 0)
    python best_ncnn_script.py

    # Video / image file
    python best_ncnn_script.py --source path/to/video.mp4
    python best_ncnn_script.py --source path/to/image.jpg

    # Headless (no window) + save annotated output
    python best_ncnn_script.py --source path/to/video.mp4 --headless --save out.mp4

    # Fixed surface line instead of adaptive (old behaviour)
    python best_ncnn_script.py --surface-mode fixed --surface-y 140

    # Lower camera/video resolution for more FPS (model still runs at 512x512)
    python best_ncnn_script.py --capture-scale 0.5
"""

import argparse
import os
import time
from collections import deque

import cv2
import numpy as np

try:
    import ncnn
except ImportError:
    raise SystemExit(
        "ncnn is required. Install it with:  pip install ncnn\n"
        "(Pi 5 users: pip install ncnn --break-system-packages if on Ubuntu 24.04 Bookworm)"
    )

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_DIR = r"D:\downloads\best_ncnn_model"
PARAM_FILE = os.path.join(MODEL_DIR, "model.ncnn.param")
BIN_FILE = os.path.join(MODEL_DIR, "model.ncnn.bin")
INPUT_NAME = "in0"
OUTPUT_NAME = "out0"

IMG_SIZE = 512            # Model input is fixed at 512x512 (hard reshapes in the graph)
NUM_CLASSES = 1           # metadata.yaml: names = {0: "Gates"}; output cols = 4 + NUM_CLASSES
THREADS = 4               # Pi 5 = 4x Cortex-A76

CONF_THRESHOLD = 0.25     # Minimum detection confidence
IOU_THRESHOLD = 0.45      # NMS dedup of duplicate boxes on the same pole
MIN_BOX_HEIGHT = 40       # Drop tiny distant artifacts (pixels at 512x512 reference scale)

# Reflection filter
SURFACE_MODE = "auto"     # "auto" | "fixed" | "off"
SURFACE_FIXED_Y = 140     # Used when SURFACE_MODE == "fixed"
SURFACE_EMA = 0.25        # Smoothing of the auto-detected surface line (0..1)

# Temporal flicker rejection
TEMPORAL_ENABLED = True
MIN_HITS = 2              # Frames a pole must persist before acceptance
TRACK_IOU = 0.30          # Match threshold against previous frame
DROPOUT_FRAMES = 2        # Frames a track may miss before being forgotten

# Pairing / target
MIN_GATE_SCORE = 0.0      # Lower pole confidence must be >= this for a valid gate
MAX_POLES = 8             # Cap candidates fed into pairing (keeps pairing cheap)
CAPTURE_SCALE = 1.0       # Downscale camera/video frames (model stays 512x512)

# Runtime defaults (overridable via CLI)
DEFAULT_SOURCE = r"D:\downloads\Gate detection.v1i.yolov8\test\images\GOPR0797_MP4-274_jpg.rf.f5ba796ee0ad7c200b91de2e4d4089bf.jpg"      # camera index; or path to video/image
HEADLESS = False
SAVE_PATH = None
SHOW_FPS = True
DEBUG_DRAW = True
FRAME_SKIP = 0            # Process every (FRAME_SKIP+1)-th frame (0 = all)


# ============================================================================
# SURFACE TRACKER
# ============================================================================
class SurfaceTracker:
    """Finds the water surface line each frame and tracks it smoothly.

    The water surface is a bright, near-horizontal horizon (sky reflection).
    We take the per-row mean brightness and pick the row where it drops most
    steeply — that is where the bright surface ends and the darker water starts.
    The line is EMA-smoothed so small wave motions don't make it jitter.
    """

    def __init__(self, mode: str, fixed_y: int, ema: float):
        self.mode = mode
        self.fixed_y = float(fixed_y)
        self.ema = ema
        self.current = float(fixed_y)   # start at the fixed value, adapt from there
        self.search_band = 0.45         # surface should be in the top 45% of the frame

    def update(self, gray_frame: np.ndarray, frame_height: int) -> float:
        if self.mode == "off":
            return float(frame_height)          # never reject anything
        if self.mode == "fixed":
            self.current = self.fixed_y
            return self.current

        h = frame_height
        band = max(16, int(h * self.search_band))
        row_means = gray_frame[:band].mean(axis=1).astype(np.float32)

        # Steepest downward jump = transition from bright surface to darker water.
        diffs = np.diff(row_means)
        idx = int(np.argmax(-diffs))            # most negative diff
        detected = idx + 1                       # row right after the jump

        # Guard 1: if the region below the jump is not actually darker than the
        # band average, this was noise (e.g. fully underwater frame, bright floor).
        # Keep the previous line instead of chasing it.
        below = row_means[idx + 1:]
        if below.size and below.mean() > row_means.mean() * 0.95:
            detected = self.current
        # Guard 2: surface line essentially at the top edge -> no surface in view.
        elif detected < max(4, h * 0.02):
            detected = self.current

        self.current = self.ema * detected + (1.0 - self.ema) * self.current
        return self.current


# ============================================================================
# MODEL (raw NCNN — reused across frames)
# ============================================================================
class GateModel:
    """Thin wrapper around ncnn.Net. The network is loaded once and one
    Extractor is created per inference (Extractors are not thread-safe)."""

    def __init__(self, param_path: str, bin_path: str, threads: int = THREADS):
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = threads
        self.net.load_param(param_path)
        self.net.load_model(bin_path)

    def infer(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Run inference on a BGR frame (any size).

        Returns Nx5 float32 array [cx, cy, w, h, score] in the frame's pixel
        space, score already sigmoid'd by the model.
        """
        # Scale any size to the model's fixed 512x512 input. Note this distorts
        # rectangular frames (different x/y scale), so we remember sx/sy and
        # invert them on the output.
        if bgr_frame.shape[0] != IMG_SIZE or bgr_frame.shape[1] != IMG_SIZE:
            rgb_512 = cv2.resize(bgr_frame, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
            sx = IMG_SIZE / bgr_frame.shape[1]   # width  scale to model
            sy = IMG_SIZE / bgr_frame.shape[0]   # height scale to model
        else:
            rgb_512 = bgr_frame.astype(np.float32)
            sx = sy = 1.0

        # The exported graph has NO input normalization layer, so feed 0..1
        # floats (matches the bundled model_ncnn.py test, which feeds rand()).
        rgb_512 /= 255.0
        rgb_512 = rgb_512[:, :, ::-1]                       # BGR -> RGB
        chw = np.ascontiguousarray(rgb_512.transpose(2, 0, 1))  # HWC -> CHW
        mat_in = ncnn.Mat(chw).clone()                       # owned copy

        with self.net.create_extractor() as ex:
            ex.input(INPUT_NAME, mat_in)
            _, mat_out = ex.extract(OUTPUT_NAME)

        # out0: 5376 x 5 = [cx, cy, w, h, score] in 512-input space.
        # ncnn returns the Mat as (c, h, w) = (5, 1, 5376); older/newer
        # bindings may vary, so normalise the layout generically.
        arr = np.array(mat_out)
        if arr.ndim == 3:
            if arr.shape[0] == 5:
                arr = arr[:, 0, :]          # (5, 1, N)
            elif arr.shape[2] == 5:
                arr = arr[0]                # (1, N, 5)
        if arr.ndim == 2 and arr.shape[0] == 5 and arr.shape[1] != 5:
            arr = arr.T                     # (5, N) -> (N, 5)
        data = arr.reshape(-1, 5).astype(np.float32)
        if data.size == 0:
            return data

        # Map boxes back to original frame space.
        if sx != 1.0 or sy != 1.0:
            data[:, 0] /= sx      # cx
            data[:, 2] /= sx      # w
            data[:, 1] /= sy      # cy
            data[:, 3] /= sy      # h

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
    while idx.size:
        i = idx[0]
        kept.append(int(np.flatnonzero(keep_mask)[i]))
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
    """Pair the two poles of a gate.

    poles: (N,5) [cx,cy,w,h,score] (already filtered/tracked).
    Returns (pole1, pole2, center_x, center_y, score) or None.

    Strategy (cheap once candidates are capped at MAX_POLES): score every pair
    by how "gate-like" it is:
      - similar y-centres (poles of one gate share the bottom),
      - similar heights (both poles reach up the same amount),
      - far enough apart to be different poles, but not wider than the frame,
      - higher confidence preferred.
    """
    n = len(poles)
    if n < 2:
        return None

    cx = poles[:, 0]
    cy = poles[:, 1]
    w = poles[:, 2]
    h = poles[:, 3]
    conf = poles[:, 4]

    best = None
    best_score = -np.inf

    for i in range(n):
        for j in range(i + 1, n):
            if min(conf[i], conf[j]) < min_score:
                continue

            # Same-pole overlap guard: two boxes covering the same pole
            # (should already have been merged by NMS, but be safe).
            xi1 = cx[i] - w[i] / 2
            xi2 = cx[i] + w[i] / 2
            xj1 = cx[j] - w[j] / 2
            xj2 = cx[j] + w[j] / 2
            inter = max(0.0, min(xi2, xj2) - max(xi1, xj1))
            smaller_w = min(w[i], w[j])
            if smaller_w > 0 and inter / smaller_w > 0.5:
                continue

            dy = abs(cy[i] - cy[j])
            dh = abs(h[i] - h[j])
            d_cx = abs(cx[i] - cx[j])

            # Gate gap must be sane: not two boxes on the same pole,
            # not larger than the whole frame.
            if d_cx < w[i] / 2 + w[j] / 2:
                continue
            if d_cx > frame_w * 0.95:
                continue

            # score = confidence - mismatch penalties (relative sizes so far
            # poles count equally)
            rel_h = max(h[i], h[j]) / max(frame_w, 1)
            mismatch = (dy / max(frame_w, 1)) * 1.5 + (dh / max(frame_w, 1)) * 1.0
            pair_score = min(conf[i], conf[j]) - mismatch + 0.1 * rel_h

            if pair_score > best_score:
                best_score = pair_score
                best = (int(i), int(j))

    if best is None:
        return None

    i, j = best
    p1 = poles[i]
    p2 = poles[j]
    cx_best = int(round((p1[0] + p2[0]) / 2.0))
    cy_best = int(round((p1[1] + p2[1]) / 2.0))
    return p1, p2, cx_best, cy_best, best_score


# ============================================================================
# TEMPORAL TRACKER
# ============================================================================
class Track:
    __slots__ = ("box", "hits", "misses")

    def __init__(self, box: np.ndarray):
        self.box = box.astype(np.float32)   # [cx, cy, w, h, score]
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

    def __init__(self, min_hits: int, iou_thr: float, dropout: int):
        self.min_hits = min_hits
        self.iou_thr = iou_thr
        self.dropout = dropout
        self.tracks: list[Track] = []

    def update(self, detections: np.ndarray) -> np.ndarray:
        """Match new detections to existing tracks; return confirmed boxes."""
        dets = detections.astype(np.float32)

        # 1) match each detection to the best overlapping track
        assigned = [False] * len(dets)
        for track in self.tracks:
            best_i = -1
            best_iou = self.iou_thr
            for k, d in enumerate(dets):
                if assigned[k]:
                    continue
                iou = box_iou(track.box, d)
                if iou > best_iou:
                    best_iou = iou
                    best_i = k
            if best_i >= 0:
                assigned[best_i] = True
                track.box[:4] = track.box[:4] * 0.7 + dets[best_i][:4] * 0.3  # smooth
                track.box[4] = max(track.box[4], dets[best_i][4])
                track.hits += 1
                track.misses = 0

        # 2) new tracks for unmatched detections
        for k, d in enumerate(dets):
            if not assigned[k]:
                self.tracks.append(Track(d))

        # 3) age out missing tracks
        surviving = list(self.tracks)
        self.tracks = []
        for t in surviving:
            t.misses += 1                       # increment every frame
            if t.misses <= self.dropout + 1:
                self.tracks.append(t)

        # 4) confirmed = tracks seen MIN_HITS frames or more
        confirmed = np.array([t.box for t in self.tracks if t.hits >= self.min_hits],
                             dtype=np.float32).reshape(-1, 5)
        return confirmed


# ============================================================================
# VISUALISATION
# ============================================================================
def draw_detections(frame: np.ndarray,
                    detections: np.ndarray,
                    rejects: np.ndarray,
                    surface_y: float,
                    fps: float,
                    show_fps: bool,
                    debug_draw: bool) -> None:
    """Draw boxes, rejected reflections, surface line and FPS in place."""
    w = frame.shape[1]

    if show_fps:
        cv2.putText(frame, f"FPS: {fps:5.1f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    if debug_draw:
        y = int(surface_y)
        cv2.line(frame, (0, y), (w, y), (0, 0, 200), 1)
        cv2.putText(frame, "SURFACE", (6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
        # rejected reflections: red X
        for r in rejects:
            cx, cy = int(r[0]), int(r[1])
            cv2.line(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (0, 0, 255), 2)
            cv2.line(frame, (cx + 10, cy - 10), (cx - 10, cy + 10), (0, 0, 255), 2)

    # accepted poles: yellow box + confidence
    for d in detections:
        x1 = int(d[0] - d[2] / 2)
        y1 = int(d[1] - d[3] / 2)
        x2 = int(d[0] + d[2] / 2)
        y2 = int(d[1] + d[3] / 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(frame, f"{d[4]:.2f}", (x1, max(y1 - 4, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def draw_gate(frame: np.ndarray, p1, p2, cx: int, cy: int, score: float) -> None:
    cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 0), 2)
    cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
    cv2.circle(frame, (cx, cy), 12, (255, 255, 255), 1)
    cv2.putText(frame, f"TARGET ({cx}, {cy})", (cx - 60, cy - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)


# ============================================================================
# PIPELINE
# ============================================================================
class FpsCounter:
    """Exponential moving average FPS."""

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


def process_image(model: GateModel, frame: np.ndarray,
                  surface: SurfaceTracker, tracker: TemporalTracker) -> tuple:
    """Run the full pipeline on one frame.

    Returns (detections, rejects, p1, p2, center_x, center_y, pair_score) —
    gate fields are None when no pair found.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    surface_y = surface.update(gray, frame.shape[0])

    raw = model.infer(frame)                     # Nx5 in frame coords
    if len(raw) == 0:
        return (np.empty((0, 5)), np.empty((0, 5)),
                None, None, None, None, None)

    kept = nms(raw, CONF_THRESHOLD, IOU_THRESHOLD)
    if len(kept) == 0:
        return (np.empty((0, 5)), np.empty((0, 5)),
                None, None, None, None, None)

    boxes = raw[kept]
    cy = boxes[:, 1]
    h_px = boxes[:, 3]

    # reflection rejection: box CENTRE above the surface line -> reflection
    refl_mask = cy <= surface_y
    rejects = boxes[refl_mask]

    # size rejection: too tiny -> noise (threshold scales with frame height)
    min_h = MIN_BOX_HEIGHT * (frame.shape[0] / IMG_SIZE)
    noise_mask = (~refl_mask) & (h_px < min_h)
    accepts = boxes[(~refl_mask) & (~noise_mask)]

    noise_boxes = boxes[noise_mask]
    if len(noise_boxes):
        rejects = np.vstack((rejects, noise_boxes)) if len(rejects) else noise_boxes

    candidates = accepts
    if len(candidates) > MAX_POLES:
        order = np.argsort(-candidates[:, 4])[:MAX_POLES]
        candidates = candidates[order]

    # temporal confirmation kills flickering reflections
    if TEMPORAL_ENABLED and len(candidates):
        detections = tracker.update(candidates)
    else:
        detections = candidates

    p1 = p2 = center_x = center_y = pair_score = None
    if len(detections) >= 2:
        pair = find_gate_pair(detections, frame.shape[1], MIN_GATE_SCORE)
        if pair is not None:
            p1, p2, center_x, center_y, pair_score = pair

    return detections, rejects, p1, p2, center_x, center_y, pair_score


def open_source(source: str) -> "cv2.VideoCapture":
    """Return an opened VideoCapture for a camera index or file path."""
    if source.isdigit() or (source.startswith("-") and source[1:].isdigit()):
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    return cap


def run_stream(model: GateModel, source: str, args) -> None:
    cap = open_source(source)

    surface = SurfaceTracker(SURFACE_MODE, SURFACE_FIXED_Y, SURFACE_EMA)
    tracker = TemporalTracker(MIN_HITS, TRACK_IOU, DROPOUT_FRAMES)

    writer = None
    fps = FpsCounter()
    frame_idx = 0
    skip = int(args.frame_skip or 0)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if skip and (frame_idx - 1) % (skip + 1) != 0:
                continue

            # optional downscale (works for cameras AND files, unlike cap.set)
            if CAPTURE_SCALE != 1.0:
                frame = cv2.resize(
                    frame,
                    (int(round(frame.shape[1] * CAPTURE_SCALE)),
                     int(round(frame.shape[0] * CAPTURE_SCALE)))
                )

            if writer is None and args.save:
                src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         src_fps, (frame.shape[1], frame.shape[0]))

            t0 = time.perf_counter()
            det, rej, p1, p2, cx, cy, score = process_image(model, frame, surface, tracker)
            infer_ms = (time.perf_counter() - t0) * 1000
            fps.tick()

            draw_detections(frame, det, rej, surface.current, fps.ema,
                            SHOW_FPS, DEBUG_DRAW)
            if p1 is not None:
                draw_gate(frame, p1, p2, cx, cy, score)
                print(f"[NAV LOCK] X={cx} Y={cy} score={score:.2f} "
                      f"fps={fps.ema:.1f} infer={infer_ms:.1f}ms")
            else:
                n_poles = len(det)
                if n_poles == 0:
                    print(f"[NAV SEARCH] No poles. fps={fps.ema:.1f} infer={infer_ms:.1f}ms")
                else:
                    print(f"[NAV SEARCH] {n_poles} pole(s), "
                          f"no pair. fps={fps.ema:.1f} infer={infer_ms:.1f}ms")

            if writer is not None:
                writer.write(frame)
            if not HEADLESS:
                cv2.imshow("Gate Detection Pipeline", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not HEADLESS:
            cv2.destroyAllWindows()

    print(f"[STATS] avg FPS: {fps.avg():.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FP16-NCNN gate detection for AUV/ROV (Pi 5 optimised).")
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="camera index or path to video/image (default: %(default)s)")
    parser.add_argument("--save", default=SAVE_PATH,
                        help="path to save annotated video/image output")
    parser.add_argument("--headless", action="store_true", default=HEADLESS,
                        help="run without a display window")
    parser.add_argument("--surface-mode", choices=["auto", "fixed", "off"],
                        default=SURFACE_MODE)
    parser.add_argument("--surface-y", type=int, default=SURFACE_FIXED_Y,
                        help="fixed surface line Y (used with --surface-mode fixed)")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    parser.add_argument("--min-height", type=int, default=MIN_BOX_HEIGHT)
    parser.add_argument("--capture-scale", type=float, default=CAPTURE_SCALE)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--no-fps", action="store_true",
                        help="hide the FPS overlay")
    parser.add_argument("--no-debug", action="store_true",
                        help="hide reflection/system debug graphics")
    parser.add_argument("--frame-skip", type=int, default=FRAME_SKIP,
                        help="process every (n+1)-th frame")
    args = parser.parse_args()

    # Apply CLI overrides to module globals. globals().update() avoids a
    # `global` declaration, which would clash with the argparse defaults above
    # (they read the same names earlier in this function).
    globals().update({
        "SURFACE_MODE": args.surface_mode,
        "SURFACE_FIXED_Y": args.surface_y,
        "CONF_THRESHOLD": args.conf,
        "IOU_THRESHOLD": args.iou,
        "MIN_BOX_HEIGHT": args.min_height,
        "CAPTURE_SCALE": args.capture_scale,
        "THREADS": args.threads,
        "SHOW_FPS": not args.no_fps,
        "DEBUG_DRAW": not args.no_debug,
        "HEADLESS": args.headless,
    })

    print(f"[INIT] Loading model: {BIN_FILE}  threads={THREADS}  "
          f"reflection={SURFACE_MODE}")
    model = GateModel(PARAM_FILE, BIN_FILE, THREADS)

    src = args.source

    # single image: run once, save/display, then exit.
    # (min_hits=1 so the temporal tracker can't suppress a single shot)
    if src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        frame = cv2.imread(src)
        if frame is None:
            raise RuntimeError(f"Could not read image: {src}")
        if CAPTURE_SCALE != 1.0:
            frame = cv2.resize(
                frame,
                (int(round(frame.shape[1] * CAPTURE_SCALE)),
                 int(round(frame.shape[0] * CAPTURE_SCALE)))
            )
        surface = SurfaceTracker(SURFACE_MODE, SURFACE_FIXED_Y, SURFACE_EMA)
        tracker = TemporalTracker(1, TRACK_IOU, DROPOUT_FRAMES)
        fps = FpsCounter()
        t0 = time.perf_counter()
        det, rej, p1, p2, cx, cy, score = process_image(model, frame, surface, tracker)
        infer_ms = (time.perf_counter() - t0) * 1000
        fps.tick()
        draw_detections(frame, det, rej, surface.current, fps.ema, SHOW_FPS, DEBUG_DRAW)
        if p1 is not None:
            draw_gate(frame, p1, p2, cx, cy, score)
            print(f"[NAV LOCK] X={cx} Y={cy} score={score:.2f} infer={infer_ms:.1f}ms")
        else:
            print(f"[NAV SEARCH] {len(det)} pole(s), no pair. infer={infer_ms:.1f}ms")

        if args.save:
            cv2.imwrite(args.save, frame)
        if not HEADLESS:
            cv2.imshow("Gate Detection Pipeline", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        print(f"[STATS] single-frame inference: {infer_ms:.1f} ms "
              f"(~{1000.0 / max(infer_ms, 0.001):.1f} FPS ceiling)")
        return

    run_stream(model, src, args)


if __name__ == "__main__":
    main()
