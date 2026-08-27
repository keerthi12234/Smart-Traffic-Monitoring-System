"""
Adaptive Traffic 4-Way Control

Default web mode:
    python traffic.py
    python traffic.py bombay.mp4 Mumbaijam.mp4 Night.mp4 traffic1.mp4

Original desktop mode:
    python traffic.py --desktop bombay.mp4 Mumbaijam.mp4 Night.mp4 traffic1.mp4
"""

import argparse
import os
import sys
import textwrap
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request
from ultralytics import YOLO
from werkzeug.utils import secure_filename


# ---------------- Configuration ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.getenv("TRAFFIC_MODEL_PATH", "best.pt")
DEFAULT_VIDEO_PATHS = ["bombay.mp4", "Mumbaijam.mp4", "Night.mp4", "traffic1.mp4"]
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
LANE_NAMES = [
    "Road 1",
    "Road 2",
    "Road 3",
    "Road 4",
]

TARGET_CLASSES = {"bicycle", "car", "motorbike", "bus", "train", "truck"}
CLASS_WEIGHTS = {
    "bicycle": 0.5,
    "motorbike": 0.75,
    "car": 1.0,
    "bus": 1.6,
    "train": 2.0,
    "truck": 1.8,
}

GRID_W, GRID_H = 1280, 720
CELL_W, CELL_H = GRID_W // 2, GRID_H // 2
STREAM_W, STREAM_H = 640, 360

MIN_GREEN = 6
MAX_GREEN = 25
YELLOW_TIME = 3
EMA_ALPHA = 0.25
REALLOCATE_EVERY = 10.0

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_GREEN = (60, 220, 100)
COLOR_YELLOW = (30, 230, 255)
COLOR_RED = (40, 60, 250)
COLOR_WHITE = (240, 240, 240)
COLOR_GREY = (60, 60, 60)
COLOR_PANEL = (20, 22, 25)

FRAME_SKIP = 0
DETECT_DOWNSCALE = 1.0


# ---------------- Utils ----------------
def resolve_paths(paths: List[str]) -> List[str]:
    return [p if os.path.isabs(p) else os.path.join(BASE_DIR, p) for p in paths]


def open_capture(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    return cap


def read_or_loop(cap: cv2.VideoCapture) -> Tuple[bool, Optional[np.ndarray]]:
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    return ok, frame


def put_text(img, text, org, color=COLOR_WHITE, scale=0.55, thick=1):
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_light(img, center, color, r=10):
    cv2.circle(img, center, r, color, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, center, r, (0, 0, 0), 2, lineType=cv2.LINE_AA)


def letterbox(frame, target_size):
    th, tw = target_size[1], target_size[0]
    h, w = frame.shape[:2]
    s = min(tw / w, th / h)
    nw, nh = int(w * s), int(h * s)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def encode_jpeg(frame, quality=82) -> Optional[bytes]:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return buf.tobytes()


def make_placeholder(message, target_size=(STREAM_W, STREAM_H)):
    w, h = target_size
    img = np.full((h, w, 3), (21, 23, 26), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (52, 58, 64), 1)
    put_text(img, "Traffic Monitor", (24, 40), COLOR_WHITE, 0.8, 2)
    y = 86
    for line in textwrap.wrap(str(message), width=54)[:6]:
        put_text(img, line, (24, y), (190, 198, 205), 0.55, 1)
        y += 26
    return img


def signal_for_lane(index, active, mode):
    return mode if index == active else "RED"


def signal_color(signal):
    if signal == "GREEN":
        return COLOR_GREEN
    if signal == "YELLOW":
        return COLOR_YELLOW
    return COLOR_RED


def draw_web_overlay(frame, lane_index, signal, raw_count, density, remaining, detector_error=None):
    overlay = frame.copy()
    h, w = frame.shape[:2]
    cv2.rectangle(overlay, (0, 0), (w, 50), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    color = signal_color(signal)
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 3)
    draw_light(frame, (w - 32, 25), color, 12)
    put_text(frame, f"{LANE_NAMES[lane_index]}  |  {signal}", (16, 30), COLOR_WHITE, 0.65, 2)
    put_text(frame, f"Vehicles: {raw_count}   Density: {density:.1f}", (16, h - 18), COLOR_WHITE, 0.55, 1)
    if remaining is not None:
        put_text(frame, f"{remaining}s", (w - 84, h - 18), COLOR_WHITE, 0.6, 2)
    if detector_error:
        put_text(frame, "Detector offline", (16, 58), COLOR_YELLOW, 0.52, 1)
    return frame


# ---------------- Detector ----------------
class VehicleDetector:
    def __init__(self, model_path=MODEL_PATH, targets=TARGET_CLASSES, weights=CLASS_WEIGHTS):
        self.model = YOLO(model_path)
        self.targets = set(targets)
        self.weights = weights or {}
        self.names = getattr(self.model, "names", None)
        if self.names is None and hasattr(self.model, "model"):
            self.names = self.model.model.names

    def infer(self, frame):
        """Returns (annotated_frame, raw_count, weighted_count)."""
        res = self.model.predict(frame, verbose=False)
        annotated = frame.copy()
        raw = 0
        wsum = 0.0

        if not res:
            return annotated, raw, wsum
        boxes = res[0].boxes
        if boxes is None or boxes.data is None:
            return annotated, raw, wsum

        data = boxes.data.cpu().numpy()
        for *xyxy, conf, cls in data:
            cls = int(cls)
            label = self.names.get(cls, str(cls)) if isinstance(self.names, dict) else self.names[cls]
            if label in self.targets:
                raw += 1
                wsum += float(self.weights.get(label, 1.0))
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), COLOR_GREEN, 2)
                put_text(annotated, f"{label} {conf:.2f}", (x1, max(15, y1 - 6)), COLOR_GREEN, 0.45, 1)

        return annotated, raw, wsum


# ---------------- Controller ----------------
class SignalController:
    def __init__(self, min_green, max_green, yellow_time):
        self.min_green = int(min_green)
        self.max_green = int(max_green)
        self.yellow = max(1, int(yellow_time))
        self.greens = [self.min_green] * 4
        self.densities = [0.0] * 4
        self.phase_order = list(range(4))
        self.phase_pos = 0
        self.phase = 0
        self.mode = "GREEN"
        self.t0 = time.time()
        self.last_alloc = None

    def _priority_order(self):
        if sum(self.densities) <= 0:
            return list(range(4))

        active_roads = [idx for idx, density in enumerate(self.densities) if density > 0]
        inactive_roads = [idx for idx, density in enumerate(self.densities) if density <= 0]
        return (
            sorted(active_roads, key=lambda idx: (self.densities[idx], idx))
            + sorted(inactive_roads)
        )

    def _select_initial_phase(self):
        if sum(self.densities) <= 0:
            return self.phase
        self.phase_pos = 0
        return self.phase_order[0]

    def _select_next_phase(self):
        if sum(self.densities) <= 0:
            self.phase_pos = (self.phase_pos + 1) % 4
            return (self.phase + 1) % 4

        if self.phase in self.phase_order:
            self.phase_pos = self.phase_order.index(self.phase)

        for step in range(1, len(self.phase_order) + 1):
            next_pos = (self.phase_pos + step) % len(self.phase_order)
            next_phase = self.phase_order[next_pos]
            if self.densities[next_phase] > 0:
                self.phase_pos = next_pos
                return next_phase

        self.phase_pos = (self.phase_pos + 1) % len(self.phase_order)
        return self.phase_order[self.phase_pos]

    def compute_schedule(self, densities):
        self.densities = [max(0.0, float(d)) for d in densities[:4]]
        while len(self.densities) < 4:
            self.densities.append(0.0)

        self.phase_order = self._priority_order()
        if self.phase in self.phase_order:
            self.phase_pos = self.phase_order.index(self.phase)
        s = sum(self.densities)
        if s <= 0:
            self.greens = [self.min_green] * 4
            return
        base_total = max(30, min(4 * self.max_green, int(4 * self.min_green + s * 1.8)))
        raw = [d / s * base_total for d in self.densities]
        clamped = [max(self.min_green, min(self.max_green, r)) for r in raw]
        scale = base_total / sum(clamped)
        self.greens = [max(self.min_green, min(self.max_green, int(round(g * scale)))) for g in clamped]

    def maybe_reallocate(self, densities, now=None):
        now = now or time.time()
        first_alloc = self.last_alloc is None
        if first_alloc or (now - self.last_alloc) >= REALLOCATE_EVERY:
            self.compute_schedule(densities)
            self.last_alloc = now
            if first_alloc:
                self.phase = self._select_initial_phase()
                self.t0 = now

    def update(self, now=None):
        now = now or time.time()
        elapsed = now - self.t0

        if self.mode == "GREEN" and elapsed >= self.greens[self.phase]:
            self.mode = "YELLOW"
            self.t0 = now
            elapsed = 0.0

        if self.mode == "YELLOW" and elapsed >= self.yellow:
            self.phase = self._select_next_phase()
            self.mode = "GREEN"
            self.t0 = now
            elapsed = 0.0

        total = self.greens[self.phase] if self.mode == "GREEN" else self.yellow
        remaining = max(0, int(round(total - (now - self.t0))))
        return self.phase, self.mode, remaining


# ---------------- Flask streaming engine ----------------
class WebTrafficEngine:
    def __init__(self, paths=None, model_path=MODEL_PATH):
        self.paths = resolve_paths(paths or [])
        self.model_path = model_path
        self.lock = threading.Lock()
        self.thread = None
        self.caps = []
        self.uploaded_files = []
        self._reset_runtime_state()
        initial = make_placeholder("Upload four videos and press Start Detection")
        self.jpeg_frames = [encode_jpeg(initial)] * 4
        self.metrics = self._build_metrics(0, "GREEN", MIN_GREEN, time.time())

    def _reset_runtime_state(self):
        self.ctrl = SignalController(MIN_GREEN, MAX_GREEN, YELLOW_TIME)
        self.ema = [0.0, 0.0, 0.0, 0.0]
        self.raw_counts = [0, 0, 0, 0]
        self.weighted_counts = [0.0, 0.0, 0.0, 0.0]
        self.source_errors = [None, None, None, None]
        self.detector_error = None
        self.started_at = time.time()
        self.frame_idx = 0
        self.fps = 0.0
        self.paused = False
        self.stop_event = threading.Event()

    def start(self, paths):
        resolved = resolve_paths(paths)
        if len(resolved) != 4:
            raise ValueError("Exactly four video files are required.")

        self.stop()
        with self.lock:
            self.paths = resolved
            self._reset_runtime_state()
            initial = make_placeholder("Loading uploaded video streams")
            self.jpeg_frames = [encode_jpeg(initial)] * 4
            self.metrics = self._build_metrics(0, "GREEN", MIN_GREEN, time.time())

        self.thread = threading.Thread(target=self._run, name="traffic-web-engine", daemon=True)
        self.thread.start()

    def stop(self):
        stop_event = getattr(self, "stop_event", None)
        if stop_event is not None:
            stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        for cap in self.caps:
            if cap is not None:
                cap.release()
        self.caps = []
        self.thread = None

    def set_paused(self, paused):
        with self.lock:
            self.paused = bool(paused)

    def get_metrics(self):
        with self.lock:
            return dict(self.metrics)

    def get_jpeg(self, lane_id):
        with self.lock:
            jpeg = self.jpeg_frames[lane_id]
        return jpeg

    def stream_lane(self, lane_id):
        while not self.stop_event.is_set():
            jpeg = self.get_jpeg(lane_id)
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-cache\r\n\r\n" + jpeg + b"\r\n"
                )
            time.sleep(1 / 15)

    def _open_sources(self):
        self.caps = []
        for idx, path in enumerate(self.paths):
            try:
                self.caps.append(open_capture(path))
                self.source_errors[idx] = None
            except Exception as exc:
                self.caps.append(None)
                self.source_errors[idx] = f"{type(exc).__name__}: {exc}"

    def _load_detector(self):
        try:
            return VehicleDetector(self.model_path, TARGET_CLASSES, CLASS_WEIGHTS)
        except Exception as exc:
            self.detector_error = f"{type(exc).__name__}: {exc}"
            return None

    def _run(self):
        self._open_sources()
        detector = self._load_detector()
        target_fps = 10.0
        dt = 1.0 / target_fps
        last_tick = 0.0
        fps_window_start = time.time()
        cycles = 0

        while not self.stop_event.is_set():
            with self.lock:
                paused = self.paused
            if paused:
                time.sleep(0.15)
                continue

            now = time.time()
            if (now - last_tick) < dt:
                time.sleep(max(0, dt - (now - last_tick)))
            last_tick = time.time()

            frames = []
            raw_counts = []
            weighted_counts = []

            for idx, cap in enumerate(self.caps):
                if cap is None:
                    frame = make_placeholder(self.source_errors[idx] or "Video source unavailable")
                    frames.append(frame)
                    raw_counts.append(0)
                    weighted_counts.append(0.0)
                    continue

                ok, frame = read_or_loop(cap)
                if not ok or frame is None:
                    frame = make_placeholder("Waiting for video frames")
                    frames.append(frame)
                    raw_counts.append(0)
                    weighted_counts.append(0.0)
                    continue

                if detector and (FRAME_SKIP <= 0 or (self.frame_idx % (FRAME_SKIP + 1)) == 0):
                    src = frame if DETECT_DOWNSCALE == 1.0 else cv2.resize(
                        frame,
                        None,
                        fx=DETECT_DOWNSCALE,
                        fy=DETECT_DOWNSCALE,
                        interpolation=cv2.INTER_AREA,
                    )
                    annotated, raw, weighted = detector.infer(src)
                else:
                    annotated, raw, weighted = frame.copy(), 0, 0.0

                frames.append(letterbox(annotated, (STREAM_W, STREAM_H)))
                raw_counts.append(int(raw))
                weighted_counts.append(float(weighted))

            self.frame_idx += 1

            for idx in range(4):
                self.ema[idx] = EMA_ALPHA * weighted_counts[idx] + (1.0 - EMA_ALPHA) * self.ema[idx]
            self.ctrl.maybe_reallocate([int(round(v)) for v in self.ema], now=time.time())
            active, mode, remaining = self.ctrl.update()

            display_frames = []
            for idx, frame in enumerate(frames):
                lane_signal = signal_for_lane(idx, active, mode)
                display_frames.append(
                    draw_web_overlay(
                        frame,
                        idx,
                        lane_signal,
                        raw_counts[idx],
                        self.ema[idx],
                        remaining if idx == active else self.ctrl.greens[idx],
                        detector_error=self.detector_error,
                    )
                )

            cycles += 1
            if time.time() - fps_window_start >= 1.0:
                self.fps = cycles / (time.time() - fps_window_start)
                cycles = 0
                fps_window_start = time.time()

            encoded = [encode_jpeg(frame) for frame in display_frames]
            with self.lock:
                self.raw_counts = raw_counts
                self.weighted_counts = weighted_counts
                self.jpeg_frames = encoded
                self.metrics = self._build_metrics(active, mode, remaining, time.time())

    def _build_metrics(self, active, mode, remaining, now):
        lanes = []
        for idx in range(4):
            path = self.paths[idx] if idx < len(self.paths) else ""
            signal = signal_for_lane(idx, active, mode)
            lanes.append(
                {
                    "id": idx,
                    "name": LANE_NAMES[idx],
                    "video": os.path.basename(path) if path else "No video selected",
                    "signal": signal,
                    "raw_count": self.raw_counts[idx],
                    "weighted_count": round(self.weighted_counts[idx], 2),
                    "density": round(self.ema[idx], 2),
                    "green_seconds": self.ctrl.greens[idx],
                    "source_error": self.source_errors[idx],
                }
            )

        return {
            "running": bool(self.thread and self.thread.is_alive() and not self.stop_event.is_set()),
            "paused": self.paused,
            "updated_at": now,
            "uptime_seconds": int(now - self.started_at),
            "ready": len(self.paths) == 4,
            "detector": {
                "ok": self.detector_error is None,
                "model": self.model_path,
                "error": self.detector_error,
            },
            "controller": {
                "active": active,
                "mode": mode,
                "remaining": remaining,
                "greens": list(self.ctrl.greens),
                "yellow_seconds": self.ctrl.yellow,
            },
            "totals": {
                "raw_count": int(sum(self.raw_counts)),
                "weighted_count": round(sum(self.weighted_counts), 2),
                "density": round(sum(self.ema), 2),
                "fps": round(self.fps, 1),
            },
            "lanes": lanes,
        }


def create_app(paths):
    app = Flask(__name__)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    engine = WebTrafficEngine(paths)

    def clear_uploaded_files():
        for path in list(engine.uploaded_files):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
        engine.uploaded_files = []

    @app.get("/")
    def index():
        return render_template("index.html", lanes=range(4))

    @app.get("/video/<int:lane_id>")
    def video_feed(lane_id):
        if lane_id < 0 or lane_id >= 4:
            abort(404)
        return Response(engine.stream_lane(lane_id), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/stats")
    def stats():
        return jsonify(engine.get_metrics())

    @app.post("/api/control")
    def control():
        payload = request.get_json(silent=True) or {}
        action = payload.get("action")
        if action == "toggle":
            current = engine.get_metrics().get("paused", False)
            engine.set_paused(not current)
        elif action == "pause":
            engine.set_paused(True)
        elif action == "resume":
            engine.set_paused(False)
        else:
            abort(400, "Unsupported action")
        return jsonify(engine.get_metrics())

    @app.post("/api/start")
    def start_detection():
        files = []
        saved_paths = []
        for lane_id in range(4):
            uploaded = request.files.get(f"lane_{lane_id}")
            if uploaded is None or not uploaded.filename:
                abort(400, f"Missing video for {LANE_NAMES[lane_id]}")
            files.append(uploaded)

        timestamp = str(int(time.time()))
        for lane_id, uploaded in enumerate(files):
            name = secure_filename(uploaded.filename) or f"lane_{lane_id + 1}.mp4"
            target_name = f"{timestamp}_lane_{lane_id + 1}_{name}"
            target_path = os.path.join(UPLOAD_DIR, target_name)
            uploaded.save(target_path)
            saved_paths.append(target_path)

        try:
            clear_uploaded_files()
            engine.uploaded_files = saved_paths
            engine.start(saved_paths)
        except Exception:
            for path in saved_paths:
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass
            raise

        return jsonify(engine.get_metrics())

    @app.post("/api/stop")
    def stop_detection():
        engine.stop()
        clear_uploaded_files()
        with engine.lock:
            engine.paths = []
            engine._reset_runtime_state()
            placeholder = make_placeholder("Upload four videos and press Start Detection")
            engine.jpeg_frames = [encode_jpeg(placeholder)] * 4
            engine.metrics = engine._build_metrics(0, "GREEN", MIN_GREEN, time.time())
        return jsonify(engine.get_metrics())

    app.traffic_engine = engine
    return app, engine


# ---------------- Original OpenCV desktop mode ----------------
def run_desktop(paths):
    if len(paths) != 4:
        raise SystemExit("Desktop mode needs exactly four video paths.")

    paths = resolve_paths(paths)
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    caps = [open_capture(path) for path in paths]
    det = VehicleDetector(MODEL_PATH, TARGET_CLASSES, CLASS_WEIGHTS)
    ctrl = SignalController(MIN_GREEN, MAX_GREEN, YELLOW_TIME)
    ema = [0.0, 0.0, 0.0, 0.0]

    paused = False
    win = "Traffic 4-Way"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, GRID_W, GRID_H)

    frame_idx = 0
    target_fps = 20.0
    dt = 1.0 / target_fps
    last_tick = 0.0

    while True:
        now = time.time()
        if not paused and (now - last_tick) < dt:
            time.sleep(max(0, dt - (now - last_tick)))
        last_tick = time.time()

        frames, raw_counts, w_counts = [], [], []

        for i, cap in enumerate(caps):
            ok, frame = read_or_loop(cap)
            if not ok:
                frame = np.zeros((CELL_H, CELL_W, 3), dtype=np.uint8)
                frames.append(frame)
                raw_counts.append(0)
                w_counts.append(0.0)
                continue

            if FRAME_SKIP > 0 and (frame_idx % (FRAME_SKIP + 1)) != 0:
                annotated, raw, weighted = frame, 0, 0.0
            else:
                src = frame if DETECT_DOWNSCALE == 1.0 else cv2.resize(
                    frame, None, fx=DETECT_DOWNSCALE, fy=DETECT_DOWNSCALE, interpolation=cv2.INTER_AREA
                )
                annotated, raw, weighted = det.infer(src)

            raw_counts.append(int(raw))
            w_counts.append(float(weighted))
            put_text(annotated, f"Road {i + 1} | objs: {raw}", (10, 22), COLOR_WHITE, 0.6, 2)
            annotated = letterbox(annotated, (CELL_W, CELL_H))
            frames.append(annotated)

        frame_idx += 1

        for i in range(4):
            ema[i] = EMA_ALPHA * w_counts[i] + (1.0 - EMA_ALPHA) * ema[i]
        ctrl.maybe_reallocate([int(round(v)) for v in ema], now=time.time())
        active, mode, remaining = ctrl.update()

        grid = np.vstack([
            np.hstack([frames[0], frames[1]]),
            np.hstack([frames[2], frames[3]]),
        ])

        offsets = [
            (20, 20),
            (CELL_W + 20, 20),
            (20, CELL_H + 20),
            (CELL_W + 20, CELL_H + 20),
        ]
        for i, (ox, oy) in enumerate(offsets):
            c_r, c_y, c_g = COLOR_GREY, COLOR_GREY, COLOR_GREY
            if i == active:
                if mode == "GREEN":
                    c_g = COLOR_GREEN
                elif mode == "YELLOW":
                    c_y = COLOR_YELLOW
            else:
                c_r = COLOR_RED
            draw_light(grid, (ox + 12, oy + 12), c_r)
            draw_light(grid, (ox + 36, oy + 12), c_y)
            draw_light(grid, (ox + 60, oy + 12), c_g)
            put_text(grid, f"R{i + 1}", (ox + 80, oy + 18), COLOR_WHITE, 0.5, 1)

        panel_w, panel_h = 360, 160
        cx, cy = GRID_W // 2, GRID_H // 2
        x0, y0 = cx - panel_w // 2, cy - panel_h // 2
        cv2.rectangle(grid, (x0, y0), (x0 + panel_w, y0 + panel_h), (25, 25, 25), -1)
        cv2.rectangle(grid, (x0, y0), (x0 + panel_w, y0 + panel_h), (90, 90, 90), 1)
        put_text(grid, "Adaptive Signal Controller", (x0 + 12, y0 + 24), COLOR_WHITE, 0.7, 2)
        put_text(grid, f"Active: R{active + 1}  State: {mode}", (x0 + 12, y0 + 50), COLOR_WHITE, 0.6, 1)
        put_text(grid, f"Remaining: {remaining:2d}s", (x0 + 12, y0 + 72), COLOR_WHITE, 0.6, 1)
        put_text(grid, f"Greens (s): {ctrl.greens}", (x0 + 12, y0 + 96), COLOR_WHITE, 0.55, 1)
        put_text(grid, "Density EMA: " + ", ".join(f"{v:.1f}" for v in ema), (x0 + 12, y0 + 120), COLOR_WHITE, 0.55, 1)
        put_text(grid, f"Yellow: {ctrl.yellow}s", (x0 + 12, y0 + 142), COLOR_WHITE, 0.5, 1)

        cv2.imshow(win, grid)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32:
            paused = not paused

    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Adaptive four-way traffic monitor")
    parser.add_argument("videos", nargs="*", help="Optional four video paths")
    parser.add_argument("--desktop", action="store_true", help="Run the original OpenCV desktop window")
    parser.add_argument("--host", default="127.0.0.1", help="Flask host")
    parser.add_argument("--port", type=int, default=5000, help="Flask port")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args(argv)

    if args.videos and len(args.videos) != 4:
        parser.error("provide either no video paths or exactly four video paths")
    if args.desktop and not args.videos:
        args.videos = DEFAULT_VIDEO_PATHS
    return args


def run_web(paths, host, port, debug=False):
    app, engine = create_app(paths)
    try:
        app.run(host=host, port=port, debug=debug, threaded=True, use_reloader=False)
    finally:
        engine.stop()


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.desktop:
        run_desktop(args.videos)
    else:
        run_web(args.videos, args.host, args.port, args.debug)


if __name__ == "__main__":
    main()
