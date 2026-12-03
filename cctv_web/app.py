import os

# IMPORTANT: Set FFmpeg RTSP transport to TCP BEFORE importing cv2.
# TCP prevents dropped UDP packets and gray smeared frames on CCTV streams.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import logging
import pickle
import threading
import time
from collections import deque
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template

# Try importing insightface; if missing, video streaming still works with recognition off
try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

# ---------------------------------------------------------------------------
# Paths & Configuration (all paths built from BASE_DIR for Windows/Linux portability)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "embeddings.pkl")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

THRESHOLD = 0.40
STREAM_FPS = 15
JPEG_QUALITY = 80
RECONNECT_DELAY_SECONDS = 2

PORT = int(os.environ.get("PORT", "5000"))
ENABLE_RECOGNITION_ENV = os.environ.get("ENABLE_RECOGNITION", "1").strip()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("cctv-web")


def mask_source(source: str | int) -> str:
    """
    Mask credentials in RTSP/HTTP URLs as rtsp://***@host/path.
    Never expose passwords in logs or API responses.
    """
    if isinstance(source, int):
        return f"webcam:{source}"
    try:
        parts = urlsplit(source)
        if parts.scheme and parts.hostname:
            if parts.username or parts.password:
                port = f":{parts.port}" if parts.port else ""
                netloc = f"***@{parts.hostname}{port}"
                return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
            return source
        return os.path.basename(source) or source
    except Exception:
        return "<video-source>"


def resolve_video_source() -> tuple[str | int, str]:
    """
    Resolve the video source from RTSP_URL, falling back to test_video.mp4
    in BASE_DIR if it exists, otherwise to webcam 0.
    Returns (source, source_type) where source_type is 'rtsp', 'file', or 'camera'.
    """
    raw = os.environ.get("RTSP_URL", "").strip()

    if not raw:
        default_video = os.path.join(BASE_DIR, "test_video.mp4")
        if os.path.isfile(default_video):
            return default_video, "file"
        return 0, "camera"

    if raw.isdigit():
        return int(raw), "camera"

    if raw.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return raw, "rtsp"

    # Treat as a video file path; resolve relative paths inside BASE_DIR if present there
    if not os.path.isabs(raw):
        in_base_dir = os.path.join(BASE_DIR, raw)
        if os.path.isfile(in_base_dir):
            return in_base_dir, "file"
    return raw, "file"


VIDEO_SOURCE, SOURCE_TYPE = resolve_video_source()


# ---------------------------------------------------------------------------
# Face Recognition Setup (Safe Fallback When Disabled or Missing)
# ---------------------------------------------------------------------------
def load_embeddings(path: str) -> dict[str, np.ndarray]:
    """
    Load embeddings.pkl (dict: name -> list of 512-d normalized numpy vectors).
    Returns a dict mapping each person's name to a 2D float32 array of shape (N, 512).
    """
    with open(path, "rb") as f:
        raw_db = pickle.load(f)

    db: dict[str, np.ndarray] = {}
    for name, vectors in raw_db.items():
        if vectors is None or len(vectors) == 0:
            continue
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        # Ensure unit length so dot product equals cosine similarity
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        db[str(name)] = arr / np.maximum(norms, 1e-12)

    return db


def init_recognition() -> tuple[bool, object | None, dict[str, np.ndarray]]:
    """
    Initialize InsightFace and load embeddings.pkl if ENABLE_RECOGNITION == '1'.
    If disabled, or if insightface or embeddings.pkl is missing, return (False, None, {}).
    """
    if ENABLE_RECOGNITION_ENV != "1":
        logger.info("Face recognition is disabled (ENABLE_RECOGNITION=%s).", ENABLE_RECOGNITION_ENV)
        return False, None, {}

    if FaceAnalysis is None:
        logger.warning("insightface is not installed. Continuing with recognition off.")
        return False, None, {}

    if not os.path.isfile(EMBEDDINGS_PATH):
        logger.warning("embeddings.pkl not found in %s. Continuing with recognition off.", BASE_DIR)
        return False, None, {}

    try:
        db = load_embeddings(EMBEDDINGS_PATH)
        if not db:
            logger.warning("embeddings.pkl is empty. Continuing with recognition off.")
            return False, None, {}

        logger.info("Loading InsightFace (buffalo_l, CPUExecutionProvider)...")
        model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        model.prepare(ctx_id=-1, det_size=(640, 640))
        logger.info("Face recognition ready (%d people loaded).", len(db))
        return True, model, db
    except Exception as exc:
        logger.warning("Could not start face recognition (%s). Continuing with recognition off.", exc)
        return False, None, {}


recognition_enabled, face_app, embeddings_db = init_recognition()


# ---------------------------------------------------------------------------
# Shared State Between Background Threads and Flask Routes
# ---------------------------------------------------------------------------
state_lock = threading.Lock()
new_frame_event = threading.Event()

latest_raw_frame: np.ndarray | None = None
raw_frame_seq = 0
latest_jpeg: bytes | None = None
stream_connected = False
current_fps = 0.0
current_faces: list[dict] = []


def recognize_face(face) -> tuple[str, float, bool]:
    """
    Compare a detected face against embeddings_db using cosine similarity.
    Returns (name, score, is_known).
    """
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = face.embedding
    emb = np.asarray(emb, dtype=np.float32)
    norm = float(np.linalg.norm(emb))
    if norm > 0:
        emb = emb / norm

    best_name = "Unknown"
    best_score = -1.0

    for name, embs in embeddings_db.items():
        sims = embs @ emb
        score = float(np.max(sims))
        if score > best_score:
            best_score = score
            best_name = name

    if best_score >= THRESHOLD:
        return best_name, best_score, True

    return "Unknown", max(best_score, 0.0), False


def draw_detections(frame: np.ndarray, detections: list[dict]) -> None:
    """Draw green boxes for known people and red boxes for Unknown onto the frame."""
    h, w = frame.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        if det["is_known"]:
            color = (0, 200, 0)  # Green (BGR)
            text_color = (0, 0, 0)
            label = f"{det['name']} ({det['score']:.2f})"
        else:
            color = (0, 0, 220)  # Red (BGR)
            text_color = (255, 255, 255)
            label = "Unknown"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_y1 = y1 - text_h - baseline - 6
        if label_y1 < 0:
            label_y1 = y1
            label_y2 = y1 + text_h + baseline + 6
            text_y = y1 + text_h + 3
        else:
            label_y2 = y1
            text_y = y1 - baseline - 3

        cv2.rectangle(frame, (x1, label_y1), (x1 + text_w + 8, label_y2), color, -1)
        cv2.putText(frame, label, (x1 + 4, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Background Thread 1: Continuous Frame Reader (Buffer Size 1, Auto-Reconnect)
# ---------------------------------------------------------------------------
def open_capture() -> cv2.VideoCapture:
    """Open the configured video source with the appropriate OpenCV backend."""
    if SOURCE_TYPE == "rtsp":
        cap = cv2.VideoCapture(VIDEO_SOURCE, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(VIDEO_SOURCE)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def capture_loop() -> None:
    """
    Continuously read frames from the source and keep only the latest frame.
    Loops video files at the end and auto-reconnects if a live stream drops.
    """
    global latest_raw_frame, raw_frame_seq, latest_jpeg, stream_connected, current_fps, current_faces

    safe_label = mask_source(VIDEO_SOURCE)

    while True:
        logger.info("Opening video source: %s", safe_label)
        cap = open_capture()

        if not cap.isOpened():
            logger.warning("Cannot open %s. Retrying in %ds...", safe_label, RECONNECT_DELAY_SECONDS)
            cap.release()
            with state_lock:
                stream_connected = False
                current_fps = 0.0
                current_faces = []
                latest_raw_frame = None
                latest_jpeg = None
            time.sleep(RECONNECT_DELAY_SECONDS)
            continue

        logger.info("Video source connected: %s", safe_label)

        # Pace file playback at its natural FPS so test videos don't play too fast
        file_interval = 0.0
        if SOURCE_TYPE == "file":
            file_fps = cap.get(cv2.CAP_PROP_FPS)
            if not (1.0 <= file_fps <= 120.0):
                file_fps = 25.0
            file_interval = 1.0 / file_fps

        try:
            while True:
                loop_start = time.monotonic()
                ret, frame = cap.read()

                # Loop back to the beginning when a video file reaches the end
                if (not ret or frame is None) and SOURCE_TYPE == "file":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()

                if not ret or frame is None:
                    logger.warning("Stream dropped (%s). Reconnecting in %ds...", safe_label, RECONNECT_DELAY_SECONDS)
                    break

                with state_lock:
                    latest_raw_frame = frame
                    raw_frame_seq += 1
                    stream_connected = True

                new_frame_event.set()

                if file_interval > 0:
                    elapsed = time.monotonic() - loop_start
                    sleep_time = file_interval - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)
        except Exception:
            logger.exception("Error while reading video source (%s).", safe_label)
        finally:
            cap.release()
            with state_lock:
                stream_connected = False
                current_fps = 0.0
                current_faces = []
                latest_raw_frame = None
                latest_jpeg = None

        time.sleep(RECONNECT_DELAY_SECONDS)


# ---------------------------------------------------------------------------
# Background Thread 2: Face Recognition (Every 2nd Frame) + JPEG Encoding
# ---------------------------------------------------------------------------
def process_loop() -> None:
    """
    Take the latest captured frame, run face recognition on every 2nd frame
    (reusing previous results on in-between frames), draw boxes, and encode JPEG.
    """
    global latest_jpeg, current_fps, current_faces

    last_seq = 0
    frame_counter = 0
    last_detections: list[dict] = []
    fps_timestamps: deque[float] = deque()

    while True:
        new_frame_event.wait(timeout=1.0)
        new_frame_event.clear()

        with state_lock:
            if latest_raw_frame is None or raw_frame_seq == last_seq:
                continue
            frame = latest_raw_frame.copy()
            last_seq = raw_frame_seq
            is_conn = stream_connected

        if not is_conn:
            continue

        frame_counter += 1

        if recognition_enabled and face_app is not None:
            # Run recognition on every 2nd frame; reuse last_detections in between
            if frame_counter % 2 == 1:
                detected_faces = face_app.get(frame)
                new_detections: list[dict] = []
                for face in detected_faces:
                    name, score, is_known = recognize_face(face)
                    bbox = [int(v) for v in face.bbox]
                    new_detections.append({
                        "bbox": bbox,
                        "name": name,
                        "score": round(score, 2),
                        "is_known": is_known,
                    })
                last_detections = new_detections

            draw_detections(frame, last_detections)
            faces_summary = [{"name": d["name"], "score": d["score"]} for d in last_detections]
        else:
            faces_summary = []

        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            continue

        now = time.monotonic()
        fps_timestamps.append(now)
        while fps_timestamps and (now - fps_timestamps[0]) > 2.0:
            fps_timestamps.popleft()

        if len(fps_timestamps) >= 2:
            span = fps_timestamps[-1] - fps_timestamps[0]
            fps_val = round((len(fps_timestamps) - 1) / span, 1) if span > 0 else 0.0
        else:
            fps_val = 0.0

        with state_lock:
            if stream_connected:
                latest_jpeg = buffer.tobytes()
                current_fps = fps_val
                current_faces = faces_summary


# ---------------------------------------------------------------------------
# Flask App & Routes
# ---------------------------------------------------------------------------
app = Flask(__name__, template_folder=TEMPLATES_DIR)


@app.route("/")
def index():
    """Serve templates/index.html."""
    return render_template("index.html")


def generate_mjpeg():
    """Stream the latest JPEG frame as multipart/x-mixed-replace at ~15 fps."""
    frame_interval = 1.0 / STREAM_FPS

    while True:
        loop_start = time.monotonic()

        with state_lock:
            jpg = latest_jpeg
            is_conn = stream_connected

        if not is_conn or jpg is None:
            break

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        )

        elapsed = time.monotonic() - loop_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


@app.route("/video_feed")
def video_feed():
    """Serve the live MJPEG stream."""
    with state_lock:
        ready = stream_connected and (latest_jpeg is not None)

    if not ready:
        return Response("Stream unavailable", status=503)

    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.route("/status")
def status():
    """Return connection status, FPS, recognition state, and detected faces."""
    with state_lock:
        return jsonify({
            "connected": stream_connected,
            "fps": current_fps if stream_connected else 0.0,
            "recognition": recognition_enabled,
            "faces": list(current_faces) if (stream_connected and recognition_enabled) else [],
        })


if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True, name="capture-thread").start()
    threading.Thread(target=process_loop, daemon=True, name="process-thread").start()

    logger.info("Starting server on http://0.0.0.0:%d", PORT)
    app.run(host="0.0.0.0", port=PORT, threaded=True)
