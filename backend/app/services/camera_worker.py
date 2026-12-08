import os

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import logging
import threading
import time
from collections import defaultdict

import cv2
import numpy as np

from app.config import get_settings
from app.database import SessionLocal
from app.models import FaceEmbedding, Person
from app.services.attendance_service import upsert_attendance
from app.services.face_engine import get_face_app, match_embedding
from app.services.ws_manager import ws_manager

logger = logging.getLogger("attendiq.worker")

MAX_DETECTION_WIDTH = 1280
JPEG_ENCODE_INTERVAL = 1.0 / 20.0


def _load_user_embeddings(user_id: int) -> list[tuple[int, str, np.ndarray]]:
    db = SessionLocal()
    try:
        rows = (
            db.query(Person.id, Person.name, FaceEmbedding.embedding)
            .join(FaceEmbedding, FaceEmbedding.person_id == Person.id)
            .filter(Person.user_id == user_id)
            .all()
        )
        grouped: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
        for pid, pname, emb in rows:
            grouped[(pid, pname)].append(np.asarray(emb, dtype=np.float32))

        result: list[tuple[int, str, np.ndarray]] = []
        for (pid, pname), vecs in grouped.items():
            result.append((pid, pname, np.stack(vecs, axis=0)))
        return result
    finally:
        db.close()


class CameraWorker:
    """Background worker for one camera: decouples RTSP capture/streaming from face recognition."""

    def __init__(self, camera_id: int, user_id: int, source: str) -> None:
        self.camera_id = camera_id
        self.user_id = user_id
        self.source = source.strip()

        self._stop_event = threading.Event()
        self._raw_event = threading.Event()
        self._lock = threading.Lock()
        self._jpeg_cond = threading.Condition(self._lock)

        self._latest_raw_frame: np.ndarray | None = None
        self._raw_seq = 0
        self._latest_detections: list[dict] = []
        self._latest_jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._embeddings: list[tuple[int, str, np.ndarray]] = []
        self._capture_thread: threading.Thread | None = None
        self._recognition_thread: threading.Thread | None = None

    def start(self) -> None:
        if self._capture_thread and self._capture_thread.is_alive():
            return
        self.reload_embeddings()
        self._stop_event.clear()
        self._raw_event.clear()
        self._capture_thread = threading.Thread(
            target=self._run,
            daemon=True,
            name=f"camera-capture-{self.camera_id}",
        )
        self._recognition_thread = threading.Thread(
            target=self._recognition_loop,
            daemon=True,
            name=f"camera-recog-{self.camera_id}",
        )
        self._capture_thread.start()
        self._recognition_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._raw_event.set()
        with self._jpeg_cond:
            self._jpeg_cond.notify_all()
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=3.0)
        if self._recognition_thread and self._recognition_thread.is_alive():
            self._recognition_thread.join(timeout=3.0)

    def reload_embeddings(self) -> None:
        embs = _load_user_embeddings(self.user_id)
        with self._lock:
            self._embeddings = embs

    def get_latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def wait_for_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        """Block until a newer JPEG frame is encoded or timeout/stop occurs."""
        with self._jpeg_cond:
            if self._jpeg_seq == last_seq and not self._stop_event.is_set():
                self._jpeg_cond.wait(timeout=timeout)
            return self._jpeg_seq, self._latest_jpeg

    def _open_capture(self) -> tuple[cv2.VideoCapture, bool]:
        if self.source.isdigit():
            cap = cv2.VideoCapture(int(self.source))
            is_file = False
        elif self.source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            is_file = False
        else:
            cap = cv2.VideoCapture(self.source)
            is_file = True
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, is_file

    def _run(self) -> None:
        """Continuously drain frames from capture and encode annotated JPEGs without blocking on ML."""
        backoff = 2.0

        while not self._stop_event.is_set():
            cap, is_file = self._open_capture()
            if not cap.isOpened():
                cap.release()
                logger.warning("Camera %d failed to open; retrying in %.1fs", self.camera_id, backoff)
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2, 15.0)
                continue

            backoff = 2.0
            file_interval = 0.0
            if is_file:
                fps = cap.get(cv2.CAP_PROP_FPS)
                file_interval = 1.0 / (fps if 1.0 <= fps <= 120.0 else 25.0)

            last_encode_time = 0.0
            try:
                while not self._stop_event.is_set():
                    loop_start = time.monotonic()
                    ret, frame = cap.read()

                    if (not ret or frame is None) and is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = cap.read()

                    if not ret or frame is None:
                        logger.warning("Camera %d stream dropped; reconnecting...", self.camera_id)
                        break

                    # Share clean raw frame with recognition thread, then draw boxes on display copy
                    raw_copy = frame.copy()
                    with self._lock:
                        self._latest_raw_frame = raw_copy
                        self._raw_seq += 1
                        detections = list(self._latest_detections)
                    self._raw_event.set()

                    now = time.monotonic()
                    if (now - last_encode_time) >= JPEG_ENCODE_INTERVAL:
                        self._draw_boxes(frame, detections)
                        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                        if ok:
                            with self._jpeg_cond:
                                self._latest_jpeg = buf.tobytes()
                                self._jpeg_seq += 1
                                self._jpeg_cond.notify_all()
                            last_encode_time = now

                    if file_interval > 0:
                        elapsed = time.monotonic() - loop_start
                        if elapsed < file_interval:
                            time.sleep(file_interval - elapsed)
            except Exception:
                logger.exception("Error in camera %d capture worker", self.camera_id)
            finally:
                cap.release()
                with self._lock:
                    self._latest_raw_frame = None
                    self._latest_detections = []

            if not self._stop_event.is_set():
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2, 15.0)

    def _recognition_loop(self) -> None:
        """Run face detection/recognition asynchronously on the latest captured frame."""
        settings = get_settings()
        face_app = get_face_app()
        last_seq = 0
        consecutive_hits: dict[int, int] = defaultdict(int)

        while not self._stop_event.is_set():
            self._raw_event.wait(timeout=0.5)
            self._raw_event.clear()

            if self._stop_event.is_set():
                break

            with self._lock:
                if self._latest_raw_frame is None or self._raw_seq == last_seq:
                    continue
                frame = self._latest_raw_frame
                last_seq = self._raw_seq
                known = list(self._embeddings)

            try:
                h, w = frame.shape[:2]
                scale = 1.0
                det_frame = frame
                if w > MAX_DETECTION_WIDTH:
                    scale = MAX_DETECTION_WIDTH / w
                    det_frame = cv2.resize(frame, (MAX_DETECTION_WIDTH, int(h * scale)))

                faces = face_app.get(det_frame)

                new_detections: list[dict] = []
                seen_ids_this_frame: set[int] = set()

                for face in faces:
                    emb = getattr(face, "normed_embedding", None)
                    if emb is None:
                        emb = face.embedding
                    pid, name, score = match_embedding(
                        emb, known, settings.face_similarity_threshold
                    )
                    x1, y1, x2, y2 = (face.bbox / scale).astype(int).tolist()
                    new_detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "person_id": pid,
                        "name": name,
                        "score": round(score, 2),
                    })
                    if pid is not None:
                        seen_ids_this_frame.add(pid)
                        consecutive_hits[pid] += 1
                        # Debounce: require 2 consecutive processed-frame matches
                        if consecutive_hits[pid] >= 2:
                            self._mark_attendance(pid, name)

                for pid in list(consecutive_hits.keys()):
                    if pid not in seen_ids_this_frame:
                        consecutive_hits[pid] = 0

                with self._lock:
                    self._latest_detections = new_detections
            except Exception:
                logger.exception("Error in camera %d recognition loop", self.camera_id)

    def _mark_attendance(self, person_id: int, person_name: str) -> None:
        db = SessionLocal()
        try:
            record, changed = upsert_attendance(db, person_id, self.camera_id)
            if changed:
                ws_manager.notify_from_thread(
                    self.user_id,
                    {
                        "type": "attendance_update",
                        "person_id": person_id,
                        "person_name": person_name,
                        "camera_id": self.camera_id,
                        "date": record.date.isoformat(),
                        "first_seen": record.first_seen.isoformat(),
                        "last_seen": record.last_seen.isoformat(),
                        "status": record.status,
                    },
                )
        finally:
            db.close()

    @staticmethod
    def _draw_boxes(frame: np.ndarray, detections: list[dict]) -> None:
        h, w = frame.shape[:2]
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
            x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))

            if det["person_id"] is not None:
                color = (0, 200, 0)
                label = f"{det['name']} ({det['score']:.2f})"
            else:
                color = (0, 0, 220)
                label = f"Unknown ({det['score']:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )


class CameraManager:
    """Manages active CameraWorker instances."""

    def __init__(self) -> None:
        self._workers: dict[int, CameraWorker] = {}
        self._lock = threading.Lock()

    def start_camera(self, camera_id: int, user_id: int, source: str) -> None:
        with self._lock:
            existing = self._workers.get(camera_id)
            if existing is not None:
                existing.start()
                return
            worker = CameraWorker(camera_id=camera_id, user_id=user_id, source=source)
            self._workers[camera_id] = worker
            worker.start()

    def stop_camera(self, camera_id: int) -> None:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is not None:
            worker.stop()

    def get_worker(self, camera_id: int) -> CameraWorker | None:
        with self._lock:
            return self._workers.get(camera_id)

    def reload_user(self, user_id: int) -> None:
        with self._lock:
            workers = [w for w in self._workers.values() if w.user_id == user_id]
        for w in workers:
            w.reload_embeddings()

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()


camera_manager = CameraManager()
