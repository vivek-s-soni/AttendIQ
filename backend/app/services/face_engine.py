import threading

import cv2
import numpy as np
from insightface.app import FaceAnalysis

_face_app: FaceAnalysis | None = None
_face_lock = threading.Lock()


def get_face_app() -> FaceAnalysis:
    """Lazy-load InsightFace buffalo_l once per process (detection + recognition only)."""
    global _face_app
    if _face_app is None:
        with _face_lock:
            if _face_app is None:
                app = FaceAnalysis(
                    name="buffalo_l",
                    providers=["CPUExecutionProvider"],
                    allowed_modules=["detection", "recognition"],
                )
                app.prepare(ctx_id=-1, det_size=(640, 640))
                _face_app = app
    return _face_app


def normalize_embedding(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr


def extract_single_face_embedding(image_bytes: bytes) -> tuple[list[float] | None, str]:
    """
    Decode image bytes, detect faces, and return a 512-d normalized embedding
    only if exactly one face is present.
    """
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None, "Invalid or corrupted image file."

    faces = get_face_app().get(img)
    if len(faces) == 0:
        return None, "No face detected in image."
    if len(faces) > 1:
        return None, f"Multiple faces detected ({len(faces)}); upload an image with a single face."

    face = faces[0]
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = face.embedding
    emb = normalize_embedding(emb)
    return emb.tolist(), "OK"


def match_embedding(
    query_emb: np.ndarray,
    known_embeddings: list[tuple[int, str, np.ndarray]],
    threshold: float,
) -> tuple[int | None, str, float]:
    """
    Match a 512-d normalized embedding against [(person_id, name, emb_matrix), ...].
    Returns (person_id, name, best_score) or (None, 'Unknown', best_score).
    """
    if not known_embeddings:
        return None, "Unknown", 0.0

    q = normalize_embedding(query_emb)
    best_id: int | None = None
    best_name = "Unknown"
    best_score = -1.0

    for person_id, name, embs in known_embeddings:
        sims = embs @ q
        score = float(np.max(sims))
        if score > best_score:
            best_score = score
            best_id = person_id
            best_name = name

    if best_score >= threshold and best_id is not None:
        return best_id, best_name, best_score
    return None, "Unknown", max(best_score, 0.0)
