from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.auth import create_access_token, hash_password, verify_password
from app.models import Attendance, Camera, Person, User
from app.services.attendance_service import upsert_attendance
from app.services.face_engine import extract_single_face_embedding, match_embedding


def test_password_hash_and_jwt():
    hashed = hash_password("supersecret123")
    assert hashed != "supersecret123"
    assert verify_password("supersecret123", hashed) is True
    assert verify_password("wrong", hashed) is False
    token = create_access_token(42)
    assert isinstance(token, str) and len(token) > 10


def _dummy_jpeg_bytes() -> bytes:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_enrollment_rejects_zero_and_multiple_faces():
    raw = _dummy_jpeg_bytes()

    with patch("app.services.face_engine.get_face_app") as mock_get_app:
        mock_get_app.return_value.get.return_value = []
        emb, msg = extract_single_face_embedding(raw)
        assert emb is None
        assert "No face" in msg

        mock_get_app.return_value.get.return_value = [SimpleNamespace(), SimpleNamespace()]
        emb, msg = extract_single_face_embedding(raw)
        assert emb is None
        assert "Multiple faces" in msg

        vec = np.ones(512, dtype=np.float32)
        mock_get_app.return_value.get.return_value = [SimpleNamespace(normed_embedding=vec)]
        emb, msg = extract_single_face_embedding(raw)
        assert emb is not None and len(emb) == 512
        assert msg == "OK"


def test_matching_logic():
    alice_vec = np.zeros(512, dtype=np.float32)
    alice_vec[0] = 1.0
    known = [(1, "Alice", np.stack([alice_vec], axis=0))]

    pid, name, score = match_embedding(alice_vec, known, threshold=0.45)
    assert pid == 1 and name == "Alice" and score > 0.99

    stranger_vec = np.zeros(512, dtype=np.float32)
    stranger_vec[1] = 1.0
    pid, name, score = match_embedding(stranger_vec, known, threshold=0.45)
    assert pid is None and name == "Unknown"


def test_attendance_upsert_no_duplicates_per_day():
    engine = create_engine("sqlite:///:memory:")
    for tbl in (User.__table__, Camera.__table__, Person.__table__, Attendance.__table__):
        tbl.create(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    user = User(name="Admin", email="admin@example.com", password_hash="x")
    db.add(user)
    db.flush()
    cam = Camera(user_id=user.id, name="Gate", rtsp_url_encrypted="enc")
    person = Person(user_id=user.id, name="Alice", employee_code="E001")
    db.add_all([cam, person])
    db.commit()

    t0 = datetime(2026, 12, 3, 9, 0, 0, tzinfo=timezone.utc)
    rec1, changed1 = upsert_attendance(db, person.id, cam.id, seen_at=t0, min_update_interval_seconds=30)
    assert changed1 is True
    assert rec1.first_seen == t0 and rec1.last_seen == t0

    # Within 30s -> should not update
    rec2, changed2 = upsert_attendance(db, person.id, cam.id, seen_at=t0 + timedelta(seconds=10), min_update_interval_seconds=30)
    assert changed2 is False
    assert rec2.id == rec1.id

    # After 30s -> updates last_seen on the same row
    t2 = t0 + timedelta(seconds=45)
    rec3, changed3 = upsert_attendance(db, person.id, cam.id, seen_at=t2, min_update_interval_seconds=30)
    assert changed3 is True
    assert rec3.id == rec1.id
    assert rec3.last_seen == t2
    assert db.query(Attendance).count() == 1
    db.close()
