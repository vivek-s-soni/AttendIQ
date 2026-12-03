from datetime import date, datetime, timezone

from sqlalchemy.orm import Session

from app.models import Attendance


def upsert_attendance(
    db: Session,
    person_id: int,
    camera_id: int,
    seen_at: datetime | None = None,
    min_update_interval_seconds: int = 30,
) -> tuple[Attendance, bool]:
    """
    Insert an attendance row on the first detection of the day (first_seen),
    or update last_seen at most once every `min_update_interval_seconds`.
    Returns (record, was_updated_or_created).
    """
    now = seen_at or datetime.now(timezone.utc)
    today: date = now.date()

    existing = (
        db.query(Attendance)
        .filter(Attendance.person_id == person_id, Attendance.date == today)
        .first()
    )

    if existing is None:
        record = Attendance(
            person_id=person_id,
            camera_id=camera_id,
            date=today,
            first_seen=now,
            last_seen=now,
            status="Present",
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record, True

    elapsed = (now - existing.last_seen).total_seconds()
    if elapsed >= min_update_interval_seconds:
        existing.last_seen = now
        existing.camera_id = camera_id
        db.commit()
        db.refresh(existing)
        return existing, True

    return existing, False
