import csv
import io
from datetime import date

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import get_settings
from app.database import get_db
from app.models import Attendance, Camera, Person, User
from app.schemas import AttendanceResponse
from app.services.ws_manager import ws_manager

router = APIRouter(tags=["attendance"])


def _query_attendance(
    db: Session,
    user_id: int,
    target_date: date | None = None,
    person_id: int | None = None,
    camera_id: int | None = None,
):
    q = (
        db.query(Attendance, Person, Camera)
        .join(Person, Attendance.person_id == Person.id)
        .join(Camera, Attendance.camera_id == Camera.id)
        .filter(Person.user_id == user_id)
    )
    if target_date is not None:
        q = q.filter(Attendance.date == target_date)
    if person_id is not None:
        q = q.filter(Attendance.person_id == person_id)
    if camera_id is not None:
        q = q.filter(Attendance.camera_id == camera_id)

    return q.order_by(Attendance.date.desc(), Attendance.last_seen.desc()).all()


@router.get("/attendance", response_model=list[AttendanceResponse])
def list_attendance(
    date_filter: date | None = Query(default=None, alias="date"),
    person_id: int | None = Query(default=None),
    camera_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rows = _query_attendance(db, current_user.id, date_filter, person_id, camera_id)
    return [
        AttendanceResponse(
            id=att.id,
            person_id=person.id,
            person_name=person.name,
            employee_code=person.employee_code,
            camera_id=cam.id,
            camera_name=cam.name,
            date=att.date,
            first_seen=att.first_seen,
            last_seen=att.last_seen,
            status=att.status,
        )
        for att, person, cam in rows
    ]


@router.get("/attendance/export")
def export_attendance_csv(
    date_filter: date | None = Query(default=None, alias="date"),
    person_id: int | None = Query(default=None),
    camera_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rows = _query_attendance(db, current_user.id, date_filter, person_id, camera_id)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Date", "Name", "Employee Code", "Camera", "First Seen", "Last Seen", "Status"])
    for att, person, cam in rows:
        writer.writerow([
            att.date.isoformat(),
            person.name,
            person.employee_code,
            cam.name,
            att.first_seen.isoformat(),
            att.last_seen.isoformat(),
            att.status,
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=attendance.csv"},
    )


@router.websocket("/ws/attendance")
async def attendance_ws(websocket: WebSocket, token: str = Query(...)):
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
        user_id = int(payload.get("sub", ""))
    except (JWTError, ValueError):
        await websocket.close(code=1008)
        return

    await ws_manager.connect(user_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(user_id, websocket)
