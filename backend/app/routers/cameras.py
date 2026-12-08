from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import get_settings
from app.database import get_db
from app.models import Camera, User
from app.schemas import CameraCreate, CameraResponse
from app.security import decrypt_rtsp_url, encrypt_rtsp_url, mask_rtsp_url
from app.services.camera_worker import camera_manager
from app.services.stream_validator import validate_stream

router = APIRouter(prefix="/cameras", tags=["cameras"])


def _to_camera_response(cam: Camera) -> CameraResponse:
    decrypted = decrypt_rtsp_url(cam.rtsp_url_encrypted)
    return CameraResponse(
        id=cam.id,
        name=cam.name,
        masked_url=mask_rtsp_url(decrypted),
        is_active=cam.is_active,
        created_at=cam.created_at,
    )


@router.post("", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
def add_camera(
    payload: CameraCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    ok, error_msg = validate_stream(payload.rtsp_url)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_msg,
        )

    cam = Camera(
        user_id=current_user.id,
        name=payload.name.strip(),
        rtsp_url_encrypted=encrypt_rtsp_url(payload.rtsp_url.strip()),
        is_active=False,
    )
    db.add(cam)
    db.commit()
    db.refresh(cam)
    return _to_camera_response(cam)


@router.get("", response_model=list[CameraResponse])
def list_cameras(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    cameras = (
        db.query(Camera)
        .filter(Camera.user_id == current_user.id)
        .order_by(Camera.id.asc())
        .all()
    )
    return [_to_camera_response(c) for c in cameras]


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    cam = (
        db.query(Camera)
        .filter(Camera.id == camera_id, Camera.user_id == current_user.id)
        .first()
    )
    if cam is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")

    camera_manager.stop_camera(cam.id)
    db.delete(cam)
    db.commit()


@router.post("/{camera_id}/start", response_model=CameraResponse)
def start_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    cam = (
        db.query(Camera)
        .filter(Camera.id == camera_id, Camera.user_id == current_user.id)
        .first()
    )
    if cam is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")

    source = decrypt_rtsp_url(cam.rtsp_url_encrypted)
    camera_manager.start_camera(cam.id, current_user.id, source)
    cam.is_active = True
    db.commit()
    db.refresh(cam)
    return _to_camera_response(cam)


@router.post("/{camera_id}/stop", response_model=CameraResponse)
def stop_camera(
    camera_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    cam = (
        db.query(Camera)
        .filter(Camera.id == camera_id, Camera.user_id == current_user.id)
        .first()
    )
    if cam is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")

    camera_manager.stop_camera(cam.id)
    cam.is_active = False
    db.commit()
    db.refresh(cam)
    return _to_camera_response(cam)


def _user_from_token_query(token: str, db: Session) -> User:
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
        user_id = int(payload.get("sub", ""))
    except (JWTError, ValueError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    return user


@router.get("/{camera_id}/stream")
def stream_camera(
    camera_id: int,
    token: str = Query(..., description="JWT token for <img> stream auth"),
    db: Session = Depends(get_db),
):
    user = _user_from_token_query(token, db)
    cam = (
        db.query(Camera)
        .filter(Camera.id == camera_id, Camera.user_id == user.id)
        .first()
    )
    if cam is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")

    worker = camera_manager.get_worker(cam.id)
    if worker is None:
        return Response("Camera stream is not running", status_code=status.HTTP_503_SERVICE_UNAVAILABLE)

    def mjpeg_generator():
        last_seq = 0
        while True:
            w = camera_manager.get_worker(cam.id)
            if w is None:
                break
            seq, jpg = w.wait_for_jpeg(last_seq, timeout=1.0)
            if seq != last_seq and jpg is not None:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )
