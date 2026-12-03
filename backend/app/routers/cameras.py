from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import get_db
from app.models import Camera, User
from app.schemas import CameraCreate, CameraResponse
from app.security import decrypt_rtsp_url, encrypt_rtsp_url, mask_rtsp_url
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

    db.delete(cam)
    db.commit()
