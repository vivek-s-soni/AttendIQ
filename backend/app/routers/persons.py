import os
import shutil
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import get_settings
from app.database import get_db
from app.models import FaceEmbedding, Person, User
from app.schemas import ImageEnrollResponse, ImageEnrollResult, PersonCreate, PersonResponse
from app.services.camera_worker import camera_manager
from app.services.face_engine import extract_single_face_embedding

router = APIRouter(prefix="/persons", tags=["persons"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("", response_model=PersonResponse, status_code=status.HTTP_201_CREATED)
def create_person(
    payload: PersonCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    person = Person(
        user_id=current_user.id,
        name=payload.name.strip(),
        employee_code=payload.employee_code.strip(),
    )
    db.add(person)
    db.commit()
    db.refresh(person)
    return PersonResponse(
        id=person.id,
        name=person.name,
        employee_code=person.employee_code,
        embedding_count=0,
        created_at=person.created_at,
    )


@router.get("", response_model=list[PersonResponse])
def list_persons(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rows = (
        db.query(Person, func.count(FaceEmbedding.id))
        .outerjoin(FaceEmbedding, FaceEmbedding.person_id == Person.id)
        .filter(Person.user_id == current_user.id)
        .group_by(Person.id)
        .order_by(Person.id.asc())
        .all()
    )
    return [
        PersonResponse(
            id=p.id,
            name=p.name,
            employee_code=p.employee_code,
            embedding_count=count,
            created_at=p.created_at,
        )
        for p, count in rows
    ]


@router.delete("/{person_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_person(
    person_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    person = (
        db.query(Person)
        .filter(Person.id == person_id, Person.user_id == current_user.id)
        .first()
    )
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")

    # Remove stored biometric face images from disk
    settings = get_settings()
    person_dir = os.path.join(settings.upload_dir, f"user_{current_user.id}", f"person_{person.id}")
    if os.path.isdir(person_dir):
        shutil.rmtree(person_dir, ignore_errors=True)

    db.delete(person)
    db.commit()
    camera_manager.reload_user(current_user.id)


@router.post("/{person_id}/images", response_model=ImageEnrollResponse)
async def upload_person_images(
    person_id: int,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    person = (
        db.query(Person)
        .filter(Person.id == person_id, Person.user_id == current_user.id)
        .first()
    )
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")

    settings = get_settings()
    person_dir = os.path.join(settings.upload_dir, f"user_{current_user.id}", f"person_{person.id}")
    os.makedirs(person_dir, exist_ok=True)

    results: list[ImageEnrollResult] = []

    for upload in files:
        filename = upload.filename or "image.jpg"
        ext = os.path.splitext(filename)[1].lower()

        if ext not in ALLOWED_EXTENSIONS or (
            upload.content_type and upload.content_type.lower() not in ALLOWED_CONTENT_TYPES
        ):
            results.append(ImageEnrollResult(filename=filename, success=False, message="Unsupported file type."))
            continue

        data = await upload.read()
        if len(data) == 0:
            results.append(ImageEnrollResult(filename=filename, success=False, message="Empty file."))
            continue
        if len(data) > MAX_IMAGE_BYTES:
            results.append(ImageEnrollResult(filename=filename, success=False, message="File exceeds 10 MB limit."))
            continue

        embedding, msg = extract_single_face_embedding(data)
        if embedding is None:
            results.append(ImageEnrollResult(filename=filename, success=False, message=msg))
            continue

        stored_name = f"{uuid.uuid4().hex}{ext}"
        stored_path = os.path.join(person_dir, stored_name)
        with open(stored_path, "wb") as f:
            f.write(data)

        db.add(
            FaceEmbedding(
                person_id=person.id,
                embedding=embedding,
                image_path=stored_path,
            )
        )
        results.append(ImageEnrollResult(filename=filename, success=True, message="Face enrolled."))

    db.commit()
    camera_manager.reload_user(current_user.id)

    total = db.query(FaceEmbedding).filter(FaceEmbedding.person_id == person.id).count()
    return ImageEnrollResponse(person_id=person.id, results=results, total_embeddings=total)
