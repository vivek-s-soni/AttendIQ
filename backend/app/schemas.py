from datetime import date, datetime
from pydantic import BaseModel, EmailStr, Field


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: int
    name: str
    email: EmailStr
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class CameraCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    rtsp_url: str = Field(..., min_length=1, max_length=512)


class CameraResponse(BaseModel):
    id: int
    name: str
    masked_url: str
    is_active: bool
    created_at: datetime


class PersonCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    employee_code: str = Field(..., min_length=1, max_length=64)


class PersonResponse(BaseModel):
    id: int
    name: str
    employee_code: str
    embedding_count: int = 0
    created_at: datetime


class ImageEnrollResult(BaseModel):
    filename: str
    success: bool
    message: str


class ImageEnrollResponse(BaseModel):
    person_id: int
    results: list[ImageEnrollResult]
    total_embeddings: int


class AttendanceResponse(BaseModel):
    id: int
    person_id: int
    person_name: str
    employee_code: str
    camera_id: int
    camera_name: str
    date: date
    first_seen: datetime
    last_seen: datetime
    status: str
