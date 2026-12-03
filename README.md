# AttendIQ — CCTV Face-Recognition Attendance System

AttendIQ is a multi-tenant CCTV face-recognition attendance system built with **FastAPI**, **PostgreSQL + pgvector**, **InsightFace (`buffalo_l`)**, **OpenCV**, and **React**.

## User Flow
1. **Sign up / Log in** (`JWT` + `bcrypt`).
2. **Add CCTV Camera** (RTSP URL, webcam index `0`, or local video file): validated with OpenCV by grabbing a frame; RTSP URLs are encrypted at rest with **Fernet**.
3. **Add Person & Enroll Faces**: create a person (name + employee/roll code) and upload 5–10 images (or capture via browser webcam). Images with 0 or multiple faces are rejected.
4. **Live Stream & Attendance**: start the camera worker to stream annotated MJPEG video (`green` = matched, `red` = Unknown), automatically mark attendance (`first_seen` / `last_seen` throttled every 30s, 2-frame debounce), receive live WebSocket updates, and export CSV.

## Environment Variables (`backend/.env`)
Copy `backend/.env.example` to `backend/.env` and configure:
- `DATABASE_URL`: PostgreSQL connection string (e.g. `postgresql+psycopg://postgres:postgres@localhost:5432/attendiq`)
- `JWT_SECRET_KEY`: secret key for signing JWT tokens
- `FERNET_KEY`: Fernet key for encrypting RTSP URLs (`python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`)
- `FACE_SIMILARITY_THRESHOLD`: cosine similarity threshold (default `0.45`)
- `UPLOAD_DIR`: folder for enrolled face images (default `uploads`)

## Setup & Run

### 1. Backend (FastAPI + PostgreSQL/pgvector)
```bash
cd backend
pip install -r requirements.txt
cp .env.example .env   # edit with your DB, JWT_SECRET_KEY, and FERNET_KEY
alembic upgrade head
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

### 3. Run Tests
```bash
cd backend
pytest
```
