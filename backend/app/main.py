import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import SessionLocal
from app.models import Camera
from app.routers import attendance, auth, cameras, persons
from app.security import decrypt_rtsp_url
from app.services.camera_worker import camera_manager
from app.services.ws_manager import ws_manager

logger = logging.getLogger("attendiq.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ws_manager.set_loop(asyncio.get_running_loop())
    db = SessionLocal()
    try:
        active_cameras = db.query(Camera).filter(Camera.is_active.is_(True)).all()
        for cam in active_cameras:
            try:
                source = decrypt_rtsp_url(cam.rtsp_url_encrypted)
                camera_manager.start_camera(cam.id, cam.user_id, source)
            except Exception:
                logger.exception("Failed to resume active camera %d", cam.id)
    except Exception:
        logger.warning("Could not query active cameras on startup", exc_info=True)
    finally:
        db.close()
    yield
    camera_manager.stop_all()


app = FastAPI(title="AttendIQ API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(cameras.router)
app.include_router(persons.router)
app.include_router(attendance.router)


@app.get("/health")
def health():
    return {"status": "ok"}
