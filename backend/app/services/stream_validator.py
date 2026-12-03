import os

# Must be set before importing cv2 so FFmpeg uses TCP for RTSP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2


def validate_stream(source: str) -> tuple[bool, str]:
    """
    Open the RTSP URL (or webcam index / local video file) with OpenCV
    and grab one frame to verify it is reachable.
    """
    src = source.strip()
    if not src:
        return False, "Stream URL cannot be empty."

    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    elif src.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(src)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        if not cap.isOpened():
            return False, "Could not open stream. Check the URL, credentials, and network."
        ret, frame = cap.read()
        if not ret or frame is None:
            return False, "Connected to stream, but failed to grab a video frame."
        return True, "OK"
    finally:
        cap.release()
