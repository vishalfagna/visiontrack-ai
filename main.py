import cv2
import torch
import time
import base64
import numpy as np

from collections import Counter
from threading import Lock
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI(
    title="VisionTrack AI",
    description="Intelligent Computer Vision API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["*"],
    allow_headers=["*"]
)

device = "mps" if torch.backends.mps.is_available() else "cpu"

model = YOLO("yolo11n.pt")
model_lock = Lock()


@app.get("/")
def home():
    return {
        "project": "VisionTrack AI",
        "status": "Running",
        "device": device,
        "model": "YOLO11n"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "gpu_available": torch.backends.mps.is_available()
    }


@app.post("/detect")
def detect(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPG, PNG or WEBP image."
        )

    contents = file.file.read(10 * 1024 * 1024 + 1)

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB."
        )

    array = np.frombuffer(contents, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image."
        )

    start = time.perf_counter()

    with model_lock:
        results = model.predict(
            frame,
            conf=0.5,
            device=device,
            verbose=False
        )

        result = results[0]
        annotated = result.plot()

    elapsed = time.perf_counter() - start

    detections = []
    counts = Counter()

    for box in result.boxes:
        cls = int(box.cls.item())
        name = model.names[cls]
        confidence = float(box.conf.item())

        counts[name] += 1

        detections.append({
            "object": name,
            "confidence": round(confidence * 100, 2),
            "bounding_box": box.xyxy[0].cpu().tolist()
        })

    success, buffer = cv2.imencode(".jpg", annotated)

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Image encoding failed."
        )

    encoded_image = base64.b64encode(
        buffer.tobytes()
    ).decode("utf-8")

    return {
        "status": "success",
        "total_objects": len(detections),
        "processing_time_ms": round(elapsed * 1000, 2),
        "device": device,
        "object_counts": dict(counts),
        "detections": detections,
        "image": encoded_image
    }
from fastapi.responses import StreamingResponse
from threading import Event

camera_stop = Event()
camera_lock = Lock()


def generate_frames():

    if not camera_lock.acquire(blocking=False):
        return

    cap = None

    try:
        camera_stop.clear()

        tracking_model = YOLO("yolo11n.pt")
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            return

        previous_sides = {}
        counted = set()
        unique_ids = set()

        up_count = 0
        down_count = 0

        while not camera_stop.is_set():

            start = time.perf_counter()

            success, frame = cap.read()

            if not success:
                break

            height, width = frame.shape[:2]
            line_y = height // 2

            results = tracking_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.5,
                device=device,
                verbose=False
            )

            result = results[0]
            annotated = result.plot()

            current_count = len(result.boxes)

            if result.boxes.id is not None:

                boxes = result.boxes.xyxy.cpu().tolist()
                ids = result.boxes.id.int().cpu().tolist()

                for box, track_id in zip(boxes, ids):

                    unique_ids.add(track_id)

                    x1, y1, x2, y2 = map(int, box)

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    cv2.circle(
                        annotated,
                        (cx, cy),
                        5,
                        (0, 255, 255),
                        -1
                    )

                    if cy < line_y - 15:
                        side = "above"

                    elif cy > line_y + 15:
                        side = "below"

                    else:
                        continue

                    previous = previous_sides.get(track_id)

                    if previous == "above" and side == "below":

                        key = (track_id, "down")

                        if key not in counted:
                            down_count += 1
                            counted.add(key)

                    elif previous == "below" and side == "above":

                        key = (track_id, "up")

                        if key not in counted:
                            up_count += 1
                            counted.add(key)

                    previous_sides[track_id] = side

            cv2.line(
                annotated,
                (0, line_y),
                (width, line_y),
                (0, 0, 255),
                3
            )

            elapsed = time.perf_counter() - start
            fps = 1 / max(elapsed, 0.000001)

            metrics = [
                "VISIONTRACK AI - LIVE",
                f"FPS: {fps:.1f}",
                f"Frame time: {elapsed * 1000:.1f} ms",
                f"Current objects: {current_count}",
                f"Unique track IDs: {len(unique_ids)}",
                f"UP: {up_count}",
                f"DOWN: {down_count}",
                f"Total counted: {up_count + down_count}"
            ]

            cv2.rectangle(
                annotated,
                (5, 5),
                (330, 230),
                (0, 0, 0),
                -1
            )

            for i, text in enumerate(metrics):

                cv2.putText(
                    annotated,
                    text,
                    (15, 25 + i * 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            success, buffer = cv2.imencode(
                ".jpg", annotated
            )

            if not success:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    finally:

        if cap is not None:
            cap.release()

        camera_lock.release()


@app.get("/webcam")
def webcam():

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.post("/webcam/stop")
def stop_webcam():

    camera_stop.set()

    return {"status": "stopping"}
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from fastapi.responses import FileResponse
from video_processor import process_video

VIDEO_DIR = Path("processed_videos")
VIDEO_DIR.mkdir(exist_ok=True)

video_jobs = {}
video_executor = ThreadPoolExecutor(max_workers=1)


def run_video_job(job_id, input_path, output_path):

    try:

        video_jobs[job_id]["status"] = "processing"

        def update_progress(value):
            video_jobs[job_id]["progress"] = value

        result = process_video(
            input_path,
            output_path,
            update_progress
        )

        video_jobs[job_id].update({
            "status": "completed",
            "progress": 100,
            "result": result
        })

    except Exception as exc:

        video_jobs[job_id].update({
            "status": "failed",
            "error": str(exc)
        })

    finally:

        input_path.unlink(missing_ok=True)

        Path(
            str(output_path) + ".avi"
        ).unlink(missing_ok=True)


@app.post("/video/upload")
def upload_video(file: UploadFile = File(...)):

    extension = Path(
        file.filename or ""
    ).suffix.lower()

    if extension not in [".mp4", ".mov", ".avi"]:

        raise HTTPException(
            status_code=400,
            detail="Upload an MP4, MOV or AVI video."
        )

    job_id = uuid4().hex

    input_path = VIDEO_DIR / f"{job_id}{extension}"
    output_path = VIDEO_DIR / f"{job_id}_result.mp4"

    max_size = 100 * 1024 * 1024
    total_size = 0

    try:

        with open(input_path, "wb") as target:

            while True:

                chunk = file.file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > max_size:

                    raise HTTPException(
                        status_code=413,
                        detail="Maximum video size is 100 MB."
                    )

                target.write(chunk)

    except Exception:

        input_path.unlink(missing_ok=True)
        raise

    video_jobs[job_id] = {
        "status": "queued",
        "progress": 0
    }

    video_executor.submit(
        run_video_job,
        job_id,
        input_path,
        output_path
    )

    return {"job_id": job_id}


@app.get("/video/status/{job_id}")
def video_status(job_id: str):

    if job_id not in video_jobs:

        raise HTTPException(
            status_code=404,
            detail="Video job not found."
        )

    return video_jobs[job_id]


@app.get("/video/result/{job_id}")
def video_result(job_id: str):

    job = video_jobs.get(job_id)

    if not job or job["status"] != "completed":

        raise HTTPException(
            status_code=404,
            detail="Processed video unavailable."
        )

    path = VIDEO_DIR / f"{job_id}_result.mp4"

    return FileResponse(
        path,
        media_type="video/mp4"
    )


@app.get("/video/download/{job_id}")
def download_video(job_id: str):

    job = video_jobs.get(job_id)

    if not job or job["status"] != "completed":

        raise HTTPException(
            status_code=404,
            detail="Processed video unavailable."
        )

    return FileResponse(
        VIDEO_DIR / f"{job_id}_result.mp4",
        media_type="video/mp4",
        filename="visiontrack-result.mp4"
    )
