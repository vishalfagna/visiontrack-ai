import cv2
import torch
import time
import subprocess
import imageio_ffmpeg

from collections import Counter
from ultralytics import YOLO

device = "mps" if torch.backends.mps.is_available() else "cpu"


def process_video(input_path, output_path, progress):

    model = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video.")

    writer = None
    raw_output = str(output_path) + ".avi"

    unique_ids = set()
    object_counts = Counter()
    previous_sides = {}
    counted = set()

    up_counts = Counter()
    down_counts = Counter()

    processed_frames = 0
    start_time = time.perf_counter()

    try:

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = cv2.VideoWriter(
            raw_output,
            cv2.VideoWriter_fourcc(*"MJPG"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Video writer failed.")

        line_y = height // 2

        while True:

            success, frame = cap.read()

            if not success:
                break

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.5,
                device=device,
                imgsz=640,
                verbose=False
            )

            result = results[0]
            annotated = result.plot()

            if result.boxes.id is not None:

                boxes = result.boxes.xyxy.cpu().tolist()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()

                for box, track_id, cls in zip(
                    boxes, ids, classes
                ):

                    name = model.names[cls]

                    if track_id not in unique_ids:
                        unique_ids.add(track_id)
                        object_counts[name] += 1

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
                            down_counts[name] += 1
                            counted.add(key)

                    elif previous == "below" and side == "above":

                        key = (track_id, "up")

                        if key not in counted:
                            up_counts[name] += 1
                            counted.add(key)

                    previous_sides[track_id] = side

            cv2.line(
                annotated,
                (0, line_y),
                (width, line_y),
                (0, 0, 255),
                3
            )

            metrics = [
                "VISIONTRACK AI",
                f"Unique IDs: {len(unique_ids)}",
                f"UP: {sum(up_counts.values())}",
                f"DOWN: {sum(down_counts.values())}"
            ]

            cv2.rectangle(
                annotated,
                (5, 5),
                (300, 125),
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

            writer.write(annotated)

            processed_frames += 1

            if total_frames > 0:
                progress(
                    min(
                        95,
                        int(processed_frames / total_frames * 95)
                    )
                )

    finally:

        cap.release()

        if writer is not None:
            writer.release()

    if processed_frames == 0:
        raise ValueError("No readable video frames.")

    progress(96)

    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i", raw_output,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-movflags", "+faststart",
            str(output_path)
        ],
        check=True,
        capture_output=True
    )

    import os
    os.remove(raw_output)

    elapsed = time.perf_counter() - start_time

    return {
        "total_objects": len(unique_ids),
        "object_counts": dict(object_counts),
        "up_counts": dict(up_counts),
        "down_counts": dict(down_counts),
        "total_crossings": (
            sum(up_counts.values()) +
            sum(down_counts.values())
        ),
        "processed_frames": processed_frames,
        "processing_time": round(elapsed, 2),
        "average_fps": round(
            processed_frames / max(elapsed, 0.001), 2
        ),
        "device": device
    }
