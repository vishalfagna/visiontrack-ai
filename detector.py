import cv2
import torch
import time
from collections import Counter
from ultralytics import YOLO

device = "mps" if torch.backends.mps.is_available() else "cpu"

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to access webcam.")
    exit()

previous_sides = {}
counted_crossings = set()
unique_objects = set()

up_counts = Counter()
down_counts = Counter()

print(f"VisionTrack AI running on: {device}")

try:
    while True:
        start_time = time.perf_counter()

        success, frame = cap.read()

        if not success:
            break

        height, width = frame.shape[:2]
        line_y = height // 2
        margin = 15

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
        annotated_frame = result.plot()

        current_count = 0

        if result.boxes is not None:
            current_count = len(result.boxes)

            if result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().tolist()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()

                for box, track_id, cls in zip(
                    boxes, ids, classes
                ):
                    x1, y1, x2, y2 = map(int, box)

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    name = model.names[cls]
                    unique_objects.add(track_id)

                    cv2.circle(
                        annotated_frame,
                        (cx, cy), 5,
                        (0, 255, 255), -1
                    )

                    if cy < line_y - margin:
                        side = "above"
                    elif cy > line_y + margin:
                        side = "below"
                    else:
                        continue

                    previous = previous_sides.get(track_id)

                    if previous == "above" and side == "below":
                        key = (track_id, "down")

                        if key not in counted_crossings:
                            down_counts[name] += 1
                            counted_crossings.add(key)

                    elif previous == "below" and side == "above":
                        key = (track_id, "up")

                        if key not in counted_crossings:
                            up_counts[name] += 1
                            counted_crossings.add(key)

                    previous_sides[track_id] = side

        cv2.line(
            annotated_frame,
            (0, line_y),
            (width, line_y),
            (0, 0, 255), 3
        )

        elapsed = time.perf_counter() - start_time
        fps = 1 / max(elapsed, 0.000001)

        total_up = sum(up_counts.values())
        total_down = sum(down_counts.values())

        metrics = [
            "VISIONTRACK AI",
            f"FPS: {fps:.1f}",
            f"Frame time: {elapsed * 1000:.1f} ms",
            f"Current objects: {current_count}",
            f"Unique track IDs: {len(unique_objects)}",
            f"UP: {total_up}",
            f"DOWN: {total_down}",
            f"Total counted: {total_up + total_down}"
        ]

        cv2.rectangle(
            annotated_frame,
            (5, 5), (330, 230),
            (0, 0, 0), -1
        )

        for i, text in enumerate(metrics):
            cv2.putText(
                annotated_frame,
                text,
                (15, 25 + i * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("VisionTrack AI - Counting", annotated_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            previous_sides.clear()
            counted_crossings.clear()
            unique_objects.clear()
            up_counts.clear()
            down_counts.clear()

finally:
    cap.release()
    cv2.destroyAllWindows()

    print("\nFINAL COUNTING REPORT")
    print("Up:", dict(up_counts))
    print("Down:", dict(down_counts))
    print("Total:", sum(up_counts.values()) +
          sum(down_counts.values()))
