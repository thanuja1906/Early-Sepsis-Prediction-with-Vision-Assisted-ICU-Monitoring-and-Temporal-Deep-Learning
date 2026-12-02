
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "vision" / "face_landmarker.task"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not access webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Starting facial skin-region extraction.")
print("Press Q to stop.")

start_time = time.perf_counter()

def extract_roi(frame, x1, y1, x2, y2, label):
    height, width = frame.shape[:2]

    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    # OpenCV stores images in BGR order.
    mean_bgr = roi.mean(axis=(0, 1))
    mean_rgb = mean_bgr[::-1]

    cv2.rectangle(
        frame, (x1, y1), (x2, y2),
        (0, 255, 0), 2
    )

    cv2.putText(
        frame, label, (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (0, 255, 0), 1
    )

    return mean_rgb


try:
    with FaceLandmarker.create_from_options(options) as landmarker:

        while True:
            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable.")
                break

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            results = landmarker.detect_for_video(
                mp_image, timestamp_ms
            )

            if results.face_landmarks:

                landmarks = results.face_landmarks[0]

                xs = [int(p.x * width) for p in landmarks]
                ys = [int(p.y * height) for p in landmarks]

                x_min = max(0, min(xs))
                x_max = min(width, max(xs))
                y_min = max(0, min(ys))
                y_max = min(height, max(ys))

                face_width = x_max - x_min
                face_height = y_max - y_min

                # Approximate regions within the face bounding box.
                forehead = extract_roi(
                    frame,
                    x_min + int(0.25 * face_width),
                    y_min + int(0.12 * face_height),
                    x_min + int(0.75 * face_width),
                    y_min + int(0.32 * face_height),
                    "Forehead"
                )

                left_cheek = extract_roi(
                    frame,
                    x_min + int(0.15 * face_width),
                    y_min + int(0.42 * face_height),
                    x_min + int(0.43 * face_width),
                    y_min + int(0.65 * face_height),
                    "Left cheek"
                )

                right_cheek = extract_roi(
                    frame,
                    x_min + int(0.57 * face_width),
                    y_min + int(0.42 * face_height),
                    x_min + int(0.85 * face_width),
                    y_min + int(0.65 * face_height),
                    "Right cheek"
                )

                print_values = [
                    ("Forehead", forehead),
                    ("Left cheek", left_cheek),
                    ("Right cheek", right_cheek)
                ]

                for name, values in print_values:
                    if values is not None:
                        text = (
                            f"{name} RGB: "
                            f"{values[0]:.1f}, "
                            f"{values[1]:.1f}, "
                            f"{values[2]:.1f}"
                        )
                        print(text)

            else:
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "Facial Skin Region Extraction",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Skin-region extraction stopped.")
