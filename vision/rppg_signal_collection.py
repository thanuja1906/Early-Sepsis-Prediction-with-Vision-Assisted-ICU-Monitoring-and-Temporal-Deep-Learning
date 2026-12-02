
from pathlib import Path
import csv
import time

import cv2
import mediapipe as mp
import numpy as np


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "vision" / "face_landmarker.task"

OUTPUT_DIR = PROJECT_ROOT / "vision" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "rppg_rgb_signal.csv"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")


# ==========================================
# 2. MEDIAPIPE INITIALIZATION
# ==========================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.6,
    min_face_presence_confidence=0.6,
    min_tracking_confidence=0.6
)


# ==========================================
# 3. CAMERA INITIALIZATION
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not access webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("=" * 55)
print("CONTINUOUS rPPG RGB SIGNAL COLLECTION")
print("=" * 55)
print("Sit still and face the camera.")
print("Keep lighting stable.")
print("Collect for at least 60 seconds.")
print("Press Q to stop.")
print()


# ==========================================
# 4. RGB EXTRACTION FUNCTION
# ==========================================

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

    # Convert average BGR to RGB.
    mean_bgr = roi.mean(axis=(0, 1))
    mean_rgb = mean_bgr[::-1]

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1
    )

    return mean_rgb


# ==========================================
# 5. SIGNAL STORAGE
# ==========================================

signal_rows = []

start_time = time.perf_counter()
previous_timestamp_ms = -1

frame_index = 0


# ==========================================
# 6. CONTINUOUS SIGNAL COLLECTION
# ==========================================

try:

    with FaceLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read camera frame.")
                break

            height, width = frame.shape[:2]

            elapsed = time.perf_counter() - start_time

            timestamp_ms = int(elapsed * 1000)

            # MediaPipe video timestamps must increase.
            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp_ms + 1
            )

            previous_timestamp_ms = timestamp_ms

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            face_detected = False

            if results.face_landmarks:

                face_detected = True

                landmarks = results.face_landmarks[0]

                xs = [
                    int(point.x * width)
                    for point in landmarks
                ]

                ys = [
                    int(point.y * height)
                    for point in landmarks
                ]

                x_min = max(0, min(xs))
                x_max = min(width, max(xs))

                y_min = max(0, min(ys))
                y_max = min(height, max(ys))

                face_width = x_max - x_min
                face_height = y_max - y_min

                # Approximate forehead region.
                forehead = extract_roi(
                    frame,
                    x_min + int(0.25 * face_width),
                    y_min + int(0.12 * face_height),
                    x_min + int(0.75 * face_width),
                    y_min + int(0.32 * face_height),
                    "Forehead"
                )

                # Approximate left cheek region.
                left_cheek = extract_roi(
                    frame,
                    x_min + int(0.15 * face_width),
                    y_min + int(0.42 * face_height),
                    x_min + int(0.43 * face_width),
                    y_min + int(0.65 * face_height),
                    "Left cheek"
                )

                # Approximate right cheek region.
                right_cheek = extract_roi(
                    frame,
                    x_min + int(0.57 * face_width),
                    y_min + int(0.42 * face_height),
                    x_min + int(0.85 * face_width),
                    y_min + int(0.65 * face_height),
                    "Right cheek"
                )

                # Save only frames where all three regions exist.
                if (
                    forehead is not None
                    and left_cheek is not None
                    and right_cheek is not None
                ):

                    signal_rows.append({

                        "timestamp_seconds": elapsed,

                        "timestamp_ms": timestamp_ms,

                        "frame_index": frame_index,

                        "forehead_R": float(forehead[0]),
                        "forehead_G": float(forehead[1]),
                        "forehead_B": float(forehead[2]),

                        "left_cheek_R": float(left_cheek[0]),
                        "left_cheek_G": float(left_cheek[1]),
                        "left_cheek_B": float(left_cheek[2]),

                        "right_cheek_R": float(right_cheek[0]),
                        "right_cheek_G": float(right_cheek[1]),
                        "right_cheek_B": float(right_cheek[2])

                    })

            # Display collection information.
            status = (
                "Face detected"
                if face_detected
                else "No face detected"
            )

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if face_detected else (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {len(signal_rows)}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Time: {elapsed:.1f} seconds",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Continuous rPPG Signal Collection",
                frame
            )

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


finally:

    camera.release()
    cv2.destroyAllWindows()


# ==========================================
# 7. SAVE RGB SIGNAL DATA
# ==========================================

fieldnames = [
    "timestamp_seconds",
    "timestamp_ms",
    "frame_index",

    "forehead_R",
    "forehead_G",
    "forehead_B",

    "left_cheek_R",
    "left_cheek_G",
    "left_cheek_B",

    "right_cheek_R",
    "right_cheek_G",
    "right_cheek_B"
]

with open(
    OUTPUT_FILE,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(signal_rows)


# ==========================================
# 8. COLLECTION SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("RGB SIGNAL COLLECTION SUMMARY")
print("=" * 55)

print("Total camera frames:", frame_index)
print("Valid RGB samples:", len(signal_rows))

if len(signal_rows) >= 2:

    timestamps = np.array([
        row["timestamp_seconds"]
        for row in signal_rows
    ])

    duration = timestamps[-1] - timestamps[0]

    intervals = np.diff(timestamps)

    mean_interval = np.mean(intervals)

    sampling_rate = (
        1.0 / mean_interval
        if mean_interval > 0 else 0
    )

    print("Signal duration:", round(duration, 2), "seconds")

    print(
        "Average sampling rate:",
        round(sampling_rate, 2),
        "samples/second"
    )

    print(
        "Mean frame interval:",
        round(mean_interval, 4),
        "seconds"
    )

    print(
        "Longest sampling gap:",
        round(np.max(intervals), 4),
        "seconds"
    )

else:

    print("Not enough valid samples for signal analysis.")

print("\nSaved file:", OUTPUT_FILE)
print("Signal collection completed.")
