
from pathlib import Path
import time

import cv2
import mediapipe as mp


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "vision" / "face_landmarker.task"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Face Landmarker model not found: {MODEL_PATH}"
    )


# ==========================================
# 2. INITIALIZE MEDIAPIPE TASKS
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
# 3. START WEBCAM
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not access webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Face Landmarker initialized.")
print("Press Q to close the camera.")


# ==========================================
# 4. FACE LANDMARK DETECTION
# ==========================================

start_time = time.perf_counter()

try:
    with FaceLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to capture webcam frame.")
                break

            height, width, _ = frame.shape

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            face_count = len(results.face_landmarks)

            # Draw face landmarks and bounding box
            for face_landmarks in results.face_landmarks:

                x_coordinates = [
                    int(point.x * width)
                    for point in face_landmarks
                ]

                y_coordinates = [
                    int(point.y * height)
                    for point in face_landmarks
                ]

                x_min = max(0, min(x_coordinates))
                x_max = min(width - 1, max(x_coordinates))

                y_min = max(0, min(y_coordinates))
                y_max = min(height - 1, max(y_coordinates))

                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (0, 255, 0),
                    2
                )

                # Display selected facial landmark points
                for point in face_landmarks[::8]:

                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        2,
                        (0, 255, 255),
                        -1
                    )

            # Display status
            status = (
                "Face detected"
                if face_count > 0
                else "No face detected"
            )

            color = (
                (0, 255, 0)
                if face_count > 0
                else (0, 0, 255)
            )

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Faces: {face_count}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Vision-Assisted ICU Monitoring",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Webcam monitoring stopped.")
