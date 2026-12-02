
from pathlib import Path
import threading
import time

import av
import cv2
import mediapipe as mp
import numpy as np

from scipy.signal import butter, sosfiltfilt, welch
from streamlit_webrtc import VideoProcessorBase


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "vision" / "face_landmarker.task"

FS = 30.0
LOWER_HZ = 0.7
UPPER_HZ = 3.0

WINDOW_SECONDS = 1.6
STEP_SECONDS = 0.8

REGIONS = {
    "Forehead": (
        "forehead_R",
        "forehead_G",
        "forehead_B",
    ),
    "Left Cheek": (
        "left_cheek_R",
        "left_cheek_G",
        "left_cheek_B",
    ),
    "Right Cheek": (
        "right_cheek_R",
        "right_cheek_G",
        "right_cheek_B",
    ),
}


class LiveRPPGProcessor(VideoProcessorBase):

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {MODEL_PATH}"
            )

        self.lock = threading.Lock()
        self.landmarker_lock = threading.Lock()

        self.samples = []
        self.start_time = time.perf_counter()
        self.previous_timestamp_ms = -1

        self.frame_count = 0
        self.valid_frame_count = 0
        self.face_detected = False
        self.last_error = None
        self.closed = False

        base_options = mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        self.landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(
                options
            )
        )

    @staticmethod
    def extract_rgb(frame, x1, y1, x2, y2):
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

        mean_bgr = roi.mean(axis=(0, 1))
        return mean_bgr[::-1].astype(float)

    def recv(self, video_frame):
        frame = video_frame.to_ndarray(format="bgr24")

        elapsed = time.perf_counter() - self.start_time

        with self.lock:
            self.frame_count += 1
            timestamp_ms = max(
                int(elapsed * 1000),
                self.previous_timestamp_ms + 1,
            )
            self.previous_timestamp_ms = timestamp_ms

        try:
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            with self.landmarker_lock:
                if self.closed or self.landmarker is None:
                    return av.VideoFrame.from_ndarray(
                        frame,
                        format="bgr24",
                    )

                results = self.landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

            detected = bool(results.face_landmarks)
            values = {}

            if detected:
                height, width = frame.shape[:2]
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

                boxes = {
                    "Forehead": (
                        x_min + int(0.25 * face_width),
                        y_min + int(0.12 * face_height),
                        x_min + int(0.75 * face_width),
                        y_min + int(0.32 * face_height),
                    ),
                    "Left Cheek": (
                        x_min + int(0.15 * face_width),
                        y_min + int(0.42 * face_height),
                        x_min + int(0.43 * face_width),
                        y_min + int(0.65 * face_height),
                    ),
                    "Right Cheek": (
                        x_min + int(0.57 * face_width),
                        y_min + int(0.42 * face_height),
                        x_min + int(0.85 * face_width),
                        y_min + int(0.65 * face_height),
                    ),
                }

                for region, box in boxes.items():
                    rgb = self.extract_rgb(frame, *box)

                    if rgb is not None:
                        values[region] = rgb

                    x1, y1, x2, y2 = box

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 220, 120),
                        2,
                    )

                    cv2.putText(
                        frame,
                        region,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 220, 120),
                        1,
                    )

            with self.lock:
                self.face_detected = detected
                self.last_error = None

                if len(values) == 3:
                    sample = {
                        "timestamp_seconds": elapsed,
                    }

                    for region, rgb in values.items():
                        prefix = region.lower().replace(" ", "_")

                        sample[f"{prefix}_R"] = float(rgb[0])
                        sample[f"{prefix}_G"] = float(rgb[1])
                        sample[f"{prefix}_B"] = float(rgb[2])

                    self.samples.append(sample)
                    self.valid_frame_count += 1

                valid_count = self.valid_frame_count

            status = (
                "FACE DETECTED"
                if detected
                else "POSITION YOUR FACE IN THE FRAME"
            )

            color = (
                (0, 220, 120)
                if detected
                else (0, 165, 255)
            )

            cv2.rectangle(
                frame,
                (0, 0),
                (frame.shape[1], 112),
                (24, 35, 49),
                -1,
            )

            cv2.putText(
                frame,
                "ICU INSIGHT | LIVE RPPG",
                (18, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                status,
                (18, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            cv2.putText(
                frame,
                f"Valid samples: {valid_count}  |  Time: {elapsed:.1f}s",
                (18, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
            )

            return av.VideoFrame.from_ndarray(
                frame,
                format="bgr24",
            )

        except Exception as error:
            with self.lock:
                self.last_error = str(error)

            cv2.putText(
                frame,
                "Frame processing error",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

            return av.VideoFrame.from_ndarray(
                frame,
                format="bgr24",
            )

    def get_samples(self):
        with self.lock:
            return [
                dict(sample)
                for sample in self.samples
            ]

    def get_status(self):
        with self.lock:
            return {
                "frames": self.frame_count,
                "valid_samples": self.valid_frame_count,
                "face_detected": self.face_detected,
                "duration": round(
                    time.perf_counter() - self.start_time,
                    1,
                ),
                "error": self.last_error,
            }

    def stop(self):
        with self.landmarker_lock:
            if not self.closed:
                self.closed = True

                if self.landmarker is not None:
                    self.landmarker.close()
                    self.landmarker = None


def sliding_chrom(r, g, b):
    window_size = int(WINDOW_SECONDS * FS)
    step_size = int(STEP_SECONDS * FS)

    output = np.zeros(len(r))
    weights = np.zeros(len(r))

    taper = np.hanning(window_size)

    for start in range(
        0,
        len(r) - window_size + 1,
        step_size,
    ):
        end = start + window_size

        rw = r[start:end]
        gw = g[start:end]
        bw = b[start:end]

        means = np.array([
            np.mean(rw),
            np.mean(gw),
            np.mean(bw),
        ])

        if np.any(means <= 1e-8):
            continue

        rn = rw / means[0] - 1.0
        gn = gw / means[1] - 1.0
        bn = bw / means[2] - 1.0

        x = 3.0 * rn - 2.0 * gn
        y = 1.5 * rn + gn - 1.5 * bn

        std_y = np.std(y)

        if std_y < 1e-8:
            continue

        alpha = np.std(x) / std_y
        pulse = x - alpha * y

        output[start:end] += pulse * taper
        weights[start:end] += taper

    valid = weights > 1e-8
    output[valid] /= weights[valid]

    return output, valid


def process_rgb_samples(samples):
    if len(samples) < 100:
        raise ValueError(
            "Not enough valid webcam samples. "
            "Record for at least 30-60 seconds with your face visible."
        )

    timestamps = np.array(
        [item["timestamp_seconds"] for item in samples],
        dtype=float,
    )

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps in webcam recording.")

    order = np.argsort(timestamps)
    timestamps = timestamps[order]

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Duplicate or invalid webcam timestamps.")

    duration = timestamps[-1] - timestamps[0]

    if duration < 30:
        raise ValueError(
            f"Recording duration is only {duration:.1f} seconds. "
            "At least 30 seconds is required; 60 seconds is recommended."
        )

    ordered_samples = [samples[i] for i in order]

    uniform_time = np.arange(
        timestamps[0],
        timestamps[-1],
        1.0 / FS,
    )

    if len(uniform_time) < int(30 * FS):
        raise ValueError("Insufficient resampled signal duration.")

    sos = butter(
        3,
        [LOWER_HZ, UPPER_HZ],
        btype="bandpass",
        fs=FS,
        output="sos",
    )

    results = []

    for region, columns in REGIONS.items():
        rgb_values = []

        for column in columns:
            if any(column not in item for item in ordered_samples):
                raise ValueError(
                    f"Missing RGB signal column: {column}"
                )

            values = np.array(
                [item[column] for item in ordered_samples],
                dtype=float,
            )

            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Invalid RGB values for {region}."
                )

            rgb_values.append(
                np.interp(
                    uniform_time,
                    timestamps,
                    values,
                )
            )

        r, g, b = rgb_values

        chrom_signal, valid = sliding_chrom(r, g, b)

        valid_indices = np.flatnonzero(valid)

        if len(valid_indices) < int(10 * FS):
            continue

        valid_start = valid_indices[0]
        valid_end = valid_indices[-1] + 1

        if not np.all(valid[valid_start:valid_end]):
            continue

        valid_signal = chrom_signal[valid_start:valid_end]

        if len(valid_signal) < int(10 * FS):
            continue

        filtered = sosfiltfilt(sos, valid_signal)

        frequencies, psd = welch(
            filtered,
            fs=FS,
            nperseg=min(1024, len(filtered)),
        )

        band = (
            (frequencies >= LOWER_HZ)
            & (frequencies <= UPPER_HZ)
        )

        band_frequencies = frequencies[band]
        band_psd = psd[band]

        if len(band_psd) == 0:
            continue

        if not np.all(np.isfinite(band_psd)):
            continue

        if np.sum(band_psd) <= 0:
            continue

        peak_index = np.argmax(band_psd)
        peak_frequency = band_frequencies[peak_index]
        bpm = float(peak_frequency * 60.0)

        results.append({
            "region": region,
            "estimated_heart_rate": round(bpm, 2),
            "signal_quality_note": (
                "Experimental CHROM estimate; "
                f"{duration:.1f}s recording; "
                f"{len(valid_indices)} valid resampled signal points; "
                "not validated against a reference pulse sensor."
            ),
        })

    if not results:
        raise ValueError(
            "Could not obtain a usable CHROM estimate. "
            "Try better lighting, remain still, and record again."
        )

    return {
        "duration_seconds": round(float(duration), 2),
        "valid_samples": len(samples),
        "results": results,
    }
