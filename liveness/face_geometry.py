"""
face_geometry.py
----------------
MediaPipe FaceLandmarker (Tasks API, mediapipe >=0.10.14) wrapper.

On first use the face_landmarker.task model file (~12 MB) is downloaded once
to ~/.liveness_detection/face_landmarker.task.

Computes per-frame facial metrics used by the active liveness challenges:
  - Eye Aspect Ratio (EAR) → blink detection
  - Head yaw ratio          → left / right turn detection
  - Mouth aspect ratio      → smile detection
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

# ---------------------------------------------------------------------------
# Model download
# ---------------------------------------------------------------------------
_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_PATH = Path.home() / ".liveness_detection" / "face_landmarker.task"


def _ensure_model() -> str:
    if not _MODEL_PATH.exists():
        _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face landmarker model (~12 MB) to {_MODEL_PATH} …")
        urllib.request.urlretrieve(_MODEL_URL, str(_MODEL_PATH))
        print("Download complete.")
    return str(_MODEL_PATH)


# ---------------------------------------------------------------------------
# Landmark index groups  (MediaPipe 478-point model)
# ---------------------------------------------------------------------------
_RIGHT_EYE = [33, 160, 158, 133, 153, 144]
_LEFT_EYE  = [362, 385, 387, 263, 373, 380]

_FACE_LEFT_IDX  = 234
_FACE_RIGHT_IDX = 454
_NOSE_TIP_IDX   = 1

_MOUTH_LEFT_IDX  = 61
_MOUTH_RIGHT_IDX = 291
_MOUTH_TOP_IDX   = 13
_MOUTH_BOT_IDX   = 14


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------
from dataclasses import dataclass


@dataclass
class FaceMetrics:
    ear: float = 0.0
    yaw: float = 0.0
    mouth_ratio: float = 0.0
    face_detected: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _ear_for_eye(pts: np.ndarray) -> float:
    p1, p2, p3, p4, p5, p6 = pts
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * _dist(p1, p4) + 1e-6)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class FaceGeometry:
    """Persistent FaceLandmarker session using the MediaPipe Tasks API."""

    def __init__(self) -> None:
        model_path = _ensure_model()
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.IMAGE,
        )
        self._detector = mp_vision.FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray) -> FaceMetrics:
        h, w = frame_bgr.shape[:2]

        # BGR → RGB, then wrap in mediapipe Image
        rgb = frame_bgr[:, :, ::-1].copy()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)

        if not result.face_landmarks:
            return FaceMetrics(face_detected=False)

        lm = result.face_landmarks[0]   # list of NormalizedLandmark (x, y, z)

        def px(idx: int) -> np.ndarray:
            p = lm[idx]
            return np.array([p.x * w, p.y * h])

        # --- EAR ----------------------------------------------------------------
        right_pts = np.array([px(i) for i in _RIGHT_EYE])
        left_pts  = np.array([px(i) for i in _LEFT_EYE])
        ear = (_ear_for_eye(right_pts) + _ear_for_eye(left_pts)) / 2.0

        # --- Yaw ----------------------------------------------------------------
        nose      = px(_NOSE_TIP_IDX)
        face_left = px(_FACE_LEFT_IDX)
        face_right= px(_FACE_RIGHT_IDX)
        face_mid  = (face_left + face_right) / 2.0
        face_width = _dist(face_left, face_right) + 1e-6
        yaw = float((nose[0] - face_mid[0]) / face_width)

        # --- Mouth ratio --------------------------------------------------------
        m_left  = px(_MOUTH_LEFT_IDX)
        m_right = px(_MOUTH_RIGHT_IDX)
        m_top   = px(_MOUTH_TOP_IDX)
        m_bot   = px(_MOUTH_BOT_IDX)
        mouth_ratio = float(
            (_dist(m_left, m_right) + 1e-6) / (_dist(m_top, m_bot) + 1e-6)
        )

        return FaceMetrics(
            ear=ear,
            yaw=yaw,
            mouth_ratio=mouth_ratio,
            face_detected=True,
        )

    def close(self) -> None:
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
