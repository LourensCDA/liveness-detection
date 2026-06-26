"""
antispoof.py
------------
Throttled wrapper around DeepFace's built-in anti-spoofing model (MiniFASNet).

DeepFace.extract_faces(..., anti_spoofing=True) returns a list of face dicts:
  {
    "is_real": bool,
    "antispoof_score": float  # 0–1, higher = more likely real
  }

Because the model is expensive (TensorFlow inference), we:
  - run it at most every ANTISPOOF_INTERVAL seconds
  - keep a rolling window of recent results
  - report "real" only when the majority of recent samples agree and the
    mean score clears MIN_REAL_SCORE
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ANTISPOOF_INTERVAL = 0.5    # seconds between DeepFace calls (~2 Hz)
WINDOW_SIZE        = 6      # how many recent samples to keep
MIN_REAL_SCORE     = 0.50   # mean antispoof_score threshold for "real"
MIN_REAL_MAJORITY  = 0.60   # fraction of window that must be is_real=True


class AntiSpoofChecker:
    """
    Thread-safe-ish (single-threaded; called from the main loop) anti-spoof
    checker.  Import of DeepFace is deferred to the first call so startup is
    fast even if TensorFlow is slow to initialise.
    """

    def __init__(self) -> None:
        self._last_run: float = 0.0
        self._window: Deque[Tuple[bool, float]] = deque(maxlen=WINDOW_SIZE)
        self._deepface = None       # lazy import

    # ------------------------------------------------------------------
    def _lazy_import(self):
        if self._deepface is None:
            from deepface import DeepFace  # noqa: PLC0415
            self._deepface = DeepFace
        return self._deepface

    # ------------------------------------------------------------------
    def update(self, frame_bgr: np.ndarray) -> None:
        """
        Call once per frame.  Runs the model only when the throttle interval
        has elapsed; otherwise uses the cached window.
        """
        now = time.monotonic()
        if now - self._last_run < ANTISPOOF_INTERVAL:
            return

        self._last_run = now
        DeepFace = self._lazy_import()

        try:
            faces = DeepFace.extract_faces(
                img_path=frame_bgr,
                anti_spoofing=True,
                detector_backend="opencv",
                enforce_detection=False,
            )
            if not faces:
                return
            face = faces[0]
            is_real: bool  = bool(face.get("is_real", False))
            score:   float = float(face.get("antispoof_score", 0.0))
            self._window.append((is_real, score))
        except Exception as exc:
            import traceback
            print(f"[antispoof] error: {exc}")
            traceback.print_exc()

    # ------------------------------------------------------------------
    @property
    def is_real(self) -> bool:
        """True when the rolling window majority says the face is real."""
        if not self._window:
            return False
        real_frac = sum(1 for r, _ in self._window if r) / len(self._window)
        mean_score = sum(s for _, s in self._window) / len(self._window)
        return real_frac >= MIN_REAL_MAJORITY and mean_score >= MIN_REAL_SCORE

    @property
    def score(self) -> Optional[float]:
        """Latest anti-spoof score (0–1), or None if no data yet."""
        if not self._window:
            return None
        return self._window[-1][1]

    @property
    def has_data(self) -> bool:
        return len(self._window) > 0
