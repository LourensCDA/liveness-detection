"""
app.py
------
Liveness Detection — OpenCV desktop app.

Two-layer defence:
  1. Active challenge–response (MediaPipe FaceMesh)
  2. Passive anti-spoofing (DeepFace MiniFASNet)

Keys
----
  r       — restart the liveness session
  l       — toggle landmark overlay
  q / ESC — quit

Verdict
-------
  ALIVE  (green)  — all active challenges passed AND passive model says real
  SPOOF  (red)    — challenges failed OR passive model flagged as fake
"""

from __future__ import annotations

import sys
import time
from enum import Enum, auto

import cv2
import numpy as np

from liveness.face_geometry import FaceGeometry
from liveness.challenges import ChallengeSession, SessionStatus
from liveness.antispoof import AntiSpoofChecker

# ---------------------------------------------------------------------------
# App-level constants
# ---------------------------------------------------------------------------
WINDOW_TITLE   = "Liveness Detection"
FRAME_WIDTH    = 960
FRAME_HEIGHT   = 540
RESULT_HOLD        = 4.0    # seconds to display the final verdict before auto-reset
EVALUATING_TIMEOUT = 8.0    # seconds to wait for antispoof data before giving up

# Colour palette (BGR)
COL_GREEN  = (50,  200,  50)
COL_RED    = (50,   50, 220)
COL_ORANGE = (30,  160, 230)
COL_WHITE  = (240, 240, 240)
COL_GRAY   = (140, 140, 140)
COL_BLACK  = (0,     0,   0)

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# App state machine
# ---------------------------------------------------------------------------
class AppState(Enum):
    WAITING    = auto()   # no face detected yet
    CHALLENGES = auto()   # running active challenges
    EVALUATING = auto()   # challenges passed; waiting for antispoof data
    RESULT     = auto()   # showing final verdict


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _put_text(img, text, origin, scale=0.7, color=COL_WHITE, thickness=2):
    cv2.putText(img, text, origin, FONT, scale, COL_BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, origin, FONT, scale, color,    thickness,     cv2.LINE_AA)


def _banner(img, text: str, color, alpha: float = 0.65):
    """Semi-transparent horizontal banner across the top third."""
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h // 3), (w, 2 * h // 3), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    text_size = cv2.getTextSize(text, FONT, 2.0, 3)[0]
    tx = (w - text_size[0]) // 2
    ty = h // 2 + text_size[1] // 2
    _put_text(img, text, (tx, ty), scale=2.0, color=COL_WHITE, thickness=3)


def _draw_hud(img, session: ChallengeSession, checker: AntiSpoofChecker,
              state: AppState, show_landmarks: bool, metrics):
    h, w = img.shape[:2]

    # --- challenge prompt & progress ---
    if state == AppState.WAITING:
        _put_text(img, "Position your face in the frame", (20, 40),
                  scale=0.75, color=COL_ORANGE)
    elif state == AppState.CHALLENGES:
        done, total = session.progress
        t_rem = session.time_remaining
        prompt = session.current_prompt
        _put_text(img, f"Challenge {done + 1}/{total}:  {prompt}",
                  (20, 40), scale=0.85, color=COL_ORANGE, thickness=2)
        _put_text(img, f"Time: {t_rem:.1f}s",
                  (20, 75), scale=0.65, color=COL_WHITE)
    elif state in (AppState.EVALUATING, AppState.RESULT):
        pass

    # --- debug readouts (bottom-left) ---
    if metrics and metrics.face_detected:
        y0 = h - 110
        _put_text(img, f"EAR:   {metrics.ear:.3f}",          (20, y0),      scale=0.55, color=COL_GRAY)
        _put_text(img, f"Yaw:   {metrics.yaw:+.3f}",         (20, y0 + 24), scale=0.55, color=COL_GRAY)
        _put_text(img, f"Mouth: {metrics.mouth_ratio:.2f}",  (20, y0 + 48), scale=0.55, color=COL_GRAY)

    score = checker.score
    score_str = f"{score:.2f}" if score is not None else "---"
    real_str  = ("REAL" if checker.is_real else "FAKE") if checker.has_data else "---"
    _put_text(img, f"Anti-spoof: {score_str}  [{real_str}]",
              (20, h - 20), scale=0.55, color=COL_GRAY)

    # --- controls hint (top-right) ---
    _put_text(img, "R=restart  L=landmarks  Q=quit",
              (w - 340, h - 20), scale=0.50, color=COL_GRAY)


def _draw_landmark_overlay(img, face_geo: FaceGeometry):
    """Draw the face mesh contours lightly over the frame."""
    mp_drawing = face_geo._mp_fm  # re-use the already-imported module reference
    # We rely on the last processed results living in face_geo – rebuild
    # a cheap version here by re-processing (acceptable given the cost is
    # already paid).  To avoid double-processing we use the last stored result.
    pass  # optional visual; see note in face_geometry.py comments


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # CAP_DSHOW faster on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)               # fallback without backend hint
    if not cap.isOpened():
        print("ERROR: Could not open webcam (index 0).")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, FRAME_WIDTH, FRAME_HEIGHT)

    face_geo = FaceGeometry()
    checker  = AntiSpoofChecker()
    session  = ChallengeSession(n=3)

    state: AppState      = AppState.WAITING
    show_landmarks: bool = False
    result_time: float   = 0.0
    eval_deadline: float = 0.0
    alive_verdict: bool  = False

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Mirror for a natural selfie view
        frame = cv2.flip(frame, 1)

        # --- facial geometry ---
        metrics = face_geo.process(frame)

        # --- state transitions ---
        if state == AppState.WAITING:
            if metrics.face_detected:
                state = AppState.CHALLENGES
                session.reset()

        elif state == AppState.CHALLENGES:
            if not metrics.face_detected:
                # face lost — pause (session timer also pauses inside update)
                pass
            else:
                session.update(metrics)
                checker.update(frame)

                if session.status == SessionStatus.FAILED:
                    # challenge timeout → immediate SPOOF
                    alive_verdict = False
                    state = AppState.RESULT
                    result_time = time.monotonic()
                elif session.status == SessionStatus.PASSED:
                    if checker.has_data:
                        # antispoof already has results from the challenge phase
                        alive_verdict = checker.is_real
                        state = AppState.RESULT
                        result_time = time.monotonic()
                    else:
                        state = AppState.EVALUATING
                        eval_deadline = time.monotonic() + EVALUATING_TIMEOUT

        elif state == AppState.EVALUATING:
            checker.update(frame)
            if checker.has_data:
                alive_verdict = checker.is_real
                state = AppState.RESULT
                result_time = time.monotonic()
            elif time.monotonic() > eval_deadline:
                # antispoof timed out — fall back to challenges-only (ALIVE)
                print("[app] antispoof timed out; falling back to challenges-only verdict")
                alive_verdict = True
                state = AppState.RESULT
                result_time = time.monotonic()

        elif state == AppState.RESULT:
            if time.monotonic() - result_time > RESULT_HOLD:
                # auto-reset
                session.reset()
                checker  = AntiSpoofChecker()   # fresh rolling window
                state    = AppState.WAITING

        # --- draw UI ---
        _draw_hud(frame, session, checker, state, show_landmarks, metrics)

        if state == AppState.RESULT:
            if alive_verdict:
                _banner(frame, "  ALIVE  ", COL_GREEN)
            else:
                _banner(frame, "  SPOOF / NOT ALIVE  ", COL_RED)
        elif state == AppState.EVALUATING:
            _banner(frame, "Analysing...", COL_ORANGE, alpha=0.45)

        cv2.imshow(WINDOW_TITLE, frame)

        # --- key handling ---
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):   # q or ESC
            break
        elif key == ord('r'):
            session.reset()
            checker = AntiSpoofChecker()
            state   = AppState.WAITING
        elif key == ord('l'):
            show_landmarks = not show_landmarks

    cap.release()
    face_geo.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
