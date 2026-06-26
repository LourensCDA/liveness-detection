"""
challenges.py
-------------
Active liveness challenge definitions and session state machine.

Challenges are randomised each session so a pre-recorded replay cannot
anticipate which actions will be requested.

Flow per challenge
------------------
BLINK      : EAR dips below BLINK_CLOSE_THRESH then recovers above
             BLINK_OPEN_THRESH (hysteresis prevents double counting).
TURN_LEFT  : yaw goes more negative than YAW_THRESH, then returns within
             YAW_CENTER_BAND to confirm intentional motion.
TURN_RIGHT : mirror of TURN_LEFT with positive yaw.
SMILE      : mouth_ratio exceeds SMILE_THRESH for SMILE_MIN_FRAMES frames.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional

from .face_geometry import FaceMetrics

# ---------------------------------------------------------------------------
# Thresholds (tune to taste / lighting / camera distance)
# ---------------------------------------------------------------------------
BLINK_CLOSE_THRESH = 0.21   # EAR below this → eye considered closed
BLINK_OPEN_THRESH  = 0.25   # EAR above this → eye considered open (hysteresis)

YAW_THRESH         = 0.12   # abs(yaw) > this → head turned sufficiently
YAW_CENTER_BAND    = 0.06   # abs(yaw) < this → head returned to centre

SMILE_THRESH       = 4.5    # mouth_ratio above this → smiling
SMILE_MIN_FRAMES   = 8      # must hold smile for this many consecutive frames

CHALLENGE_TIMEOUT  = 12.0   # seconds per challenge before failure


# ---------------------------------------------------------------------------
# Challenge type
# ---------------------------------------------------------------------------
class ChallengeType(Enum):
    BLINK      = auto()
    TURN_LEFT  = auto()
    TURN_RIGHT = auto()
    SMILE      = auto()


CHALLENGE_PROMPTS = {
    ChallengeType.BLINK:      "Please BLINK",
    ChallengeType.TURN_LEFT:  "Turn your head LEFT",
    ChallengeType.TURN_RIGHT: "Turn your head RIGHT",
    ChallengeType.SMILE:      "Please SMILE",
}


# ---------------------------------------------------------------------------
# Per-challenge state tracker
# ---------------------------------------------------------------------------
class _ChallengeState:
    """Tracks the internal sub-state needed to confirm one challenge."""

    def __init__(self, kind: ChallengeType) -> None:
        self.kind = kind
        # Blink sub-states
        self._eye_was_open: bool = True     # start assuming eyes are open
        self._blink_detected: bool = False
        # Turn sub-states
        self._turned: bool = False
        self._returned: bool = False
        # Smile sub-states
        self._smile_frames: int = 0

    def update(self, m: FaceMetrics) -> bool:
        """
        Feed one frame's metrics.  Returns True when the challenge is satisfied.
        """
        if self.kind == ChallengeType.BLINK:
            return self._check_blink(m)
        elif self.kind == ChallengeType.TURN_LEFT:
            return self._check_turn(m, left=True)
        elif self.kind == ChallengeType.TURN_RIGHT:
            return self._check_turn(m, left=False)
        elif self.kind == ChallengeType.SMILE:
            return self._check_smile(m)
        return False

    def _check_blink(self, m: FaceMetrics) -> bool:
        if self._eye_was_open and m.ear < BLINK_CLOSE_THRESH:
            self._eye_was_open = False          # eye just closed
        elif not self._eye_was_open and m.ear > BLINK_OPEN_THRESH:
            self._blink_detected = True         # eye reopened → complete blink
        return self._blink_detected

    def _check_turn(self, m: FaceMetrics, left: bool) -> bool:
        target_yaw = -YAW_THRESH if left else YAW_THRESH
        reached = (m.yaw < target_yaw) if left else (m.yaw > target_yaw)
        if reached:
            self._turned = True
        if self._turned and abs(m.yaw) < YAW_CENTER_BAND:
            self._returned = True
        return self._turned and self._returned

    def _check_smile(self, m: FaceMetrics) -> bool:
        if m.mouth_ratio > SMILE_THRESH:
            self._smile_frames += 1
        else:
            self._smile_frames = 0
        return self._smile_frames >= SMILE_MIN_FRAMES


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
class SessionStatus(Enum):
    RUNNING = auto()
    PASSED  = auto()
    FAILED  = auto()


@dataclass
class ChallengeSession:
    """
    Manages a randomised sequence of N active challenges.

    Usage::

        session = ChallengeSession(n=3)
        while True:
            metrics = face_geo.process(frame)
            session.update(metrics)
            if session.status != SessionStatus.RUNNING:
                break
    """

    n: int = 3

    # --- filled in by __post_init__ ---
    challenges: List[ChallengeType] = field(default_factory=list)
    _idx: int = field(default=0, init=False, repr=False)
    _state: Optional[_ChallengeState] = field(default=None, init=False, repr=False)
    _deadline: float = field(default=0.0, init=False, repr=False)
    status: SessionStatus = field(default=SessionStatus.RUNNING, init=False)

    def __post_init__(self) -> None:
        pool = list(ChallengeType)
        # Always include at least one blink (hardest to spoof with a photo)
        chosen = [ChallengeType.BLINK]
        remaining = [c for c in pool if c != ChallengeType.BLINK]
        random.shuffle(remaining)
        chosen += remaining[: self.n - 1]
        random.shuffle(chosen)
        self.challenges = chosen[: self.n]
        self._start_challenge(0)

    def _start_challenge(self, idx: int) -> None:
        self._idx = idx
        self._state = _ChallengeState(self.challenges[idx])
        self._deadline = time.monotonic() + CHALLENGE_TIMEOUT

    @property
    def current_challenge(self) -> Optional[ChallengeType]:
        if self.status == SessionStatus.RUNNING:
            return self.challenges[self._idx]
        return None

    @property
    def current_prompt(self) -> str:
        c = self.current_challenge
        if c is None:
            return ""
        return CHALLENGE_PROMPTS[c]

    @property
    def progress(self) -> tuple[int, int]:
        """(completed, total)"""
        return self._idx, self.n

    @property
    def time_remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    def update(self, metrics: FaceMetrics) -> None:
        """
        Feed one frame's metrics.  Advances to the next challenge when the
        current one is satisfied, or marks the session as FAILED on timeout.
        """
        if self.status != SessionStatus.RUNNING:
            return
        if not metrics.face_detected:
            return  # pause the timer while no face is visible

        if time.monotonic() > self._deadline:
            self.status = SessionStatus.FAILED
            return

        assert self._state is not None
        if self._state.update(metrics):
            next_idx = self._idx + 1
            if next_idx >= self.n:
                self.status = SessionStatus.PASSED
            else:
                self._start_challenge(next_idx)

    def reset(self) -> None:
        """Restart the session with a fresh randomised challenge order."""
        self.__post_init__()
        self.status = SessionStatus.RUNNING
