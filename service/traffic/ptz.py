"""Noticing that the camera has been moved.

The camera is a PTZ and gets re-aimed at any moment. Counting during that
movement is not possible: a global shift of the picture drags every box along
with it, the tracker reads that as vehicles moving and produces a burst of
false crossings. So counting has to be stopped on the fact of the movement,
not after the event once the numbers already look wrong.

Two cases are told apart, and they are cured differently. A pure pan -- same
picture, just displaced: shifting the geometry by the same vector is enough,
and counting resumes a couple of seconds later. A re-aim with zoom or onto a
different stretch of road -- only a full recalibration helps there, and that
is a minute and a half without counting.

The signal used is a cheap one: a 64x36 thumbnail and a normalised
correlation against a reference. That is hundredths of a millisecond per
frame, so it can be checked on every frame right on the reading thread. The
reference is slowly pulled towards the current frame -- otherwise sunrise,
rain and headlights at night drag the correlation down just as badly as a
pan does. What distinguishes a pan from those is that it happens abruptly.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

STEADY = "steady"
MOVING = "moving"


@dataclass(frozen=True)
class PtzEvent:
    kind: str                    # "moving" | "settled"
    dx: float = 0.0
    dy: float = 0.0
    pure_shift: bool = False
    response: float = 0.0
    similarity: float = 0.0


def _thumb(gray: np.ndarray, size=(64, 36)) -> np.ndarray:
    t = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    t -= t.mean()
    n = float(np.linalg.norm(t))
    return t / n if n > 1e-6 else t


class PtzWatch:
    def __init__(self, cfg: dict, width: int, height: int):
        self.width, self.height = width, height
        self.move_similarity = float(cfg.get("move_similarity", 0.80))
        self.move_frames = int(cfg.get("move_frames", 3))
        self.still_shift_px = float(cfg.get("still_shift_px", 0.4))
        self.still_seconds = float(cfg.get("still_seconds", 3.0))
        self.reference_decay = float(cfg.get("reference_decay", 0.02))
        self.steady_gate = float(cfg.get("steady_gate", 0.97))
        self.min_response = float(cfg.get("min_response", 0.15))
        self.max_shift_fraction = float(cfg.get("max_shift_fraction", 0.45))

        self.state = STEADY
        self.moved_at = 0.0
        self._ref_thumb: np.ndarray | None = None
        self._steady_gray: np.ndarray | None = None
        self._prev_thumb: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None
        self._bad = 0
        self._still_since = 0.0
        self._hann: np.ndarray | None = None
        self.last_similarity = 1.0

    def reset(self, gray: np.ndarray):
        """Take the current frame as the reference. Call after calibration."""
        self._ref_thumb = _thumb(gray)
        self._steady_gray = gray.copy()
        self._prev_thumb = self._ref_thumb
        self._prev_gray = None
        self._bad = 0
        self.state = STEADY

    def feed(self, gray: np.ndarray) -> PtzEvent | None:
        cur = _thumb(gray)
        prev, self._prev_thumb = self._prev_thumb, cur
        if self._ref_thumb is None:
            self.reset(gray)
            return None

        sim = float(np.dot(cur.ravel(), self._ref_thumb.ravel()))
        self.last_similarity = sim

        if self.state == STEADY:
            if sim < self.move_similarity:
                self._bad += 1
                if self._bad >= self.move_frames:
                    self.state = MOVING
                    self.moved_at = time.monotonic()
                    self._still_since = 0.0
                    log.warning("camera started moving "
                                "(similarity to reference %.2f)", sim)
                    return PtzEvent("moving", similarity=sim)
                return None
            self._bad = 0
            # The reference is pulled along only while the picture is still:
            # a slow drift of the lighting must not accumulate and one day
            # look like a pan.
            a = self.reference_decay
            self._ref_thumb = (1 - a) * self._ref_thumb + a * cur
            self._ref_thumb /= max(float(np.linalg.norm(self._ref_thumb)), 1e-6)
            # The "before the pan" frame is held to a stricter threshold than
            # the pan threshold itself. A pan accelerates over several frames,
            # and by the time similarity has fallen from 1.0 to the threshold
            # the picture has already moved. Were the reference updated to the
            # last moment, phaseCorrelate would be comparing one moving frame
            # against another and underestimate the shift -- on a 40 px pan it
            # reported 32.
            if sim >= self.steady_gate:
                self._steady_gray = gray.copy()
            return None

        # --- the camera is moving: wait for it to stop
        #
        # Stop, that is, rather than "the picture stops changing". On a busy
        # highway consecutive frames never match -- the vehicles always differ
        # -- and the service would stay paused forever. So what is measured is
        # not frame similarity but the global shift between frames: vehicles
        # do not create one, camera movement does. It can be computed freely:
        # while the camera is being driven the stick is idle anyway.
        prev_gray, self._prev_gray = self._prev_gray, gray.copy()
        still = False
        if prev_gray is not None and prev_gray.shape == gray.shape:
            (sx, sy), _ = cv2.phaseCorrelate(prev_gray.astype(np.float32),
                                             gray.astype(np.float32),
                                             self._window(gray))
            still = float(np.hypot(sx, sy)) < self.still_shift_px
        now = time.monotonic()
        if not still:
            self._still_since = 0.0
            return None
        if self._still_since == 0.0:
            self._still_since = now
            return None
        if now - self._still_since < self.still_seconds:
            return None

        event = self._settle(gray)
        self.reset(gray)
        return event

    def _window(self, gray: np.ndarray) -> np.ndarray:
        if self._hann is None:
            self._hann = cv2.createHanningWindow((gray.shape[1], gray.shape[0]),
                                                 cv2.CV_32F)
        return self._hann

    def _settle(self, gray: np.ndarray) -> PtzEvent:
        """How far the frame moved, and whether shifting geometry suffices."""
        ref = self._steady_gray
        if ref is None or ref.shape != gray.shape:
            return PtzEvent("settled", pure_shift=False)
        sim = float(np.dot(_thumb(gray).ravel(), _thumb(ref).ravel()))

        (dx, dy), response = cv2.phaseCorrelate(ref.astype(np.float32),
                                                gray.astype(np.float32),
                                                self._window(gray))
        limit_x = self.max_shift_fraction * self.width
        limit_y = self.max_shift_fraction * self.height
        pure = (response >= self.min_response
                and abs(dx) <= limit_x and abs(dy) <= limit_y)
        log.warning("camera settled: shift (%+.1f, %+.1f) px, response %.2f, "
                    "similarity %.2f -> %s", dx, dy, response, sim,
                    "shifting geometry" if pure else "recalibration needed")
        return PtzEvent("settled", dx=dx, dy=dy, pure_shift=pure,
                        response=response, similarity=sim)
