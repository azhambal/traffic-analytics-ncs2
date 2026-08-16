"""Counting virtual line crossings with direction.

An event is recorded once per track and line: a track remembers which lines
it has already crossed. Plus a confirmed-track requirement, which filters out
one-off false positives from the detector.
"""
from __future__ import annotations
import time
from collections import Counter, deque
from dataclasses import dataclass

from .config import LineConfig
from .tracker import Track

MIN_DISPLACEMENT_PX = 2.0


def _side(p1, p2, point) -> float:
    """Sign of the cross product: which side of the line the point is on."""
    return ((p2[0] - p1[0]) * (point[1] - p1[1])
            - (p2[1] - p1[1]) * (point[0] - p1[0]))


def _within_segment(p1, p2, point) -> bool:
    """The point projects inside the segment, not onto its extension."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return False
    t = ((point[0] - p1[0]) * dx + (point[1] - p1[1]) * dy) / length_sq
    return 0.0 <= t <= 1.0


@dataclass
class CrossingEvent:
    ts: float
    track_id: int
    line: str
    direction: str
    vehicle_type: str
    color: str
    confidence: float
    x: float = 0.0
    y: float = 0.0


class LineCounter:
    def __init__(self, lines: list[LineConfig], width: int, height: int,
                 history: int = 40, epochs: int = 20):
        self.lines = lines
        self.width, self.height = width, height
        self.totals: dict[str, Counter] = {
            line.name: Counter() for line in lines}
        self.by_type: dict[str, Counter] = {
            line.name: Counter() for line in lines}
        self.events: deque[CrossingEvent] = deque(maxlen=history)
        self.total_count = 0
        # Every time the camera is re-aimed a new viewpoint begins, and the
        # numbers before and after are two different samples from two
        # different stretches of road. The running total carries on, but the
        # boundary stays visible -- otherwise a daily chart is silently
        # stitched together out of incomparable pieces.
        self.epochs: deque[dict] = deque(maxlen=epochs)
        self.started = time.time()

    def reconfigure(self, lines: list[LineConfig], reason: str):
        """Accept new geometry without losing what has already been counted."""
        self.epochs.appendleft({
            "ts": time.time(),
            "reason": reason,
            "since": self.started,
            "total_before": self.total_count,
            "lines": {name: dict(c) for name, c in self.totals.items() if c},
        })
        self.lines = lines
        self.totals = {line.name: Counter() for line in lines}
        self.by_type = {line.name: Counter() for line in lines}
        self.started = time.time()

    def pixel_line(self, line: LineConfig):
        return ((line.p1[0] * self.width, line.p1[1] * self.height),
                (line.p2[0] * self.width, line.p2[1] * self.height))

    def update(self, tracks: list[Track],
               lines: list[LineConfig] | None = None) -> list[CrossingEvent]:
        """Crossings. lines selects a subset: each band has its own.

        Tracks on one carriageway must not be tested against the line of the
        neighbouring one. Band masks usually do not overlap, but "usually" is
        not enough here: towards the horizon the carriageways merge, and a
        single stray detection in the wrong band would produce a count that
        never happened.
        """
        lines = self.lines if lines is None else lines
        fresh: list[CrossingEvent] = []
        for track in tracks:
            if track.prev_point is None or not track.confirmed:
                continue
            point = track.det.ground_point
            # box jitter on a stationary object must not produce crossings
            moved = ((point[0] - track.prev_point[0]) ** 2
                     + (point[1] - track.prev_point[1]) ** 2) ** 0.5
            if moved < MIN_DISPLACEMENT_PX:
                continue
            for line in lines:
                if line.name in track.counted_lines:
                    continue
                p1, p2 = self.pixel_line(line)
                before = _side(p1, p2, track.prev_point)
                after = _side(p1, p2, point)
                if before == 0 or after == 0 or (before > 0) == (after > 0):
                    continue
                if not _within_segment(p1, p2, point):
                    continue

                direction = (line.positive_direction if after > 0
                             else line.negative_direction)
                event = CrossingEvent(
                    ts=time.time(),
                    track_id=track.id,
                    line=line.name,
                    direction=direction,
                    vehicle_type=track.vehicle_type or "unknown",
                    color=track.color or "unknown",
                    confidence=track.det.confidence,
                    x=point[0],
                    y=point[1],
                )
                track.counted_lines.add(line.name)
                # setdefault rather than direct indexing: recalibration swaps
                # the set of lines from another thread, and a crossing can
                # easily land in the instant between self.lines being replaced
                # and the dictionaries being replaced. A missing key would
                # bring down the whole main loop.
                self.totals.setdefault(line.name, Counter())[direction] += 1
                self.by_type.setdefault(line.name, Counter())[event.vehicle_type] += 1
                self.total_count += 1
                self.events.appendleft(event)
                fresh.append(event)
        return fresh

    def snapshot(self) -> dict:
        return {
            "total": self.total_count,
            "epoch_started": self.started,
            "epochs": [
                {"ts": e["ts"], "reason": e["reason"],
                 "total_before": e["total_before"], "lines": e["lines"]}
                for e in list(self.epochs)[:5]
            ],
            "lines": [
                {
                    "name": line.name,
                    "by_direction": dict(self.totals.get(line.name, ())),
                    "by_type": dict(self.by_type.get(line.name, ())),
                }
                for line in self.lines
            ],
            "recent": [
                {
                    "ts": e.ts,
                    "track_id": e.track_id,
                    "line": e.line,
                    "direction": e.direction,
                    "x": round(e.x, 1),
                    "y": round(e.y, 1),
                    "type": e.vehicle_type,
                    "color": e.color,
                }
                for e in list(self.events)[:15]
            ],
        }
