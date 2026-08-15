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
                 history: int = 40):
        self.lines = lines
        self.width, self.height = width, height
        self.totals: dict[str, Counter] = {
            line.name: Counter() for line in lines}
        self.by_type: dict[str, Counter] = {
            line.name: Counter() for line in lines}
        self.events: deque[CrossingEvent] = deque(maxlen=history)
        self.total_count = 0

    def pixel_line(self, line: LineConfig):
        return ((line.p1[0] * self.width, line.p1[1] * self.height),
                (line.p2[0] * self.width, line.p2[1] * self.height))

    def update(self, tracks: list[Track]) -> list[CrossingEvent]:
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
            for line in self.lines:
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
                self.totals[line.name][direction] += 1
                self.by_type[line.name][event.vehicle_type] += 1
                self.total_count += 1
                self.events.appendleft(event)
                fresh.append(event)
        return fresh

    def snapshot(self) -> dict:
        return {
            "total": self.total_count,
            "lines": [
                {
                    "name": line.name,
                    "by_direction": dict(self.totals[line.name]),
                    "by_type": dict(self.by_type[line.name]),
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
