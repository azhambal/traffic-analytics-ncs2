"""Box-overlap tracking with motion prediction.

Plain IOU is not enough here. In the near lanes at 15 fps a vehicle moves
about its own box width between frames -- the geometric overlap between
consecutive frames drops to almost nothing and the track breaks every few
frames. So the box is first shifted by the estimated velocity, and it is the
prediction that gets matched against the new detection.

A full Kalman filter would be overkill: a constant-velocity model with
smoothing gives the same effect an order of magnitude cheaper, and the CPU
budget on this board is accounted for in milliseconds.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .detector import Detection

VELOCITY_SMOOTHING = 0.6


def iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    det: Detection
    min_hits: int = 3
    hits: int = 1
    misses: int = 0
    vx: float = 0.0
    vy: float = 0.0
    vehicle_type: str | None = None
    color: str | None = None
    votes: list[tuple[str, str]] = field(default_factory=list)
    counted_lines: set[str] = field(default_factory=set)
    prev_point: tuple[float, float] | None = None

    @property
    def confirmed(self) -> bool:
        return self.hits >= self.min_hits

    @property
    def label(self) -> str:
        if self.vehicle_type and self.color:
            return f"{self.vehicle_type}, {self.color}"
        return self.vehicle_type or "vehicle"

    def predict(self) -> Detection:
        """Where the box should have moved to by the next frame."""
        dx, dy = int(round(self.vx)), int(round(self.vy))
        return Detection(self.det.x1 + dx, self.det.y1 + dy,
                         self.det.x2 + dx, self.det.y2 + dy,
                         self.det.confidence)

    def absorb(self, det: Detection):
        old_cx, old_cy = self.det.center
        new_cx, new_cy = det.center
        a = VELOCITY_SMOOTHING
        self.vx = a * (new_cx - old_cx) + (1 - a) * self.vx
        self.vy = a * (new_cy - old_cy) + (1 - a) * self.vy
        self.prev_point = self.det.ground_point
        self.det = det
        self.hits += 1
        self.misses = 0

    def coast(self):
        """The track found no match -- carry it forward on inertia."""
        self.misses += 1
        self.det = self.predict()


class IouTracker:
    def __init__(self, cfg: dict):
        self.iou_threshold = float(cfg.get("iou_threshold", 0.2))
        self.max_misses = int(cfg.get("max_misses", 8))
        self.min_hits = int(cfg.get("min_hits", 3))
        self.distance_gate = float(cfg.get("distance_gate", 1.2))
        self.size_ratio_limit = float(cfg.get("size_ratio_limit", 2.5))
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)

    def update(self, detections: list[Detection]) -> list[Track]:
        predictions = [t.predict() for t in self.tracks]
        pairs = sorted(
            ((iou(pred, det), ti, di)
             for ti, pred in enumerate(predictions)
             for di, det in enumerate(detections)),
            key=lambda p: p[0],
            reverse=True,
        )

        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for score, ti, di in pairs:
            if score < self.iou_threshold:
                break
            if ti in used_tracks or di in used_dets:
                continue
            self.tracks[ti].absorb(detections[di])
            used_tracks.add(ti)
            used_dets.add(di)

        # Second pass on centre distance. On small objects the detector fires
        # every other frame, and the box travels far enough that no overlap is
        # left at all. Without this pass a single vehicle's track shatters into
        # several, and every fragment gets counted again.
        self._match_by_distance(predictions, detections, used_tracks, used_dets)

        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks:
                track.coast()

        for di, det in enumerate(detections):
            if di not in used_dets:
                self.tracks.append(
                    Track(id=next(self._ids), det=det, min_hits=self.min_hits))

        self.tracks = [t for t in self.tracks
                       if t.misses <= self.max_misses and self._in_frame(t)]
        return self.tracks

    def _match_by_distance(self, predictions, detections,
                           used_tracks: set[int], used_dets: set[int]):
        """Second chance for those that ran out of geometric overlap."""
        candidates = []
        for ti, pred in enumerate(predictions):
            if ti in used_tracks:
                continue
            pcx, pcy = pred.center
            for di, det in enumerate(detections):
                if di in used_dets:
                    continue
                dcx, dcy = det.center
                dist = ((pcx - dcx) ** 2 + (pcy - dcy) ** 2) ** 0.5
                gate = self.distance_gate * max(pred.width, det.width, 1)
                if dist > gate:
                    continue
                # boxes must not differ in size by a large factor
                ratio = max(pred.width, det.width) / max(min(pred.width, det.width), 1)
                if ratio > self.size_ratio_limit:
                    continue
                candidates.append((dist, ti, di))

        for _dist, ti, di in sorted(candidates):
            if ti in used_tracks or di in used_dets:
                continue
            self.tracks[ti].absorb(detections[di])
            used_tracks.add(ti)
            used_dets.add(di)

    @staticmethod
    def _in_frame(track: Track) -> bool:
        """Tracks that left the frame must not coast on forever."""
        return track.det.x2 > 0 and track.det.y2 > 0

    @property
    def active(self) -> list[Track]:
        """Confirmed and seen in the current frame -- these are counted."""
        return [t for t in self.tracks if t.misses == 0 and t.confirmed]

    @property
    def visible(self) -> list[Track]:
        """Everything seen in the current frame -- drawn, young tracks included."""
        return [t for t in self.tracks if t.misses == 0]
