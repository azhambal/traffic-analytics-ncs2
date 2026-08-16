"""Automatic scene analysis: where the road is, where it goes, where to count.

The camera is a PTZ and gets re-aimed without warning, so the geometry cannot
be kept in the config -- it has to be derived from the picture itself, afresh
after every move.

The order is this. Straight lines from Sobel/Hough give the vanishing point:
on a highway the edges of the asphalt, the barrier and the lane markings all
converge on it, and the median over all pairwise intersections is robust to
the fact that some of those lines are fences and posts. Carriageways are
separated not by shape but by direction: towards the horizon the roads merge
into a single blob and connected components do not pull them apart (measured:
one component of 39 thousand pixels spanning both roads), whereas clustering
the motion vectors gives two clusters 158 degrees apart.

The vectors come from sparse optical flow rather than from the detector: it
needs no stick, works before a single detection exists, and costs about 20 ms
per frame pair -- unnoticeable on a background thread.

The vanishing point is also what cuts off the distance. For a point on the
road plane the apparent size is proportional to (y - y_vanishing), so "a
vehicle smaller than a third of a near one" is simply a threshold on the frame
row, with no calibration in metres involved.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

LK_PARAMS = dict(winSize=(15, 15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                           10, 0.03))

TOWARD_CAMERA = "toward camera"
AWAY_FROM_CAMERA = "away from camera"
AGAINST_FLOW = "against flow"


@dataclass
class Band:
    """One carriageway: where to detect, what counts as its own, where the line.

    Everything in fractions of the frame, so that the calibration file does
    not depend on the resolution it was captured at.

    line=None means the band is provisional: detection in it is already
    possible, but there is nothing to count with yet -- the flow direction is
    still unknown.
    """
    name: str
    roi: tuple[float, float, float, float]      # x1, y1, x2, y2
    polygon: list[tuple[float, float]]          # carriageway contour
    line: tuple[tuple[float, float], tuple[float, float]] | None
    flow: tuple[float, float]                   # unit flow vector
    toward_camera: bool
    positive_direction: str
    negative_direction: str
    vectors: int = 0                            # how many vectors defined it

    @property
    def auto_direction(self) -> str:
        return TOWARD_CAMERA if self.toward_camera else AWAY_FROM_CAMERA

    def roi_px(self, w: int, h: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.roi
        return (max(0, int(x1 * w)), max(0, int(y1 * h)),
                min(w, int(math.ceil(x2 * w))), min(h, int(math.ceil(y2 * h))))

    def mask(self, w: int, h: int) -> np.ndarray:
        """Raster of the contour: testing a detection is a single index."""
        m = np.zeros((h, w), np.uint8)
        if len(self.polygon) >= 3:
            pts = np.array([(int(x * w), int(y * h)) for x, y in self.polygon],
                           np.int32)
            cv2.fillPoly(m, [pts], 1)
        return m


@dataclass
class Calibration:
    width: int
    height: int
    bands: list[Band]
    vanishing_point: tuple[float, float] | None
    created: float
    source: str = "auto"
    note: str = ""

    @property
    def countable(self) -> bool:
        """Whether there is at least one band that can be counted on."""
        return any(b.line is not None for b in self.bands)

    def shifted(self, dx: float, dy: float) -> "Calibration":
        """The same analysis, displaced along with the frame.

        A pure pan changes neither the road geometry nor the directions --
        only the position within the frame. Rebuilding the whole calibration
        for that (a minute and a half without counting) is pointless.
        """
        fx, fy = dx / self.width, dy / self.height
        bands = []
        for b in self.bands:
            bands.append(Band(
                name=b.name,
                roi=(b.roi[0] + fx, b.roi[1] + fy, b.roi[2] + fx, b.roi[3] + fy),
                polygon=[(x + fx, y + fy) for x, y in b.polygon],
                line=None if b.line is None else
                     ((b.line[0][0] + fx, b.line[0][1] + fy),
                      (b.line[1][0] + fx, b.line[1][1] + fy)),
                flow=b.flow, toward_camera=b.toward_camera,
                positive_direction=b.positive_direction,
                negative_direction=b.negative_direction,
                vectors=b.vectors))
        vp = None if self.vanishing_point is None else (
            self.vanishing_point[0] + dx, self.vanishing_point[1] + dy)
        return Calibration(self.width, self.height, bands, vp, self.created,
                           source="shifted",
                           note=f"shift by ({dx:+.0f}, {dy:+.0f}) px")

    def in_frame(self) -> bool:
        """Whether the geometry left the frame -- a shift no longer suffices."""
        for b in self.bands:
            if b.line is None:
                continue
            for x, y in b.line:
                if not (0.02 <= x <= 0.98 and 0.02 <= y <= 0.98):
                    return False
        return True


# ---------------------------------------------------------------- persistence

def save(cal: Calibration, path: str | Path):
    data = asdict(cal)
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: str | Path) -> Calibration | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        bands = [Band(
            name=b["name"],
            roi=tuple(b["roi"]),
            polygon=[tuple(pt) for pt in b["polygon"]],
            line=None if b.get("line") is None else
                 (tuple(b["line"][0]), tuple(b["line"][1])),
            flow=tuple(b["flow"]),
            toward_camera=bool(b["toward_camera"]),
            positive_direction=b["positive_direction"],
            negative_direction=b["negative_direction"],
            vectors=int(b.get("vectors", 0))) for b in raw["bands"]]
        vp = raw.get("vanishing_point")
        return Calibration(int(raw["width"]), int(raw["height"]), bands,
                           None if vp is None else tuple(vp),
                           float(raw.get("created", 0.0)),
                           raw.get("source", "file"), raw.get("note", ""))
    except Exception:  # noqa: BLE001
        log.exception("calibration file %s is unreadable -- treating it as absent", p)
        return None


# -------------------------------------------------------------------- analysis

def vanishing_point(gray: np.ndarray) -> tuple[float, float] | None:
    """The vanishing point from the straight lines of the frame.

    Near-horizontal and near-vertical lines are discarded: those are the
    railings of the overpass, posts and the camera's own caption overlay --
    they have nothing to do with the road, yet they produce many
    intersections.

    RANSAC would be overkill here. There are dozens of segments, all their
    pairwise intersections are computed by a single numpy cross(), and the
    median over the coordinates is robust to exactly what RANSAC is robust to.
    """
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    lines = cv2.HoughLinesP(cv2.Canny(blur, 60, 160), 1, np.pi / 180,
                            threshold=40, minLineLength=40, maxLineGap=10)
    if lines is None:
        return None
    seg = lines.reshape(-1, 4).astype(np.float64)  # 4.x gives (N,1,4), 5.x (N,4)
    ang = np.degrees(np.arctan2(seg[:, 3] - seg[:, 1],
                                seg[:, 2] - seg[:, 0])) % 180
    seg = seg[((ang > 8) & (ang < 82)) | ((ang > 98) & (ang < 172))]
    if len(seg) < 4:
        return None

    ones = np.ones(len(seg))
    homo = np.cross(np.stack([seg[:, 0], seg[:, 1], ones], 1),
                    np.stack([seg[:, 2], seg[:, 3], ones], 1))
    i, j = np.triu_indices(len(homo), 1)
    pts = np.cross(homo[i], homo[j])
    finite = np.abs(pts[:, 2]) > 1e-6          # near-parallel ones go to infinity
    pts = pts[finite, :2] / pts[finite, 2:3]
    pts = pts[(np.abs(pts[:, 0]) < 5 * w) & (np.abs(pts[:, 1]) < 5 * h)]
    if len(pts) < 10:
        return None
    return tuple(np.median(pts, axis=0))


def expand_to_aspect(roi: tuple[int, int, int, int], width: int, height: int,
                     aspect: float = 1.0) -> tuple[int, int, int, int]:
    """Grow the crop to the network input's proportions using neighbouring pixels.

    The network input is square, while a band of road is a narrow ribbon, and
    handing the ribbon over as it is means stretching it vertically several
    times harder than horizontally. Measured on the board on 15 August: the
    far band's crop of 211x77 (scale x1.8 against y5.0) produced half as many
    detections as the full frame -- 0.54x. The same crop padded to a square
    gave 0.99x, and for the near band 1.31x against 0.99x for the stretched one.

    So what wins is not pixels but undistorted proportions: the SSD is trained
    on vehicles of a normal shape and does not recognise vertically stretched
    ones. The extra area around the band does no harm -- detections that are
    not ours are cut off by the band mask anyway.
    """
    x1, y1, x2, y2 = roi
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return roi
    if w / h < aspect:
        w = min(int(round(h * aspect)), width)
    else:
        h = min(int(round(w / aspect)), height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx1 = max(0, min(int(round(cx - w / 2)), width - w))
    ny1 = max(0, min(int(round(cy - h / 2)), height - h))
    return (nx1, ny1, nx1 + w, ny1 + h)


def _ray_extent(mask: np.ndarray, centre: np.ndarray, direction: np.ndarray,
                limit: int = 400, gap: int = 6) -> tuple[float, float]:
    """How far the mask reaches from a point both ways. Gaps up to gap forgiven."""
    h, w = mask.shape[:2]
    out = []
    for sign in (1, -1):
        far, miss = 0.0, 0
        for step in range(1, limit):
            x = int(round(centre[0] + sign * direction[0] * step))
            y = int(round(centre[1] + sign * direction[1] * step))
            if not (0 <= x < w and 0 <= y < h):
                break
            if mask[y, x]:
                far, miss = float(step), 0
            else:
                miss += 1
                if miss > gap:
                    break
        out.append(far)
    return out[0], out[1]


def provisional(gray: np.ndarray, near_size_fraction: float = 0.35,
                vp_tolerance: float = 20.0) -> Calibration | None:
    """A rough road corridor from one frame, while motion statistics accumulate.

    After a camera move a full calibration takes a minute and a half, and
    looking at the whole frame for all of it is a waste: the detector does not
    pick up the small stuff near the horizon anyway, while the scale at the
    network input is lost for everything. Lines whose extension passes close
    to the vanishing point run along the road -- their extent gives the
    corridor.

    Counting on such a corridor is impossible and unnecessary: the flow
    direction cannot be derived from a single frame, and a line without a
    direction produces the appearance of a number rather than a number. Hence
    line=None -- detection runs, counting waits.
    """
    h, w = gray.shape[:2]
    vp = vanishing_point(gray)
    if vp is None:
        return None

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    lines = cv2.HoughLinesP(cv2.Canny(blur, 60, 160), 1, np.pi / 180,
                            threshold=40, minLineLength=40, maxLineGap=10)
    if lines is None:
        return None
    seg = lines.reshape(-1, 4).astype(np.float64)
    d = seg[:, 2:4] - seg[:, 0:2]
    length = np.hypot(d[:, 0], d[:, 1])
    ok = length > 1e-6
    seg, d, length = seg[ok], d[ok], length[ok]
    # distance from the vanishing point to the segment's extension
    to_vp = np.array([vp[0], vp[1]]) - seg[:, 0:2]
    dist = np.abs(d[:, 0] * to_vp[:, 1] - d[:, 1] * to_vp[:, 0]) / length
    seg = seg[dist < vp_tolerance]
    if len(seg) < 3:
        return None

    xs = np.concatenate([seg[:, 0], seg[:, 2]])
    ys = np.concatenate([seg[:, 1], seg[:, 3]])
    y_near = float(ys.max())
    y_cut = max(vp[1] + near_size_fraction * (y_near - vp[1]), 0.0)
    near = ys >= y_cut
    if near.sum() < 4:
        return None
    x1, x2 = float(xs[near].min()), float(xs[near].max())
    y1, y2 = y_cut, min(float(h), y_near + 4)
    pad = 0.04 * w
    x1, x2 = max(0.0, x1 - pad), min(float(w), x2 + pad)
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None

    roi = (x1 / w, y1 / h, x2 / w, y2 / h)
    band = Band(name="road corridor (provisional)", roi=roi,
                polygon=[(roi[0], roi[1]), (roi[2], roi[1]),
                         (roi[2], roi[3]), (roi[0], roi[3])],
                line=None, flow=(0.0, 0.0), toward_camera=False,
                positive_direction="", negative_direction="",
                vectors=int(len(seg)))
    log.info("provisional corridor from %d lines: ROI %.0f,%.0f-%.0f,%.0f",
             len(seg), x1, y1, x2, y2)
    return Calibration(w, h, [band], tuple(vp), time.time(), "hough",
                       "rough corridor, counting off until full calibration")


class Calibrator:
    """Accumulates motion and solves the problem once there is enough data.

    It keeps no frames: 512x288x3 is 442 KB, and the board has 909 MB with no
    swap. Only the vectors (four floats each) and one frame-sized accumulator
    are kept.
    """

    def __init__(self, cfg: dict, width: int, height: int):
        self.width, self.height = width, height
        self.sample_seconds = float(cfg.get("sample_seconds", 90))
        self.min_vectors = int(cfg.get("min_vectors", 2500))
        self.min_seconds = float(cfg.get("min_seconds", 30))
        self.motion_threshold = int(cfg.get("motion_threshold", 18))
        self.motion_fraction = float(cfg.get("motion_fraction", 0.02))
        self.near_size_fraction = float(cfg.get("near_size_fraction", 0.35))
        self.line_position = float(cfg.get("line_position", 0.50))
        self.line_inset = int(cfg.get("line_inset", 4))
        self.max_features = int(cfg.get("max_features", 300))
        self.max_bands = int(cfg.get("max_bands", 2))
        self.min_separation_deg = float(cfg.get("min_separation_deg", 60))

        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self._acc = np.zeros((self.height, self.width), np.float32)
            self._vecs: list[np.ndarray] = []
            self._count = 0
            self._pairs = 0
            self._started = time.monotonic()
            self._first_gray: np.ndarray | None = None

    # ------------------------------------------------------------ accumulation

    def feed(self, prev: np.ndarray, gray: np.ndarray):
        """A pair of consecutive frames. Comes from a background thread, not the pipeline.

        The frames must be consecutive. On every-other-frame pairs a near
        vehicle travels 20 px, and Lucas-Kanade with a window of 15 loses it --
        the flow is left with nothing but the slow far lanes.
        """
        if self._first_gray is None:
            self._first_gray = prev.copy()
        acc_step = (cv2.absdiff(gray, prev) > self.motion_threshold)

        pts = cv2.goodFeaturesToTrack(prev, self.max_features, 0.01, 5,
                                      blockSize=7)
        vec = None
        if pts is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **LK_PARAMS)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, **LK_PARAMS)
            # Forward-backward test: a point that does not return to where it
            # started was tracked wrongly. Without it a corner of the fence and
            # a glare on the asphalt produce vectors every bit as good as a
            # vehicle's.
            ok = ((np.abs(pts - back).reshape(-1, 2).max(1) < 1.0)
                  & (st.ravel() == 1) & (st2.ravel() == 1))
            p0 = pts.reshape(-1, 2)[ok]
            d = (nxt.reshape(-1, 2) - pts.reshape(-1, 2))[ok]
            moving = np.linalg.norm(d, axis=1) > 1.0
            if moving.any():
                vec = np.hstack([p0[moving], d[moving]]).astype(np.float32)

        with self._lock:
            self._acc += acc_step
            self._pairs += 1
            if vec is not None:
                self._vecs.append(vec)
                self._count += len(vec)

    @property
    def progress(self) -> dict:
        with self._lock:
            return {"vectors": self._count, "pairs": self._pairs,
                    "seconds": time.monotonic() - self._started}

    @property
    def ready(self) -> bool:
        p = self.progress
        if p["seconds"] >= self.sample_seconds:
            return p["vectors"] >= self.min_vectors // 2
        return (p["vectors"] >= self.min_vectors
                and p["seconds"] >= self.min_seconds)

    # ---------------------------------------------------------------- solution

    def solve(self) -> Calibration | None:
        with self._lock:
            if not self._vecs or self._pairs < 5:
                return None
            tr = np.vstack(self._vecs)
            motion = self._acc / self._pairs
            first = self._first_gray

        h, w = self.height, self.width
        road = (motion > self.motion_fraction).astype(np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if road.sum() < 0.01 * w * h:
            log.warning("calibration: almost no motion in the frame (%d px)",
                        int(road.sum()))
            return None

        vp = vanishing_point(first) if first is not None else None
        if vp is None:
            # With no vanishing point there is nothing to base the distance
            # cutoff on. The top edge of the motion is a crude substitute:
            # there is no road above it anyway.
            rows = np.nonzero(road.sum(1) > 0)[0]
            vp = (w / 2.0, float(rows.min()) if len(rows) else 0.0)
            log.warning("calibration: no vanishing point from lines, "
                        "taking the top of the motion zone y=%.0f", vp[1])

        labels, centers = self._cluster(tr)
        # First the masks of all bands, and only then the lines. The order
        # matters: the length of a line cannot be chosen without knowing where
        # the neighbouring carriageway begins, and that is only known once all
        # of them have been worked out.
        drafts = [d for d in (self._draft_band(tr[labels == k], centers[k],
                                               road, vp, k)
                              for k in range(len(centers))) if d is not None]
        if not drafts:
            log.warning("calibration: not a single band came together")
            return None

        bands: list[Band] = []
        for index, draft in enumerate(drafts):
            others = np.zeros_like(road)
            for other_index, other in enumerate(drafts):
                if other_index != index:
                    others |= other["mask"]
            band = self._finish_band(draft, road, others, vp)
            if band is not None:
                bands.append(band)
        if not bands:
            log.warning("calibration: no band produced a line")
            return None

        bands.sort(key=lambda b: -b.vectors)
        for idx, b in enumerate(bands, 1):
            b.name = f"flow {idx} ({b.auto_direction})"
        return Calibration(w, h, bands, vp, time.time(), "auto")

    def _cluster(self, tr: np.ndarray):
        """Clustering by direction of motion, k=2 with a check.

        Unit vectors are clustered rather than the displacements themselves:
        otherwise a fast near lane and a slow far one end up in different
        clusters even though they travel the same way.
        """
        ang = np.arctan2(tr[:, 3], tr[:, 2])
        data = np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        if self.max_bands < 2 or len(data) < 200:
            mean = data.mean(0)
            return np.zeros(len(data), np.int32), [mean / np.linalg.norm(mean)]

        _, lab, centers = cv2.kmeans(data, 2, None, crit, 5,
                                     cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        centers = [c / max(np.linalg.norm(c), 1e-9) for c in centers]
        sep = math.degrees(math.acos(
            float(np.clip(np.dot(centers[0], centers[1]), -1, 1))))
        if sep < self.min_separation_deg:
            # One-way traffic: two clusters here would cut a single flow in
            # half and give two lines on one road.
            log.info("calibration: flows are only %.0f degrees apart -- "
                     "treating the road as one-way", sep)
            mean = data.mean(0)
            return np.zeros(len(data), np.int32), [mean / np.linalg.norm(mean)]
        log.info("calibration: two flows, separated by %.0f degrees", sep)
        return lab, centers

    def _draft_band(self, pts: np.ndarray, centre_dir: np.ndarray,
                    road: np.ndarray, vp, index: int) -> dict | None:
        """The carriageway mask and its axis. The line is built later."""
        h, w = self.height, self.width
        if len(pts) < 200:
            log.info("calibration: cluster %d discarded, only %d vectors",
                     index, len(pts))
            return None

        # Vector density instead of the raw cloud: isolated hits on foliage
        # and shadows smear away to nothing, while the road survives.
        dens = np.zeros((h, w), np.float32)
        np.add.at(dens, (pts[:, 1].astype(int).clip(0, h - 1),
                         pts[:, 0].astype(int).clip(0, w - 1)), 1.0)
        dens = cv2.GaussianBlur(dens, (0, 0), 6)
        mask = ((dens > dens.max() * 0.10) & (road > 0)).astype(np.uint8)

        n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return None
        mask = (lbl == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                ).astype(np.uint8)

        rows = np.nonzero(mask.sum(1) > 0)[0]
        if len(rows) < 10:
            return None
        y_near = float(rows.max())
        # Apparent size ~ (y - y_vanishing). Beyond the row where a vehicle is
        # smaller than the given fraction of a near one there is no point in
        # the detector looking.
        y_cut = int(max(vp[1] + self.near_size_fraction * (y_near - vp[1]),
                        rows.min()))
        mask[:y_cut] = 0
        ys, xs = np.nonzero(mask)
        if len(ys) < 200:
            log.info("calibration: cluster %d is empty after the distance cutoff",
                     index)
            return None

        u = np.asarray(centre_dir, np.float64)
        u /= max(np.linalg.norm(u), 1e-9)
        return {"mask": mask, "u": u, "y_cut": y_cut, "index": index,
                "vectors": int(len(pts))}

    def _finish_band(self, draft: dict, road: np.ndarray,
                     others: np.ndarray, vp) -> Band | None:
        """The line across the flow and the crop around it."""
        h, w = self.height, self.width
        mask, u, index = draft["mask"], draft["u"], draft["index"]
        ys, xs = np.nonzero(mask)
        P = np.stack([xs, ys], 1).astype(np.float64)
        normal = np.array([-u[1], u[0]])

        t = P @ u
        # The line is placed closer to the camera -- vehicles are larger there
        # and the detector is more confident -- but with a margin from the edge
        # of the band: a track needs several frames on either side, otherwise
        # it never gets confirmed (min_hits) and the crossing is not counted
        # at all.
        near_at_high_t = float(t[np.argmax(ys)]) > float(np.median(t))
        q = self.line_position * 100 if near_at_high_t else (1 - self.line_position) * 100
        t_line = float(np.percentile(t, q))
        slab = np.abs(t - t_line) < 4
        if slab.sum() < 20:
            return None
        centre = u * t_line + normal * float(np.median((P @ normal)[slab]))

        # The length of the line is set by the motion mask rather than by the
        # flow density: over the calibration period nobody may drive in the
        # outermost lanes, the band comes out narrower than the road, and a
        # line that falls short silently loses whoever does drive there.
        #
        # But overshooting is harmless only while it lands on the verge. Where
        # the barrier is narrow the motion mask does not break across it, and
        # the ray runs off onto the opposite carriageway: in the 15 August
        # measurement the far band's line stretched from y=119 to y=281, that
        # is across the whole near road, and the crop followed it and swelled
        # until 82% of its area did not belong to the band at all.
        #
        # Hence two bounds. Beyond someone else's band -- never. Beyond one's
        # own -- allowed, but by no more than half again: that covers the lanes
        # that stood empty and stops the line running across the whole road if
        # the neighbouring band could not be isolated.
        own_fwd, own_back = _ray_extent(mask, centre, normal, gap=10)
        free = ((road > 0) & (others == 0)).astype(np.uint8)
        far_fwd, far_back = _ray_extent(free, centre, normal)
        fwd = min(far_fwd, own_fwd * 1.5 + 8)
        back = min(far_back, own_back * 1.5 + 8)
        if fwd + back < 12:
            log.info("calibration: cluster %d, the road is only %.0f px across",
                     index, fwd + back)
            return None
        p1 = centre + normal * fwd
        p2 = centre - normal * back
        # Clip to the frame with a small inset. A crossing is registered from
        # the pair "previous point -- current", so the vehicle has to be seen
        # on both sides of the line; right at the frame edge there is nowhere
        # to see it a second time, and such a crossing would not be counted
        # anyway.
        inset = self.line_inset
        ok, q1, q2 = cv2.clipLine(
            (inset, inset, w - 2 * inset, h - 2 * inset),
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))))
        if not ok:
            log.info("calibration: cluster %d, the line is outside the frame", index)
            return None
        p1, p2 = np.array(q1, np.float64), np.array(q2, np.float64)
        if np.linalg.norm(p1 - p2) < 12:
            log.info("calibration: cluster %d, the line is shorter than 12 px "
                     "after clipping", index)
            return None

        x1, y1, x2, y2 = xs.min(), draft["y_cut"], xs.max() + 1, ys.max() + 1
        for p in (p1, p2):  # the line must lie entirely inside the ROI
            x1, y1 = min(x1, p[0] - 2), min(y1, p[1] - 2)
            x2, y2 = max(x2, p[0] + 3), max(y2, p[1] + 3)
        x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
        x2, y2 = min(float(w), float(x2)), min(float(h), float(y2))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        poly = cv2.approxPolyDP(contour, 3, True).reshape(-1, 2)

        to_vp = np.array([vp[0], vp[1]]) - P.mean(0)
        toward = float(u @ (to_vp / max(np.linalg.norm(to_vp), 1e-9))) < 0

        # The sign in LineCounter._side is set by the order p1->p2. With this
        # construction (p2 - p1 = -normal * length) the cross product with u
        # is always positive, that is, the flow always leaves towards the
        # positive side -- the direction labelling relies on that.
        label = TOWARD_CAMERA if toward else AWAY_FROM_CAMERA
        return Band(
            name=f"flow {index + 1}",
            roi=(x1 / w, y1 / h, x2 / w, y2 / h),
            polygon=[(float(px) / w, float(py) / h) for px, py in poly],
            line=((float(p1[0]) / w, float(p1[1]) / h),
                  (float(p2[0]) / w, float(p2[1]) / h)),
            flow=(float(u[0]), float(u[1])),
            toward_camera=toward,
            positive_direction=label,
            negative_direction=AGAINST_FLOW,
            vectors=draft["vectors"])
