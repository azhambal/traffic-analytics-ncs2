#!/usr/bin/env python3
"""Tuning the thresholds for ROI operation -- by measurement on the board, not by eye.

A crop changes two things at once, and both drag settings along with them:

* a vehicle occupies 2-3 times more pixels at the network input, so detector
  confidence rises and the old `detector.threshold` becomes too permissive;
* each band gets every other frame, that is 8-9 per second instead of 17, and
  a vehicle travels twice as far between frames -- `tracker.distance_gate`,
  sized for the old rate, is too small and tracks start to break.

The script grabs a clip from the live source, runs it through the stick using
the very same `Detector` the service uses -- first on the full frame, then on
each crop -- and prints what follows from that.

**The stick is busy with the service**: run `sudo systemctl stop
traffic-analytics` first.

    python3 scripts/tune_roi.py --seconds 60
    python3 scripts/tune_roi.py --seconds 60 --calibration /home/me/ncs2/calibration.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SERVICE = Path(__file__).resolve().parent.parent / "service"
sys.path.insert(0, str(SERVICE))

from traffic import calibration as calib      # noqa: E402
from traffic.detector import Detector         # noqa: E402
from traffic.source import Frame              # noqa: E402
from traffic.tracker import IouTracker        # noqa: E402

log = logging.getLogger("tune")
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

def pt(point) -> tuple:
    """A point for OpenCV.

    cv2 4.5 on the board accepts only a tuple: it rejects a numpy array with
    "new style getargs format but argument is not a tuple". On cv2 5.x an
    array goes through, which is why this never shows up on the development
    machine.
    """
    return (int(point[0]), int(point[1]))



def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(SERVICE / "config.json"))
    p.add_argument("--calibration",
                   help="a ready calibration file; otherwise computed from the clip")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--floor", type=float, default=0.05,
                   help="threshold below which detections are not collected at all")
    p.add_argument("-o", "--out", default="/tmp/tune-roi.png")
    return p.parse_args()


def grab(url: str, seconds: float):
    """The clip in memory as JPEGs.

    Raw frames cannot be kept: 442 KB each, which over a minute is 400 MB out
    of the 909 MB on the whole board. As JPEG the same clip weighs 20-25 MB.
    """
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        raise SystemExit(f"source did not open: {url}")
    shots = []
    started = time.time()
    while time.time() - started < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            shots.append(buf.tobytes())
    cap.release()
    if len(shots) < 60:
        raise SystemExit(f"source delivered only {len(shots)} frames")
    size = sum(len(s) for s in shots) / 1048576
    print(f"grabbed {len(shots)} frames in {time.time()-started:.0f} s, "
          f"{size:.0f} MB in memory")
    return shots


def decode(shot: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(shot, np.uint8), cv2.IMREAD_COLOR)


class Runner:
    """Runs of the clip through one and the same stick.

    The detector is created exactly once for the whole run. It must not be
    recreated between passes: after `release()` the MYRIAD plugin is left
    half-closed, and the next `compile_model` fails with "Failed to allocate
    graph: MYRIAD device is not opened".

    Frame numbering is continuous across all passes -- the reordering buffer
    in the detector expects strictly increasing numbers and would wedge
    permanently on a repeat.
    """

    def __init__(self, cfg: dict, floor: float, width: int, height: int, shots):
        det_cfg = dict(cfg["detector"])
        det_cfg["threshold"] = floor
        self.detector = Detector(det_cfg, width, height)
        self.shots = shots
        self.seq = 0
        self._results = self.detector.results()

    def run(self, roi, band: int):
        import threading
        base = self.seq
        count = len(self.shots)
        self.seq += count
        out: dict[int, list] = {}

        def feeder():
            for i, shot in enumerate(self.shots):
                self.detector.submit(
                    Frame(base + i + 1, time.monotonic(), decode(shot)), band, roi)
            self.detector.queue.wait_all()

        dropped_before = self.detector.dropped_backpressure
        thread = threading.Thread(target=feeder, daemon=True)
        started = time.time()
        thread.start()
        for _ in range(count):
            frame, _band, dets = next(self._results)
            out[frame.seq - base - 1] = dets
            if frame.seq >= base + count:
                break
        thread.join()
        elapsed = time.time() - started
        lost = self.detector.dropped_backpressure - dropped_before
        print(f"    {len(out)} of {count} frames in {elapsed:.0f} s "
              f"({len(out)/elapsed:.1f} fps)"
              + (f", {lost} lost to backpressure" if lost else ""))
        return [out.get(i, []) for i in range(count)]

    def close(self):
        self.detector.close()
        self.detector.release()


def expand_to_aspect(roi, width: int, height: int, aspect: float = 1.0):
    """Grow the crop to the network input's proportions without stretching.

    The network input is square, while a band of road is a narrow ribbon.
    Handing the ribbon over as it is means stretching it vertically several
    times harder than horizontally, and showing the detector vehicles it never
    saw in training. It is cheaper to pad the crop with neighbouring pixels to
    the required proportions: the scale then becomes equal on both axes.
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
    nx1 = int(round(cx - w / 2))
    ny1 = int(round(cy - h / 2))
    nx1 = max(0, min(nx1, width - w))       # does not fit centred -- shift it
    ny1 = max(0, min(ny1, height - h))
    return (nx1, ny1, nx1 + w, ny1 + h)


def in_mask(mask: np.ndarray, det) -> bool:
    x, y = det.ground_point
    xi, yi = int(x), int(y)
    h, w = mask.shape
    return 0 <= xi < w and 0 <= yi < h and bool(mask[yi, xi])


def threshold_table(name, per_frame, mask, frames):
    """How many detections each threshold yields -- on the road and off it.

    We have no ground-truth labelling, so the marker of a false positive is
    taken to be a ground point landing outside the carriageway: by
    construction there can be no vehicles there.
    """
    print(f"\n  {name}")
    print("   thresh  on road/frame   off road/frame   off share   median conf.")
    rows = []
    for t in THRESHOLDS:
        inside = outside = 0
        confs = []
        for dets in per_frame:
            for d in dets:
                if d.confidence < t:
                    continue
                if in_mask(mask, d):
                    inside += 1
                    confs.append(d.confidence)
                else:
                    outside += 1
        total = inside + outside
        share = outside / total if total else 0.0
        rows.append((t, inside / frames, outside / frames, share))
        print(f"   {t:4.1f}   {inside/frames:12.2f}   {outside/frames:16.2f}   "
              f"{share*100:8.1f}%   {statistics.median(confs) if confs else 0:12.2f}")
    return rows


def displacement_stats(per_frame, tracker_cfg, stride: int):
    """How far a vehicle travels per frame in fractions of its own width.

    This is exactly the quantity compared against distance_gate in the
    tracker, so the threshold has to be set above its upper tail rather than
    at "roughly double".
    """
    cfg = dict(tracker_cfg)
    cfg["distance_gate"] = 6.0      # deliberately wide: measuring, not selecting
    cfg["size_ratio_limit"] = 4.0
    tracker = IouTracker(cfg)
    ratios = []
    for i in range(0, len(per_frame), stride):
        tracker.update(per_frame[i])
        for track in tracker.tracks:
            if track.hits < 3 or track.misses:
                continue
            width = max(track.det.width, 1)
            ratios.append(math.hypot(track.vx, track.vy) / width)
    return ratios


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    shots = grab(cfg["source"]["url"], args.seconds)
    first = decode(shots[0])
    height, width = first.shape[:2]

    # --- geometry
    if args.calibration and Path(args.calibration).exists():
        cal = calib.load(args.calibration)
        print(f"calibration from {args.calibration}: {len(cal.bands)} bands")
    else:
        print("computing the calibration from this same clip...")
        calibrator = calib.Calibrator(cfg.get("calibration", {}), width, height)
        prev = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
        for shot in shots[1:]:
            cur = cv2.cvtColor(decode(shot), cv2.COLOR_BGR2GRAY)
            calibrator.feed(prev, cur)
            prev = cur
        cal = calibrator.solve()
        if cal is None:
            print("could not make out the scene", file=sys.stderr)
            return 2
    for band in cal.bands:
        roi = band.roi_px(width, height)
        rw, rh = roi[2] - roi[0], roi[3] - roi[1]
        print(f"  {band.name}: crop {roi} = {rw}x{rh}, "
              f"scale at the input x{384/rw:.2f} y{384/rh:.2f}")

    masks = [b.mask(width, height) for b in cal.bands]
    road = np.zeros((height, width), np.uint8)
    for m in masks:
        road |= m
    if len(masks) == 2:
        overlap = int((masks[0] & masks[1]).sum())
        smaller = min(int(masks[0].sum()), int(masks[1].sum()))
        print(f"  band mask overlap: {overlap} px "
              f"({overlap / max(smaller, 1) * 100:.0f}% of the smaller one)")

    # The image is written straight away, before the runs on the stick: if the
    # stick lets us down, the analysed geometry will be visible regardless.
    vis = first.copy()
    for index, band in enumerate(cal.bands):
        colour = ((60, 220, 60), (0, 140, 255), (255, 0, 255))[index % 3]
        vis[masks[index] > 0] = 0.35 * np.array(colour) + 0.65 * vis[masks[index] > 0]
        cv2.rectangle(vis, band.roi_px(width, height)[:2],
                      band.roi_px(width, height)[2:], colour, 1)
        if band.line is not None:
            p1 = np.array([band.line[0][0] * width, band.line[0][1] * height])
            p2 = np.array([band.line[1][0] * width, band.line[1][1] * height])
            cv2.line(vis, pt(p1), pt(p2), (255, 255, 255), 2)
            centre, flow = (p1 + p2) / 2, np.array(band.flow)
            cv2.arrowedLine(vis, pt(centre - flow * 22),
                            pt(centre + flow * 22), (255, 255, 255), 2,
                            tipLength=0.35)
    cv2.imwrite(args.out, vis)
    print(f"  image with the analysis: {args.out}")

    runner = Runner(cfg, args.floor, width, height, shots)
    try:
        print("\nrun on the full frame:")
        full = runner.run(None, 0)
        by_band, by_band_sq = [], []
        for index, band in enumerate(cal.bands):
            roi = band.roi_px(width, height)
            print(f"\nrun on the crop \"{band.name}\" {roi[2]-roi[0]}x{roi[3]-roi[1]}:")
            by_band.append(runner.run(roi, index))
            square = expand_to_aspect(roi, width, height)
            print(f"run on the crop with the input's proportions "
                  f"{square[2]-square[0]}x{square[3]-square[1]} {square}:")
            by_band_sq.append(runner.run(square, index))
    finally:
        runner.close()

    frames = len(shots)
    print("\n" + "=" * 78)
    print("DETECTOR THRESHOLD")
    print("=" * 78)
    threshold_table("full frame (detections across the whole road)", full, road, frames)
    for index, band in enumerate(cal.bands):
        threshold_table(f"crop \"{band.name}\"", by_band[index], masks[index], frames)

    for index, band in enumerate(cal.bands):
        threshold_table(f"crop with the input's proportions, \"{band.name}\"",
                        by_band_sq[index], masks[index], frames)

    print("\n  detections in the band's own lane, relative to the full frame:")
    print("    band                        thresh    full    crop   crop 1:1")
    for index, band in enumerate(cal.bands):
        for t in (0.3, 0.4, 0.5, 0.6):
            def count(per_frame):
                return sum(1 for dets in per_frame for d in dets
                           if d.confidence >= t and in_mask(masks[index], d))
            f_in = count(full)
            r_in = count(by_band[index])
            s_in = count(by_band_sq[index])
            print(f"    {band.name:26} {t:4.1f}  {f_in:7d}  {r_in:6d} "
                  f"({r_in/max(f_in,1):.2f}x)  {s_in:6d} ({s_in/max(f_in,1):.2f}x)")

    print("\n" + "=" * 78)
    print("TRACK DISPLACEMENT PER FRAME (in box widths) -- for distance_gate")
    print("=" * 78)
    for index, band in enumerate(cal.bands):
        kept = [[d for d in dets if d.confidence >= 0.4 and in_mask(masks[index], d)]
                for dets in by_band_sq[index]]
        for stride, label in ((1, "every frame (~15 fps)"),
                              (2, "every other frame (~8 fps, as in the service)")):
            ratios = displacement_stats(kept, cfg["tracker"], stride)
            if not ratios:
                continue
            ratios.sort()
            def q(p):
                return ratios[min(len(ratios) - 1, int(p * len(ratios)))]
            print(f"  {band.name}, {label}: {len(ratios)} samples, "
                  f"median {q(0.5):.2f}, p90 {q(0.9):.2f}, p99 {q(0.99):.2f}, "
                  f"max {ratios[-1]:.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
