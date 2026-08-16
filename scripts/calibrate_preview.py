#!/usr/bin/env python3
"""Show what auto-calibration would decide about the current picture.

Looks at the same source as the service but does nothing to it and does not
touch the stick -- safe to run on a working board. Useful when the count looks
suspicious: it shows at once whether the right road was found, where the lines
sit, and whether the distance cutoff has eaten half of the useful frame.

    python3 scripts/calibrate_preview.py                  # 90 s from the config's camera
    python3 scripts/calibrate_preview.py --seconds 40
    python3 scripts/calibrate_preview.py --url <hls> -o /tmp/preview.png

The result is an image with the markup plus an analysis on the console. It
does not affect the service in any way: to make the service rebuild its
markup, there is POST /api/recalibrate.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SERVICE = Path(__file__).resolve().parent.parent / "service"
sys.path.insert(0, str(SERVICE))

from traffic import calibration as calib  # noqa: E402

PALETTE = [(60, 220, 60), (0, 140, 255), (255, 0, 255), (255, 255, 0)]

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
    p.add_argument("--url", help="source; taken from the config by default")
    p.add_argument("--seconds", type=float, default=90.0,
                   help="how long to accumulate motion statistics")
    p.add_argument("-o", "--out", default="calibration-preview.png")
    return p.parse_args()


def draw(cal: calib.Calibration, frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    vis = frame.copy()
    for index, band in enumerate(cal.bands):
        colour = PALETTE[index % len(PALETTE)]
        mask = band.mask(w, h)
        vis[mask > 0] = 0.35 * np.array(colour) + 0.65 * vis[mask > 0]
        roi = band.roi_px(w, h)
        cv2.rectangle(vis, roi[:2], roi[2:], colour, 1)
        if band.line is None:
            continue
        p1 = np.array([band.line[0][0] * w, band.line[0][1] * h])
        p2 = np.array([band.line[1][0] * w, band.line[1][1] * h])
        cv2.line(vis, pt(p1), pt(p2), (255, 255, 255), 2)
        centre = (p1 + p2) / 2
        flow = np.array(band.flow)
        cv2.arrowedLine(vis, pt(centre - flow * 24),
                        pt(centre + flow * 24), (255, 255, 255), 2,
                        tipLength=0.35)
    vp = cal.vanishing_point
    if vp is not None and 0 <= vp[0] < w and 0 <= vp[1] < h:
        cv2.drawMarker(vis, (int(vp[0]), int(vp[1])), (255, 255, 255),
                       cv2.MARKER_CROSS, 16, 2)
    return vis


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    args = parse_args()
    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    url = args.url or raw["source"]["url"]

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print(f"source did not open: {url}", file=sys.stderr)
        return 1
    ok, first = cap.read()
    if not ok:
        print("source delivered no frames at all", file=sys.stderr)
        return 1

    height, width = first.shape[:2]
    print(f"source {width}x{height}, accumulating for {args.seconds:.0f} s")
    calibrator = calib.Calibrator(raw.get("calibration", {}), width, height)

    prev = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    started = time.time()
    frames = 0
    while time.time() - started < args.seconds:
        ok, frame = cap.read()
        if not ok:
            print("the stream broke off", file=sys.stderr)
            break
        cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        calibrator.feed(prev, cur)
        prev = cur
        frames += 1
        if frames % 100 == 0:
            p = calibrator.progress
            print(f"  {p['seconds']:5.0f} s, {p['vectors']} vectors")
    cap.release()

    progress = calibrator.progress
    print(f"\naccumulated {progress['vectors']} vectors "
          f"over {progress['pairs']} frame pairs")
    cal = calibrator.solve()
    if cal is None:
        print("could not make out the scene -- there is little or no motion in the frame")
        return 2

    vp = cal.vanishing_point
    print(f"vanishing point: ({vp[0]:.0f}, {vp[1]:.0f}) = "
          f"({vp[0]/width:.2f}, {vp[1]/height:.2f}) of the frame")
    for band in cal.bands:
        roi = band.roi_px(width, height)
        rw, rh = roi[2] - roi[0], roi[3] - roi[1]
        print(f"\n{band.name}")
        print(f"  {band.vectors} vectors, flow "
              f"({band.flow[0]:+.2f}, {band.flow[1]:+.2f}) -- "
              f"{band.positive_direction}")
        print(f"  crop {roi} = {rw}x{rh} px, {rw*rh/(width*height)*100:.0f}% of the frame")
        print(f"  scale at the 384x384 network input: was x{384/width:.2f} "
              f"y{384/height:.2f}, now x{384/rw:.2f} y{384/rh:.2f}")
        if band.line is None:
            print("  no line")
            continue
        p1 = np.array([band.line[0][0] * width, band.line[0][1] * height])
        p2 = np.array([band.line[1][0] * width, band.line[1][1] * height])
        print(f"  line ({p1[0]:.0f},{p1[1]:.0f})-({p2[0]:.0f},{p2[1]:.0f}), "
              f"length {np.linalg.norm(p1 - p2):.0f} px")

    cv2.imwrite(args.out, draw(cal, first))
    print(f"\nimage: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
