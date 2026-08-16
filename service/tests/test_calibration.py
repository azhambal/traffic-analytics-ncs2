"""Scene analysis on recorded frames.

What is checked is not "the code does not crash" but that the solution makes
sense: there are two bands, they separated by direction, the lines run across
the flow and are no shorter than the road, and the crop really is smaller than
the frame. An image of the markup is written alongside -- the eye catches that
faster than the numbers do.
"""
import logging
import sys

import cv2
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sample  # noqa: E402

sample.add_service_to_path()
from traffic import calibration as calib  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

GRAY, COLOUR = sample.gray_frames()
H, W = GRAY.shape[1:3]
OUT = sample.CACHE / "calibration.png"
FAILED = []


def check(value, what):
    if not value:
        FAILED.append(what)
    return bool(value)


# --- provisional corridor from a single frame
prov = calib.provisional(GRAY[0])
check(prov is not None, "corridor from straight lines was found")
if prov is not None:
    roi = prov.bands[0].roi_px(W, H)
    area = (roi[2] - roi[0]) * (roi[3] - roi[1]) / (W * H)
    print(f"corridor from straight lines: ROI {roi}, {area*100:.0f}% of the frame, "
          f"countable: {prov.countable}")
    check(area < 0.85, "the corridor is smaller than the frame after all")
    check(not prov.countable, "no counting on a corridor: directions unknown")

# --- full analysis
c = calib.Calibrator({}, W, H)
for i in range(0, len(GRAY) - 1, 3):
    c.feed(GRAY[i], GRAY[i + 1])
print(f"\naccumulated: {c.progress}")
cal = c.solve()
check(cal is not None, "calibration solved")
if cal is None:
    print("failed: calibration did not solve")
    sys.exit(1)

print(f"vanishing point: ({cal.vanishing_point[0]:.0f}, {cal.vanishing_point[1]:.0f})")
check(len(cal.bands) == 2, "both carriageways found")
check(cal.countable, "there is something to count on")

vis = COLOUR.copy()
palette = [(60, 220, 60), (0, 140, 255), (255, 0, 255)]
for k, b in enumerate(cal.bands):
    roi = b.roi_px(W, H)
    rw, rh = roi[2] - roi[0], roi[3] - roi[1]
    p1 = np.array([b.line[0][0] * W, b.line[0][1] * H])
    p2 = np.array([b.line[1][0] * W, b.line[1][1] * H])
    length = float(np.linalg.norm(p1 - p2))
    flow = np.array(b.flow)
    along = abs(float(flow @ ((p2 - p1) / max(length, 1e-6))))

    print(f"\n{b.name}: {b.vectors} vectors")
    print(f"  ROI {roi} = {rw}x{rh}, {rw*rh/(W*H)*100:.0f}% of the frame, "
          f"scale at input 384: x{384/rw:.1f} y{384/rh:.1f}")
    print(f"  line {length:.0f} px, angle to the flow "
          f"{np.degrees(np.arccos(min(1, along))):.0f} deg")

    check(rw * rh < 0.5 * W * H, f"{b.name}: crop smaller than half the frame")
    check(length > 25, f"{b.name}: line has not degenerated")
    check(along < 0.25, f"{b.name}: line across the flow, not along it")
    check(all(0 <= p[0] <= W and 0 <= p[1] <= H for p in (p1, p2)),
          f"{b.name}: line ends inside the frame")
    check(roi[0] <= min(p1[0], p2[0]) and roi[2] >= max(p1[0], p2[0]),
          f"{b.name}: line inside the crop")

    mask = b.mask(W, H)
    vis[mask > 0] = 0.35 * np.array(palette[k % 3]) + 0.65 * vis[mask > 0]
    cv2.rectangle(vis, roi[:2], roi[2:], palette[k % 3], 1)
    cv2.line(vis, p1.astype(int), p2.astype(int), (255, 255, 255), 2)
    centre = (p1 + p2) / 2
    cv2.arrowedLine(vis, (centre - flow * 24).astype(int),
                    (centre + flow * 24).astype(int), (255, 255, 255), 2,
                    tipLength=0.35)

# the bands must not overlap: otherwise one vehicle gets counted twice
if len(cal.bands) == 2:
    a, b = (band.mask(W, H) for band in cal.bands)
    overlap = int((a & b).sum())
    print(f"\nband mask overlap: {overlap} px")
    check(overlap < 0.02 * min(a.sum(), b.sum()), "the bands barely overlap")

# the directions must differ: one toward the camera, the other away
if len(cal.bands) == 2:
    check(cal.bands[0].toward_camera != cal.bands[1].toward_camera,
          "the flows run in opposite directions")

# --- the calibration file
path = sample.CACHE / "cal.json"
calib.save(cal, path)
back = calib.load(path)
check(back is not None and len(back.bands) == len(cal.bands), "the file reads back")
check(back.bands[0].roi == cal.bands[0].roi, "geometry did not drift on write")
moved = cal.shifted(10, -20)
check(abs((moved.bands[0].roi[0] - cal.bands[0].roi[0]) * W - 10) < 1e-6,
      "the markup shift is computed correctly")

cv2.imwrite(str(OUT), vis)
print(f"\nimage with the markup: {OUT}")
print("\n" + ("all passed" if not FAILED else "failed:\n  - " + "\n  - ".join(FAILED)))
sys.exit(0 if not FAILED else 1)
