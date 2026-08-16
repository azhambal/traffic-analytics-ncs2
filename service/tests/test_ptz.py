"""Watching for camera movement.

A camera move cannot be ordered up on a live source, so it is simulated on
recorded frames: a pan by shifting, a re-aim by a zoomed crop. The fourth
check matters most of all: dusk must not look like a camera move, otherwise
the service would recalibrate itself every evening.
"""
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sample  # noqa: E402

sample.add_service_to_path()
from traffic.ptz import PtzWatch  # noqa: E402

GRAY, _ = sample.gray_frames()
H, W = GRAY.shape[1:3]
CFG = {"still_seconds": 0.2, "move_frames": 3}
FAILED = []


def check(value, what):
    if not value:
        FAILED.append(what)
    return bool(value)


def shift(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H),
                          borderMode=cv2.BORDER_REPLICATE)


def run(frames, watch, pause=0.0):
    events = []
    for frame in frames:
        event = watch.feed(frame)
        if event:
            events.append(event)
        if pause:
            time.sleep(pause)
    return events


# 1. a stationary camera
w1 = PtzWatch(CFG, W, H)
events = run(GRAY[:400], w1)
print(f"1. camera still, 400 frames: {len(events)} events, "
      f"similarity {w1.last_similarity:.3f}")
check(not events, "a stationary camera must produce no events")

# 2. a pan -- should be cured by shifting the markup
w2 = PtzWatch(CFG, W, H)
run(GRAY[:200], w2)
pan = [shift(GRAY[200 + i], 40 * (i + 1) / 15, -25 * (i + 1) / 15)
       for i in range(15)]
events = run(pan, w2) + run([shift(GRAY[215 + i], 40, -25) for i in range(40)],
                            w2, pause=0.03)
kinds = [e.kind for e in events]
print(f"2. pan (+40,-25): {kinds}")
check("moving" in kinds and "settled" in kinds, "pan noticed")
settled = [e for e in events if e.kind == "settled"]
if settled:
    s = settled[0]
    print(f"   shift ({s.dx:+.1f}, {s.dy:+.1f}), response {s.response:.2f}, "
          f"cured by shifting: {s.pure_shift}")
    check(s.pure_shift, "a pure pan is cured by shifting")
    check(abs(s.dx - 40) < 3 and abs(s.dy + 25) < 3,
          "shift estimated correctly (reference taken before the pan accelerates)")

# 3. a re-aim with zoom -- not curable by shifting
w3 = PtzWatch(CFG, W, H)
run(GRAY[:200], w3)
zoom = [cv2.resize(GRAY[200 + i][40:200, 60:380], (W, H)) for i in range(60)]
events = run(GRAY[200:215][::-1], w3) + run(zoom, w3, pause=0.03)
settled = [e for e in events if e.kind == "settled"]
print(f"3. viewpoint change with zoom: {[e.kind for e in events]}")
check(settled, "re-aim noticed")
if settled:
    print(f"   cured by shifting: {settled[0].pure_shift} "
          f"(response {settled[0].response:.2f})")
    check(not settled[0].pure_shift, "a zoom must not be cured by shifting")

# 4. dusk is not a camera move
w4 = PtzWatch(CFG, W, H)
dim = [np.clip(GRAY[i].astype(np.float32) * (1 - 0.6 * i / 400), 0, 255)
       .astype(np.uint8) for i in range(400)]
events = run(dim, w4)
print(f"4. dimming by 60%: {len(events)} events, "
      f"similarity {w4.last_similarity:.3f}")
check(not events, "a slow drift of the lighting is not a camera move")

print("\n" + ("all passed" if not FAILED else "failed:\n  - " + "\n  - ".join(FAILED)))
sys.exit(0 if not FAILED else 1)
