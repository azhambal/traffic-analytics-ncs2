"""The whole pipeline, without the stick and without ffmpeg.

The detector is replaced by background subtraction: it receives the same ROI
crop and returns boxes in the same normalised coordinates of the network input
as the SSD does. This checks exactly what cannot be checked piecewise -- the
conversion of coordinates from the crop back to the frame, routing results to
their bands, the band masks, counting on a line, and the whole state machine
around PTZ.

It can be run on a machine with no NCS2: openvino is replaced by a stub.
"""
import json
import logging
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sample  # noqa: E402

sample.stub_openvino()
sample.add_service_to_path()
from traffic import app as app_module          # noqa: E402
from traffic.detector import Detection         # noqa: E402
from traffic.source import Frame               # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(levelname)-7s %(name)s: %(message)s")

FRAMES = sample.colour_frames()
H, W = FRAMES.shape[1:3]
FAILED = []


def check(value, what):
    if not value:
        FAILED.append(what)
    return bool(value)


def wait_for(predicate, timeout, what):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.25)
    print(f"!! timed out waiting for: {what}")
    return False


class FakeSource:
    """Loops the recorded frames, and can fake a camera move."""

    def __init__(self, cfg):
        self.reconnects = 0
        self.shift = (0, 0)
        self.stopped = False

    def frames(self):
        seq = 0
        while not self.stopped:
            for frame in FRAMES:
                if self.stopped:
                    return
                dx, dy = self.shift
                if (dx, dy) != (0, 0):
                    frame = cv2.warpAffine(
                        frame, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H),
                        borderMode=cv2.BORDER_REPLICATE)
                seq += 1
                yield Frame(seq, time.monotonic(), frame)
                time.sleep(0.004)

    def stop(self):
        self.stopped = True


class FakeDetector:
    """Background subtraction instead of the SSD, same interface."""

    def __init__(self, cfg, width, height):
        self.core = None
        self.frame_w, self.frame_h = width, height
        self.net_w = self.net_h = 384
        self.dropped_out_of_order = self.dropped_backpressure = 0
        self._sub, self._out = {}, []
        self._closed = False
        self.submitted = []

    def submit(self, frame, band=0, roi=None):
        if roi is None:
            roi = (0, 0, self.frame_w, self.frame_h)
        self.submitted.append((band, roi))
        x1, y1, x2, y2 = roi
        crop = cv2.resize(np.ascontiguousarray(frame.image[y1:y2, x1:x2]),
                          (self.net_w, self.net_h))
        sub = self._sub.get(band)
        if sub is None:
            sub = self._sub[band] = cv2.createBackgroundSubtractorMOG2(
                history=120, varThreshold=40, detectShadows=False)
        fg = sub.apply(crop)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        dets = []
        for k in range(1, count):
            bx, by, bw, bh, area = stats[k]
            if area < 900 or bw < 20 or bh < 20:
                continue
            # exactly what the SSD returns: fractions of the network input
            dets.append(Detection(
                int(x1 + bx / self.net_w * (x2 - x1)),
                int(y1 + by / self.net_h * (y2 - y1)),
                int(x1 + (bx + bw) / self.net_w * (x2 - x1)),
                int(y1 + (by + bh) / self.net_h * (y2 - y1)), 0.9))
        self._out.append((frame, band, dets))

    def results(self):
        while not self._closed:
            if self._out:
                yield self._out.pop(0)
            else:
                time.sleep(0.002)

    @property
    def pending(self):
        return len(self._out)

    def close(self):
        self._closed = True

    def release(self):
        pass


app_module.FrameSource = FakeSource
app_module.Detector = FakeDetector
app_module.signal.signal = lambda *a: None      # only main installs handlers

cfg = json.loads((sample.SERVICE / "config.json").read_text(encoding="utf-8"))
cfg["classifier"]["enabled"] = False
cfg["calibration"].update({"file": str(sample.CACHE / "pipeline_cal.json"),
                           "sample_seconds": 25, "min_seconds": 12,
                           "min_vectors": 1200})
cfg["ptz"]["still_seconds"] = 1.0
cfg["web"]["port"] = 8099
# the recorded frames alone weigh half a gigabyte -- the memory watchdog here
# is not about the service
cfg["memory_limit_mb"] = 8000
config_path = sample.CACHE / "pipeline_config.json"
Path(cfg["calibration"]["file"]).unlink(missing_ok=True)
config_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

application = app_module.Application(str(config_path))
print(f"\nstarting state: {application.state}\n")
threading.Thread(target=application.run, name="main", daemon=True).start()

# 1. calibration from scratch
check(wait_for(lambda: application.state == app_module.COUNTING, 150,
               "transition to counting"), "first calibration completed")
cal = application.calibration
print(f"\n1. calibration: source={cal.source}, bands={len(cal.bands)}, "
      f"lines={len(application.counter.lines)}")
for band in application.bands:
    print(f"   {band.band.name}: ROI {band.roi}, mask "
          f"{0 if band.mask is None else int(band.mask.sum())} px")
check(len(application.counter.lines) == 2, "two counting lines")

# 2. detections land in the frame and in their own band
time.sleep(20)
bands_used = {b for b, _ in application.detector.submitted[-40:]}
print(f"\n2. crops in turn: bands {sorted(bands_used)}")
check(bands_used == set(range(len(application.bands))), "both bands get frames")
stats = application.stats()
print(f"   {stats['active_tracks']} tracks, {stats['total']} counted")
check(stats["total"] > 0, "counting is running")
for track in stats["tracks"]:
    x1, y1, x2, y2 = track["box"]
    inside = 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H
    print(f"   track #{track['id']} ({track['band']}): {track['box']}, "
          f"in frame: {inside}")
    check(inside, f"box of track #{track['id']} is within the frame")
for band in application.bands:
    for track in band.tracker.active:
        check(band.owns(track.det), f"track #{track.id} inside its own band mask")

# 3. camera move
before = application.counter.total_count
application.source.shift = (30, -18)
check(wait_for(lambda: application.state == app_module.PAUSED, 20, "pause"),
      "camera move noticed, counting paused")
print(f"\n3. camera moved -> '{application.state}', {before} before the move")

# Submissions are counted only while the state really is PAUSED: the pause
# lasts a few seconds, and a plain sleep would already have caught counting
# resuming.
grew, samples, seen = 0, 0, None
deadline = time.time() + 10
while time.time() < deadline:
    if application.state == app_module.PAUSED:
        now = len(application.detector.submitted)
        if seen is not None:
            grew += now - seen
        seen, samples = now, samples + 1
    elif seen is not None:
        break
    time.sleep(0.02)
print(f"   over {samples} samples during the pause, frames sent to the stick: {grew}")
check(samples > 5, "the pause was measurable")
check(grew == 0, "no frames go to the stick during the pause")

check(wait_for(lambda: application.state != app_module.PAUSED, 60, "exit"),
      "camera recognised as settled")
print(f"   after settling: '{application.state}', calibration "
      f"'{application.calibration.source}', {application._shifts} shifts, "
      f"{application._recalibrations} recalibrations")
check(application._shifts == 1, "a pure pan was cured by shifting")
check(application.state == app_module.COUNTING, "counting resumed")
check(application.counter.total_count >= before, "the count was not lost")
check(len(application.counter.epochs) >= 1, "an epoch was recorded")
print(f"   count {application.counter.total_count} >= {before}, "
      f"{len(application.counter.epochs)} epochs: "
      f"'{application.counter.epochs[0]['reason']}'")

after_shift = application.counter.total_count
time.sleep(25)
print(f"   {application.counter.total_count - after_shift} more counted in the "
      f"25 s after the shift")
check(application.counter.total_count > after_shift, "counting runs after the shift")

# 4. rendering
overlay = application.renderer.snapshot(
    [t for b in application.bands for t in b.tracker.visible],
    application.stats_light(),
    tuple(b.roi + (b.band.name,) for b in application.bands))
shown = cv2.warpAffine(FRAMES[0], np.float32([[1, 0, 30], [0, 1, -18]]),
                       (W, H), borderMode=cv2.BORDER_REPLICATE)
out = sample.CACHE / "pipeline.png"
cv2.imwrite(str(out), application.renderer.draw(shown, overlay))
print(f"\n4. drawn: {len(overlay.boxes)} boxes, {len(overlay.lines)} lines, "
      f"{len(overlay.rois)} crops -> {out}")
check(len(overlay.rois) == 2 and len(overlay.lines) == 2, "the overlay is complete")

# 5. operator commands
r = application.command("directions", {"band": 0, "positive": "east"})
print(f"\n5. labels: {r} -> '{application.counter.lines[0].positive_direction}'")
check(r["ok"] and application.counter.lines[0].positive_direction == "east",
      "direction labelled by hand")
check(Path(cfg["calibration"]["file"]).exists(), "calibration saved to file")
r = application.command("recalibrate", {})
print(f"   recalibration: {r}, state '{application.state}'")
check(r["ok"] and application.state == app_module.CALIBRATING,
      "recalibration on command")
check(wait_for(lambda: application.state == app_module.COUNTING, 150,
               "second calibration"), "second calibration completed")
print(f"   after the second calibration: '{application.state}', source "
      f"'{application.calibration.source}'")

application._stop.set()
application.source.stop()
print("\n" + ("all passed" if not FAILED else "failed:\n  - " + "\n  - ".join(FAILED)))
sys.exit(0 if not FAILED else 1)
