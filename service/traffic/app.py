"""Pipeline assembly and the main loop.

Threads: reading frames and feeding the stick is one thread; parsing results,
tracking, counting and rendering is the main one; calibration has its own;
HTTP has its own pool. The heavy stages (decoding in a subprocess, inference
in a C++ plugin) do not hold the GIL -- only the tracker runs under it.

The camera is a PTZ, so the geometry is not fixed once and for all: it is
derived from the picture (see calibration.py) and rebuilt after every camera
move (see ptz.py). The service lives in three states: counting, calibrating,
or paused while the camera is being driven.
"""
from __future__ import annotations
import collections
import logging
import os
import signal
import threading
import time

import cv2

from . import calibration as calib
from . import config as config_module
from .config import LineConfig
from .counter import LineCounter
from .detector import AttributeClassifier, Detector
from .ptz import PtzWatch
from .render import Renderer
from .source import FrameSource
from .tracker import IouTracker
from .web import StreamBuffer, WebServer

log = logging.getLogger(__name__)

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
MAX_CLASSIFY_PER_FRAME = 2
SUMMARY_INTERVAL = 300  # summary every 5 minutes

COUNTING = "counting"
CALIBRATING = "calibrating"
PAUSED = "camera moving"


class LatestSlot:
    """Room for exactly one frame: a new one evicts the undelivered old one.

    A queue here would be a mistake. A frame weighs 442 KB, and any queue
    between a fast producer and a slow consumer on a board with 909 MB and no
    swap is a deferred death. The renderer only needs the latest frame;
    everything else is already too late to show.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._item = None
        self.dropped = 0

    def offer(self, first, second):
        with self._cond:
            if self._item is not None:
                self.dropped += 1
            self._item = (first, second)
            self._cond.notify()

    def take(self, timeout: float):
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item


class BandRuntime:
    """A carriageway with its own tracker.

    Each band must have its own tracker. Frames go to the stick one ROI at a
    time, in turn, so a shared tracker would see its band on every other frame
    and in between would consider its vehicles gone and break the tracks.
    Separate trackers each get their own evenly spaced sequence, just at half
    the rate.
    """

    def __init__(self, band: calib.Band, tracker_cfg: dict,
                 width: int, height: int, aspect: float = 1.0):
        self.band = band
        self.tracker = IouTracker(tracker_cfg)
        # What goes to the stick is not the band itself but a crop with the
        # proportions of the network input: a stretched ribbon of road is
        # served to the detector twice as badly as the full frame (measured in
        # calibration.expand_to_aspect). The band itself is unchanged -- the
        # mask cuts off whatever extra the crop brought in.
        self.band_roi = band.roi_px(width, height)
        self.roi = calib.expand_to_aspect(self.band_roi, width, height, aspect)
        self.mask = band.mask(width, height) if len(band.polygon) >= 3 else None
        self.line: LineConfig | None = None
        if band.line is not None:
            self.line = LineConfig(
                name=band.name, p1=band.line[0], p2=band.line[1],
                positive_direction=band.positive_direction,
                negative_direction=band.negative_direction)

    def owns(self, det) -> bool:
        """Whether this vehicle is ours. The ROI is rectangular, the band is not.

        A crop around a diagonal road inevitably picks up the neighbouring
        carriageway and the verge. Without this check other bands' vehicles
        would land in this band's tracker and, in the worst case, cross its
        line.
        """
        if self.mask is None:
            return True
        x, y = det.ground_point
        h, w = self.mask.shape
        xi, yi = int(x), int(y)
        if not (0 <= xi < w and 0 <= yi < h):
            return False
        return bool(self.mask[yi, xi])


class Application:
    def __init__(self, config_path: str):
        self.cfg = config_module.load(config_path)
        src = self.cfg.source
        self.width = int(src["width"])
        self.height = int(src["height"])

        self.source = FrameSource(src)
        self.detector = Detector(self.cfg.detector, self.width, self.height)

        cls_cfg = self.cfg.classifier
        self.classifier = (
            AttributeClassifier(cls_cfg, self.detector.core)
            if cls_cfg.get("enabled", True) else None)
        self.max_votes = int(cls_cfg.get("max_votes", 3))

        self.tracker_cfg = self.cfg.tracker
        self.counter = LineCounter([], self.width, self.height)
        self.bands: list[BandRuntime] = []
        self._band_turn = 0

        cal_cfg = self.cfg.calibration
        self.auto_calibration = bool(cal_cfg.get("enabled", True))
        self.calibration_path = cal_cfg.get("file", "calibration.json")
        self.calibrator = calib.Calibrator(cal_cfg, self.width, self.height)
        self.ptz = PtzWatch(self.cfg.ptz, self.width, self.height)
        self.calibration: calib.Calibration | None = None
        self.state = CALIBRATING if self.auto_calibration else COUNTING
        self.state_since = time.monotonic()
        self._calib_slot = LatestSlot()
        self._last_gray = None
        self._geometry_lock = threading.RLock()

        self.renderer = Renderer(self.counter, src.get("name", ""))

        web_cfg = self.cfg.web
        self.stream = StreamBuffer()
        self.web = WebServer(web_cfg, self.stream, self.stats,
                             on_command=self.command)
        self.stream_interval = 1.0 / float(web_cfg.get("stream_fps", 12))
        self.jpeg_quality = int(web_cfg.get("jpeg_quality", 75))

        self._render_slot = LatestSlot()
        self._stop = threading.Event()
        self._last_progress = time.monotonic()
        self.stall_timeout = float(self.cfg.raw.get("stall_timeout_s", 30))
        self.dead_timeout = float(self.cfg.raw.get("dead_timeout_s", 600))
        self.memory_limit = float(self.cfg.raw.get("memory_limit_mb", 420))
        self._frame_times: collections.deque[float] = collections.deque(maxlen=60)
        self._started = time.time()
        self._last_publish = 0.0
        self._frames_in = 0
        self._frames_submitted = 0
        self._frames_out = 0
        self._frames_rendered = 0
        self._stick_temp = 0.0
        self._temp_checked = 0.0
        self._last_summary = time.monotonic()
        self._summary_baseline = 0
        self._recalibrations = 0
        self._shifts = 0

        self._load_initial_geometry()

    # ---------------------------------------------------------------- geometry

    def _load_initial_geometry(self):
        """Where the markup comes from at startup.

        The calibration file survives a restart, and that matters:
        recompiling the model for the stick costs 14 seconds, and a fresh
        calibration a minute and a half, with no counting for all of it. If
        the viewpoint has not changed the old geometry is correct, and a
        camera that has moved will be noticed by PtzWatch anyway.
        """
        if not self.auto_calibration:
            lines = self.cfg.lines
            if lines:
                self._install(lines, [(0, 0, self.width, self.height)] * len(lines))
                log.info("auto-calibration disabled, taking %d lines from the config",
                         len(lines))
            return

        cal = calib.load(self.calibration_path)
        if cal is None:
            log.info("no calibration file -- calibrating from scratch")
            return
        if (cal.width, cal.height) != (self.width, self.height):
            log.warning("calibration was taken at %dx%d but the frame is %dx%d "
                        "-- retaking it",
                        cal.width, cal.height, self.width, self.height)
            return
        age = (time.time() - cal.created) / 3600
        self._apply(cal, f"calibration from file (taken {age:.0f} h ago)")

    def _apply(self, cal: calib.Calibration, reason: str):
        # Three parties change the geometry: the reading thread (spotted a
        # camera move), the calibration thread (finished solving) and the web
        # (an operator command). Without the lock two of them would overlap
        # and leave the band list from one analysis with the lines of another.
        with self._geometry_lock:
            self._apply_locked(cal, reason)

    def _apply_locked(self, cal: calib.Calibration, reason: str):
        aspect = self.detector.net_w / self.detector.net_h
        bands = [BandRuntime(b, self.tracker_cfg, self.width, self.height, aspect)
                 for b in cal.bands]
        lines = [b.line for b in bands if b.line is not None]
        self.calibration = cal
        self.bands = bands
        self._band_turn = 0
        self.counter.reconfigure(lines, reason)
        self.state = COUNTING if lines else CALIBRATING
        self.state_since = time.monotonic()
        log.info("geometry accepted (%s): %d bands, %d lines", reason,
                 len(bands), len(lines))
        for b in bands:
            log.info("  %s: band %s -> crop %s, line %s", b.band.name,
                     b.band_roi, b.roi,
                     "none" if b.line is None else
                     f"{b.band.line[0]}-{b.band.line[1]}")
        if cal.source not in ("hough",):
            try:
                calib.save(cal, self.calibration_path)
            except OSError:
                log.exception("could not save the calibration to %s",
                              self.calibration_path)

    def _install(self, lines: list[LineConfig], rois):
        """Manual markup from the config: there are lines but no bands as such."""
        bands = []
        for line, roi in zip(lines, rois):
            band = calib.Band(
                name=line.name,
                roi=(roi[0] / self.width, roi[1] / self.height,
                     roi[2] / self.width, roi[3] / self.height),
                polygon=[], line=(line.p1, line.p2), flow=(0.0, 0.0),
                toward_camera=False,
                positive_direction=line.positive_direction,
                negative_direction=line.negative_direction)
            bands.append(BandRuntime(band, self.tracker_cfg, self.width,
                                     self.height,
                                     self.detector.net_w / self.detector.net_h))
        self.bands = bands
        self.counter.reconfigure(lines, "markup from the config")
        self.state = COUNTING

    # --------------------------------------------------------------------- PTZ

    def _on_ptz(self, event, gray):
        with self._geometry_lock:
            self._on_ptz_locked(event, gray)

    def _on_ptz_locked(self, event, gray):
        if event.kind == "moving":
            self.state = PAUSED
            self.state_since = time.monotonic()
            for band in self.bands:
                band.tracker.tracks.clear()
            log.warning("counting stopped: the camera is being driven")
            return

        # the camera has settled
        if event.pure_shift and self.calibration is not None \
                and self.calibration.source in ("auto", "shifted", "file"):
            moved = self.calibration.shifted(event.dx, event.dy)
            if moved.in_frame():
                self._shifts += 1
                self._apply(moved, f"followed the camera by "
                                   f"({event.dx:+.0f}, {event.dy:+.0f}) px")
                return
            log.warning("after the shift the markup left the frame -- recalibrating")
        self._start_calibration(gray)

    def _start_calibration(self, gray):
        with self._geometry_lock:
            self._start_calibration_locked(gray)

    def _start_calibration_locked(self, gray):
        self._recalibrations += 1
        self.calibrator.reset()
        self.state = CALIBRATING
        self.state_since = time.monotonic()
        # While motion statistics accumulate there is no point looking at the
        # full frame: a rough corridor from the straight lines is already
        # better, and counting is off regardless.
        prov = calib.provisional(gray, self.calibrator.near_size_fraction)
        if prov is not None:
            self._apply(prov, "provisional corridor from straight lines")
            self.state = CALIBRATING
        else:
            self.calibration = None
            self.bands = []
            self.counter.reconfigure([], "recalibration")
            log.info("no corridor from straight lines -- looking at the full frame")
        self.state_since = time.monotonic()

    def command(self, name: str, payload: dict) -> dict:
        """Commands from the web interface."""
        with self._geometry_lock:
            return self._command_locked(name, payload)

    def _command_locked(self, name: str, payload: dict) -> dict:
        if name == "recalibrate":
            gray = self._last_gray
            if gray is None:
                return {"ok": False, "error": "no frames yet"}
            log.warning("recalibration on operator command")
            self._start_calibration(gray)
            return {"ok": True}
        if name == "directions":
            # A compass cannot be derived from the picture: the automation
            # only knows "toward camera" and "away from camera". A human
            # labels the points of the compass once, and the label travels
            # with the calibration.
            idx = int(payload.get("band", -1))
            if not (0 <= idx < len(self.bands)) or self.calibration is None:
                return {"ok": False, "error": "no such band"}
            band = self.calibration.bands[idx]
            band.positive_direction = str(payload.get("positive")
                                          or band.positive_direction)
            band.negative_direction = str(payload.get("negative")
                                          or band.negative_direction)
            band.name = str(payload.get("name") or band.name)
            self._apply(self.calibration, "direction labels from the operator")
            return {"ok": True}
        return {"ok": False, "error": f"unknown command {name}"}

    # ----------------------------------------------------------------- threads

    def _capture_loop(self):
        prev_gray = None
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                self._frames_in += 1

                gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
                self._last_gray = gray
                if self.auto_calibration:
                    event = self.ptz.feed(gray)
                    if event is not None:
                        self._on_ptz(event, gray)
                    if self.state == CALIBRATING and prev_gray is not None:
                        # The pair goes to its own thread: Lucas-Kanade costs
                        # tens of milliseconds, and here its delay would be
                        # the stream reading delay for the whole service.
                        self._calib_slot.offer(prev_gray, gray)
                prev_gray = gray

                if self.state == PAUSED:
                    continue
                band_index, roi = self._next_target()
                self.detector.submit(frame, band_index, roi)
                self._frames_submitted += 1
        except Exception:  # noqa: BLE001
            log.exception("frame reader thread died")
        finally:
            self.detector.close()

    def _next_target(self) -> tuple[int, tuple[int, int, int, int] | None]:
        """Whose turn it is. Bands are cycled through, one per frame.

        Two crops per frame would double the stick's work: 17.7 frames per
        second would become 9, and that with the stick already running at
        68-84 degrees C. Taking turns, each band gets its own 8-9 frames per
        second -- more than enough for a vehicle to cross a line.
        """
        bands = self.bands
        if not bands:
            return -1, None
        self._band_turn = (self._band_turn + 1) % len(bands)
        return self._band_turn, bands[self._band_turn].roi

    def _calibration_loop(self):
        """Scene analysis. Runs only between camera moves.

        The rate is limited on purpose. A frame pair costs about 60 ms on the
        board, and frames arrive every 67 ms -- without a limiter this thread
        would take a whole core for the entire minute and a half of
        calibration and take it away from the pipeline, which keeps running
        during that time. Six pairs per second is plenty: in the measurement
        the analysis converged on 444 pairs.
        """
        min_interval = float(self.cfg.calibration.get("min_pair_interval_s", 0.15))
        last_fed = 0.0
        while not self._stop.is_set():
            item = self._calib_slot.take(timeout=1.0)
            if item is None or self.state != CALIBRATING:
                continue
            now = time.monotonic()
            if now - last_fed < min_interval:
                continue
            last_fed = now
            prev, cur = item
            try:
                self.calibrator.feed(prev, cur)
            except Exception:  # noqa: BLE001
                log.exception("error accumulating motion statistics")
                continue
            if not self.calibrator.ready:
                continue
            try:
                cal = self.calibrator.solve()
            except Exception:  # noqa: BLE001
                log.exception("calibration failed to solve")
                cal = None
            if cal is None:
                p = self.calibrator.progress
                log.warning("calibration failed (%d vectors in %.0f s) -- "
                            "accumulating again", p["vectors"], p["seconds"])
                self.calibrator.reset()
                continue
            with self._geometry_lock:
                # While we were solving, the operator could have pressed
                # "recalibrate" or the camera could have moved again. In that
                # case this analysis is about the viewpoint of the day before
                # yesterday and must not be applied.
                if self.state != CALIBRATING:
                    log.info("calibration is ready but the state changed "
                             "to '%s' -- discarding the result", self.state)
                    self.calibrator.reset()
                    continue
                self._apply_locked(cal, "auto-calibration")
                self.ptz.reset(cur)
                self.calibrator.reset()

    def _classify_new(self, image, tracks):
        if not self.classifier:
            return
        budget = MAX_CLASSIFY_PER_FRAME
        for track in tracks:
            if budget <= 0:
                break
            if not track.confirmed or len(track.votes) >= self.max_votes:
                continue
            result = self.classifier.classify(image, track.det)
            if result is None:
                continue
            track.votes.append(result)
            budget -= 1
            types = collections.Counter(v[0] for v in track.votes)
            colors = collections.Counter(v[1] for v in track.votes)
            track.vehicle_type = types.most_common(1)[0][0]
            track.color = colors.most_common(1)[0][0]

    def _maybe_publish(self, image):
        """Hand the frame to the renderer. Draws and encodes nothing itself.

        Drawing and JPEG encoding used to happen right here, in the main loop,
        and that was the root cause of the outages. It is not a small amount of
        work: a frame copy, darkening a strip, labels, encoding -- and all of
        it sat between two result parses. Meanwhile the stick keeps returning
        frames at its own pace, knowing nothing about how busy we are, and they
        pile up in the reordering buffer at 442 KB each.

        That is why the service fell over exactly when someone was watching it:
        with no tab open there is no encoding and the loop keeps up; with one
        open it falls behind, memory runs out, and the board goes into the swap
        that does not exist and dies.
        """
        now = time.monotonic()
        if self.stream.viewers == 0:
            return
        if now - self._last_publish < self.stream_interval:
            return
        self._last_publish = now
        visible = [t for band in self.bands for t in band.tracker.visible]
        rois = tuple(band.roi + (band.band.name,) for band in self.bands)
        self._render_slot.offer(
            image, self.renderer.snapshot(visible, self.stats_light(), rois))

    def _render_loop(self):
        """Drawing and JPEG on their own thread. Falling behind costs frames, not memory."""
        while not self._stop.is_set():
            item = self._render_slot.take(timeout=1.0)
            if item is None:
                continue
            image, overlay = item
            try:
                annotated = self.renderer.draw(image, overlay)
                ok, buf = cv2.imencode(".jpg", annotated,
                                       [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            except Exception:  # noqa: BLE001
                log.exception("frame rendering error")
                continue
            if ok:
                self.stream.publish(buf.tobytes())
                self._frames_rendered += 1

    # -------------------------------------------------------------- statistics

    def _poll_stick_temp(self):
        """Read the stick temperature. Call ONLY from the pipeline thread.

        This is a USB device access, and it blocks if the stick has hung. That
        is exactly how the service went down: the temperature was read inside
        an HTTP request handler, and when the stick dropped out, every
        /api/stats request hung with it. The browser polled once a second,
        threads piled up, the accept queue overflowed -- which shows in the
        kernel log as "Possible SYN flooding on port 8080".

        Only the cached value is exposed now.
        """
        now = time.monotonic()
        # Every half minute, not every five seconds: this is a USB access, it
        # costs tens of milliseconds and runs right in the main loop, where it
        # lets the buffer build up. The stick temperature does not change that
        # fast anyway.
        if now - self._temp_checked <= 30:
            return
        try:
            self._stick_temp = float(
                self.detector.core.get_property("MYRIAD", "DEVICE_THERMAL"))
        except Exception:  # noqa: BLE001
            self._stick_temp = 0.0
        self._temp_checked = now

    @staticmethod
    def _rss_mb() -> float:
        """Resident memory of the process. A cheap /proc read, no USB involved."""
        try:
            with open("/proc/self/statm") as fh:
                pages = int(fh.read().split()[1])
            return pages * PAGE_SIZE / 1048576
        except OSError:
            return 0.0

    @property
    def fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    @property
    def active_tracks(self) -> int:
        return sum(len(b.tracker.active) for b in self.bands)

    def stats_light(self) -> dict:
        return {
            "fps": self.fps,
            "active_tracks": self.active_tracks,
            "total": self.counter.total_count,
            "stick_temp": self._stick_temp,
            "state": self.state,
        }

    def _calibration_stats(self) -> dict:
        cal = self.calibration
        data = {
            "state": self.state,
            "state_seconds": round(time.monotonic() - self.state_since),
            "auto": self.auto_calibration,
            "recalibrations": self._recalibrations,
            "shifts": self._shifts,
            "similarity": round(self.ptz.last_similarity, 3),
            "bands": [
                {
                    "name": b.band.name,
                    "roi": list(b.roi),
                    "line": None if b.band.line is None else
                            [list(b.band.line[0]), list(b.band.line[1])],
                    "flow": list(b.band.flow),
                    "toward_camera": b.band.toward_camera,
                    "positive": b.band.positive_direction,
                    "negative": b.band.negative_direction,
                }
                for b in self.bands
            ],
        }
        if cal is not None:
            data.update({"source": cal.source, "note": cal.note,
                         "created": cal.created,
                         "vanishing_point": None if cal.vanishing_point is None
                         else list(cal.vanishing_point)})
        if self.state == CALIBRATING:
            p = self.calibrator.progress
            data["progress"] = {
                "vectors": p["vectors"],
                "need_vectors": self.calibrator.min_vectors,
                "seconds": round(p["seconds"]),
                "need_seconds": round(self.calibrator.sample_seconds),
            }
        return data

    def stats(self) -> dict:
        data = self.counter.snapshot()
        data.update({
            "source": self.cfg.source.get("name", ""),
            "resolution": f"{self.width}x{self.height}",
            "fps": round(self.fps, 1),
            "active_tracks": self.active_tracks,
            "frames_in": self._frames_in,
            "frames_submitted": self._frames_submitted,
            "frames_rendered": self._frames_rendered,
            "reconnects": self.source.reconnects,
            "out_of_order_dropped": self.detector.dropped_out_of_order,
            "pending": self.detector.pending,
            "dropped_backpressure": self.detector.dropped_backpressure,
            "render_dropped": self._render_slot.dropped,
            "rss_mb": round(self._rss_mb()),
            "viewers": self.stream.viewers,
            "stick_temp": round(self._stick_temp, 1),
            "uptime_s": int(time.time() - self._started),
            "calibration": self._calibration_stats(),
            "tracks": [
                {
                    "id": t.id,
                    "band": b.band.name,
                    "type": t.vehicle_type or "—",
                    "color": t.color or "—",
                    "confidence": round(t.det.confidence, 2),
                    "box": [t.det.x1, t.det.y1, t.det.x2, t.det.y2],
                }
                for b in self.bands for t in b.tracker.active
            ],
        })
        return data

    def _maybe_log_summary(self):
        """A summary every SUMMARY_INTERVAL seconds instead of a line per vehicle."""
        now = time.monotonic()
        if now - self._last_summary < SUMMARY_INTERVAL:
            return
        counted = self.counter.total_count - self._summary_baseline
        if counted:
            per_line = " | ".join(
                f"{line.name}: {sum(self.counter.totals.get(line.name, {}).values())}"
                for line in self.counter.lines)
            log.info("counted %d vehicles in %.0f min (%d total). %s",
                     counted, (now - self._last_summary) / 60,
                     self.counter.total_count, per_line)
        self._last_summary = now
        self._summary_baseline = self.counter.total_count

    def _watchdog_loop(self):
        """Tells apart two different failures whose cures cost differently.

        A hung stick: frames go into start_async but results never come back --
        the plugin blocks silently, no exception. The only cure is restarting
        the process, which costs 14 seconds of recompilation.

        A lost source: nothing goes anywhere, because ffmpeg is reconnecting.
        FrameSource has its own backoff logic for that and does not need help.
        The watchdog used not to tell these apart and killed the process in the
        middle of a perfectly normal reconnect: 15 s of read timeout plus the
        backoff plus HLS spin-up is almost exactly the 30 s threshold, and the
        two raced each other. That produced a restart roughly every hour.

        What is counted is frames submitted to the stick, not frames read.
        While the camera is being driven the pipeline goes deliberately quiet:
        frames are read but sent nowhere. By frames read that is
        indistinguishable from a hung stick, and the watchdog would kill the
        process on every camera move.

        The dead_timeout backstop catches the case where reconnecting does not
        help either.
        """
        last_sub = last_out = -1
        sub_changed = out_changed = time.monotonic()

        while not self._stop.wait(5):
            now = time.monotonic()
            if self._frames_submitted != last_sub:
                last_sub, sub_changed = self._frames_submitted, now
            if self._frames_out != last_out:
                last_out, out_changed = self._frames_out, now
            if self.state == PAUSED:
                out_changed = now

            submitting = now - sub_changed < 15
            no_results = now - out_changed

            if submitting and no_results > self.stall_timeout:
                self._die("stick has returned no results for %.0f s", no_results)
            if no_results > self.dead_timeout:
                self._die("pipeline stalled for %.0f s, reconnecting did not help",
                          no_results)

            # Memory on this board is a shared resource, and running out kills
            # not the process but the whole system: there is no swap, the
            # kernel starts evicting code pages and re-reading them from the SD
            # card, load average passes 14 and sshd stops answering. That has
            # already ended in a power-cycle once. Exiting on our own is
            # incomparably cheaper.
            rss = self._rss_mb()
            if rss > self.memory_limit:
                self._die("process memory grew to %.0f MB", rss)

    def _die(self, reason: str, value: float):
        log.critical(reason + " (received %d, submitted %d, processed %d, "
                     "source reconnects %d) -- exiting, systemd will restart",
                     value, self._frames_in, self._frames_submitted,
                     self._frames_out, self.source.reconnects)
        self.source.stop()
        os._exit(1)

    # -------------------------------------------------------------------- loop

    def run(self):
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

        self.web.start()
        capture = threading.Thread(target=self._capture_loop,
                                   name="capture", daemon=True)
        capture.start()
        threading.Thread(target=self._watchdog_loop,
                         name="watchdog", daemon=True).start()
        threading.Thread(target=self._render_loop,
                         name="render", daemon=True).start()
        if self.auto_calibration:
            threading.Thread(target=self._calibration_loop,
                             name="calibration", daemon=True).start()
        log.info("pipeline started, state: %s", self.state)

        try:
            for frame, band_index, detections in self.detector.results():
                if self._stop.is_set():
                    break
                self._frames_out += 1
                self._last_progress = time.monotonic()
                self._frame_times.append(self._last_progress)
                self._poll_stick_temp()

                bands = self.bands
                if 0 <= band_index < len(bands):
                    self._process(bands[band_index], frame, detections)
                self._maybe_log_summary()
                self._maybe_publish(frame.image)
        except Exception:  # noqa: BLE001
            log.exception("main loop died")
        finally:
            self.shutdown()

    def _process(self, band: BandRuntime, frame, detections):
        mine = [d for d in detections if band.owns(d)]
        band.tracker.update(mine)
        active = band.tracker.active
        self._classify_new(frame.image, active)
        if band.line is None or self.state != COUNTING:
            return
        for event in self.counter.update(active, [band.line]):
            # Deliberately DEBUG, not INFO: at a daytime peak this is
            # ~100 lines per minute, and the journal is persistent --
            # every line turns into a write to the SD card. With the
            # power dips on this board, active writing to the card is
            # also the main risk of corrupting the filesystem.
            # A periodic summary goes out instead of an event stream.
            log.debug("crossing: track #%d, %s, %s, %s",
                      event.track_id, event.line,
                      event.direction, event.vehicle_type)

    def _on_signal(self, signum, _frame):
        log.info("received signal %d, shutting down", signum)
        self._stop.set()
        self.source.stop()
        self.detector.close()

    def shutdown(self):
        self.source.stop()
        self.web.stop()
        log.info("stopped. frames received %d, vehicles counted %d",
                 self._frames_in, self.counter.total_count)
        # The stick has to be released last and explicitly, otherwise the
        # process dies with SIGABRT from libusb -- details in Detector.release
        if self.classifier is not None:
            del self.classifier
        self.detector.release()
