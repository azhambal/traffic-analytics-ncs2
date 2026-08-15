"""Pipeline assembly and the main loop.

Threads: reading frames and feeding the stick is one thread; parsing results,
tracking, counting and rendering is the main one; HTTP has its own pool.
The heavy stages (decoding in a subprocess, inference in a C++ plugin) do not
hold the GIL -- only the tracker runs under it.
"""
from __future__ import annotations
import collections
import logging
import os
import signal
import threading
import time

import cv2

from . import config as config_module
from .counter import LineCounter
from .detector import AttributeClassifier, Detector
from .render import Renderer
from .source import FrameSource
from .tracker import IouTracker
from .web import StreamBuffer, WebServer

log = logging.getLogger(__name__)

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
MAX_CLASSIFY_PER_FRAME = 2
SUMMARY_INTERVAL = 300  # summary every 5 minutes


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

    def offer(self, image, overlay):
        with self._cond:
            if self._item is not None:
                self.dropped += 1
            self._item = (image, overlay)
            self._cond.notify()

    def take(self, timeout: float):
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item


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

        self.tracker = IouTracker(self.cfg.tracker)
        self.counter = LineCounter(self.cfg.lines, self.width, self.height)
        self.renderer = Renderer(self.counter, src.get("name", ""))

        web_cfg = self.cfg.web
        self.stream = StreamBuffer()
        self.web = WebServer(web_cfg, self.stream, self.stats)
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
        self._frames_out = 0
        self._frames_rendered = 0
        self._stick_temp = 0.0
        self._temp_checked = 0.0
        self._last_summary = time.monotonic()
        self._summary_baseline = 0

    # ----------------------------------------------------------------- threads

    def _capture_loop(self):
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                self._frames_in += 1
                self.detector.submit(frame)
        except Exception:  # noqa: BLE001
            log.exception("frame reader thread died")
        finally:
            self.detector.close()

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

    def _maybe_publish(self, image, tracks):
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
        self._render_slot.offer(image, self.renderer.snapshot(tracks,
                                                              self.stats_light()))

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

    def stats_light(self) -> dict:
        return {
            "fps": self.fps,
            "active_tracks": len(self.tracker.active),
            "total": self.counter.total_count,
            "stick_temp": self._stick_temp,
        }

    def stats(self) -> dict:
        data = self.counter.snapshot()
        data.update({
            "source": self.cfg.source.get("name", ""),
            "resolution": f"{self.width}x{self.height}",
            "fps": round(self.fps, 1),
            "active_tracks": len(self.tracker.active),
            "frames_in": self._frames_in,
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
            "tracks": [
                {
                    "id": t.id,
                    "type": t.vehicle_type or "-",
                    "color": t.color or "-",
                    "confidence": round(t.det.confidence, 2),
                    "box": [t.det.x1, t.det.y1, t.det.x2, t.det.y2],
                }
                for t in self.tracker.active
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
                f"{line.name}: {sum(self.counter.totals[line.name].values())}"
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

        The dead_timeout backstop catches the case where reconnecting does not
        help either.
        """
        last_in = last_out = -1
        in_changed = out_changed = time.monotonic()

        while not self._stop.wait(5):
            now = time.monotonic()
            if self._frames_in != last_in:
                last_in, in_changed = self._frames_in, now
            if self._frames_out != last_out:
                last_out, out_changed = self._frames_out, now

            submitting = now - in_changed < 15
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
        log.critical(reason + " (received %d, processed %d, "
                     "source reconnects %d) -- exiting, systemd will restart",
                     value, self._frames_in, self._frames_out,
                     self.source.reconnects)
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
        log.info("pipeline started")

        try:
            for frame, detections in self.detector.results():
                if self._stop.is_set():
                    break
                self._frames_out += 1
                self._last_progress = time.monotonic()
                self._frame_times.append(self._last_progress)
                self._poll_stick_temp()
                tracks = self.tracker.update(detections)
                active = self.tracker.active
                self._classify_new(frame.image, active)
                for event in self.counter.update(active):
                    # Deliberately DEBUG, not INFO: at a daytime peak this is
                    # ~100 lines per minute, and the journal is persistent --
                    # every line turns into a write to the SD card. With the
                    # power dips on this board, active writing to the card is
                    # also the main risk of corrupting the filesystem.
                    # A periodic summary goes out instead of an event stream.
                    log.debug("crossing: track #%d, %s, %s, %s",
                              event.track_id, event.line,
                              event.direction, event.vehicle_type)
                self._maybe_log_summary()
                self._maybe_publish(frame.image, self.tracker.visible)
        except Exception:  # noqa: BLE001
            log.exception("main loop died")
        finally:
            self.shutdown()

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
