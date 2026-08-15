"""Video ingest through ffmpeg with hardware decoding.

ffmpeg writes raw BGR frames into a pipe already scaled to the size we need,
so Python never sees a full-resolution frame and spends no CPU rescaling
large images.

The timestamp is taken the moment the frame is read and travels with it
through the pipeline: public cameras do not deliver a constant frame rate,
so the nominal FPS cannot be trusted.
"""
from __future__ import annotations
import logging
import os
import select
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    seq: int
    ts: float
    image: np.ndarray


class FrameSource:
    """Reads frames from ffmpeg, reconnecting when the stream breaks."""

    def __init__(self, cfg: dict):
        self.url = cfg["url"]
        self.width = int(cfg["width"])
        self.height = int(cfg["height"])
        self.reconnect_min = float(cfg.get("reconnect_min_s", 2))
        self.reconnect_max = float(cfg.get("reconnect_max_s", 60))
        self.read_timeout = float(cfg.get("read_timeout_s", 15))
        # Overall budget for assembling one frame. It is never extended on
        # incoming chunks, otherwise a trickling source holds the read open
        # forever. See _read_exact.
        self.frame_timeout = float(cfg.get("frame_timeout_s",
                                           self.read_timeout * 2))
        self.frame_bytes = self.width * self.height * 3

        self._proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._seq = 0
        self.reconnects = 0
        self.last_frame_ts = 0.0

    def _spawn(self) -> subprocess.Popen:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            # ffmpeg does not tear down a wedged TLS read on its own: it keeps
            # dribbling whatever it has already parsed into the pipe. rw_timeout
            # (microseconds) makes it fail instead, and then we do the
            # reconnect ourselves -- far cheaper than waiting for the watchdog.
            "-rw_timeout", str(int(self.read_timeout * 1_000_000)),
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-i", self.url,
            "-vf", f"scale={self.width}:{self.height}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        log.info("starting ffmpeg: %s", self.url)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, bufsize=0)
        # stderr used to go to DEVNULL, which left nothing to diagnose a source
        # failure with. Draining it is needed anyway: with -loglevel error the
        # stream is quiet, but if it ever filled up ffmpeg would block on write.
        threading.Thread(target=self._drain_stderr, args=(proc,),
                         name="ffmpeg-stderr", daemon=True).start()
        return proc

    def _drain_stderr(self, proc: subprocess.Popen):
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    log.warning("ffmpeg: %s", line)
        except Exception:  # noqa: BLE001
            pass

    def _read_exact(self, stream, n: int) -> bytes | None:
        """Read one whole frame, but never wait forever.

        The pipe delivers data in chunks, so a frame is assembled piece by
        piece. The time limit here is essential: if the HLS source stalls, the
        read blocks forever, the pipeline freezes and it ends with the watchdog
        restarting the whole process -- 14 seconds of model recompilation for
        the stick. Reconnecting a single ffmpeg is incomparably cheaper, so a
        hiccup of the source is caught right here.

        One timeout per chunk is not enough. It is pushed forward on every
        chunk received, so a source that trickles a few bytes at a time holds
        the read open indefinitely and the frame is never completed: no
        reconnect happens, the watchdog sees a frozen pipeline and kills the
        process once dead_timeout expires. That is exactly what produced the
        emergency restarts on the night of 15 August (the journal showed
        "source reconnects 0" at the same time). Hence, on top of the per-chunk
        timeout, an overall frame deadline that is never extended.
        """
        fd = stream.fileno()
        chunks = []
        remaining = n
        idle_deadline = time.monotonic() + self.read_timeout
        frame_deadline = time.monotonic() + self.frame_timeout
        while remaining > 0:
            now = time.monotonic()
            if now >= frame_deadline:
                log.warning("frame not assembled within %.0f s (%d of %d "
                            "bytes) -- reconnecting",
                            self.frame_timeout, n - remaining, n)
                return None
            wait = min(idle_deadline, frame_deadline) - now
            if idle_deadline - now <= 0:
                log.warning("source silent for %.0f s -- reconnecting",
                            self.read_timeout)
                return None
            if not select.select([fd], [], [], wait)[0]:
                continue
            chunk = os.read(fd, remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
            idle_deadline = time.monotonic() + self.read_timeout
        return b"".join(chunks)

    def frames(self):
        """Endless frame generator that reconnects on failure."""
        backoff = self.reconnect_min
        while not self._stop.is_set():
            try:
                self._proc = self._spawn()
                got_any = False
                while not self._stop.is_set():
                    buf = self._read_exact(self._proc.stdout, self.frame_bytes)
                    if buf is None:
                        break
                    got_any = True
                    backoff = self.reconnect_min
                    image = np.frombuffer(buf, np.uint8).reshape(
                        (self.height, self.width, 3))
                    self._seq += 1
                    self.last_frame_ts = time.monotonic()
                    yield Frame(self._seq, self.last_frame_ts, image)
                if not got_any:
                    log.warning("stream delivered no frames at all")
            except Exception:  # noqa: BLE001
                log.exception("stream read error")
            finally:
                self._kill()

            if self._stop.is_set():
                break
            self.reconnects += 1
            log.warning("reconnecting in %.0f s (attempt %d)",
                        backoff, self.reconnects)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, self.reconnect_max)

    def _kill(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def stop(self):
        self._stop.set()
        self._kill()
