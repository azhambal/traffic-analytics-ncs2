"""HTTP server: MJPEG broadcast of the annotated video plus JSON statistics.

A plain ThreadingHTTPServer, no external dependencies -- pulling a web
framework onto the board for four routes is not worth it.

Frames are encoded to JPEG only while at least one viewer is connected:
without that the board would burn cycles making JPEGs for nobody.
"""
from __future__ import annotations
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger(__name__)

BOUNDARY = "frameboundary"
WRITE_TIMEOUT = 20.0
STATIC = Path(__file__).resolve().parent.parent / "static"


class StreamBuffer:
    """The latest encoded frame plus a count of connected viewers."""

    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self.viewers = 0

    def publish(self, jpeg: bytes):
        with self._cond:
            self._jpeg = jpeg
            self._seq += 1
            self._cond.notify_all()

    def wait_for(self, last_seq: int, timeout: float = 5.0):
        """Wait for a frame newer than last_seq. Returns (None, seq) if none.

        This used to return the same frame again on timeout, and it went out to
        the viewer a second time. From the browser's side that is
        indistinguishable from a working stream: bytes keep arriving, the
        picture does not change. Now silence from the server means exactly one
        thing -- there are no new frames -- and the client can say so honestly.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq == last_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None, last_seq
                self._cond.wait(remaining)
            return self._jpeg, self._seq

    def add_viewer(self, delta: int):
        with self._cond:
            self.viewers = max(0, self.viewers + delta)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "traffic-analytics"

    # quieter logs: otherwise every MJPEG frame clutters the output
    def log_message(self, fmt, *args):
        log.debug("%s - %s", self.address_string(), fmt % args)

    def do_GET(self):  # noqa: N802
        route = self.path.split("?")[0]
        if route == "/":
            self._serve_file(STATIC / "index.html", "text/html; charset=utf-8")
        elif route == "/stream.mjpg":
            self._serve_stream()
        elif route == "/api/stats":
            self._serve_json(self.server.stats_provider())
        elif route == "/healthz":
            self._serve_json({"status": "ok"})
        else:
            self.send_error(404, "Not found")

    def do_POST(self):  # noqa: N802
        """Operator commands: recalibrate and name the directions.

        The body is read by Content-Length and with a cap: without one, any
        request that never ends the stream would wedge the handler, and there
        are only as many of those on the board as ThreadingHTTPServer manages
        to create.
        """
        route = self.path.split("?")[0]
        if not route.startswith("/api/"):
            self.send_error(404, "Not found")
            return
        handler = getattr(self.server, "command_handler", None)
        if handler is None:
            self.send_error(503, "Commands disabled")
            return
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 8192)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, OSError) as exc:
            self._serve_json({"ok": False, "error": f"request body: {exc}"})
            return
        try:
            self._serve_json(handler(route[len("/api/"):], payload))
        except Exception as exc:  # noqa: BLE001
            log.exception("command %s failed", route)
            self._serve_json({"ok": False, "error": str(exc)})

    def _serve_file(self, path: Path, content_type: str):
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404, "Not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_json(self, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_stream(self):
        buffer: StreamBuffer = self.server.stream
        # Without a timeout, writing to a viewer whose network went away blocks
        # forever: the thread hangs, the viewer count never drops, and the
        # pipeline keeps encoding JPEGs for a tab that no longer exists. On a
        # board that already struggles with power, that is wasted cycles.
        self.connection.settimeout(WRITE_TIMEOUT)
        self.close_connection = True
        buffer.add_viewer(1)
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Type",
                         f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.end_headers()
        last = -1
        try:
            while True:
                jpeg, last = buffer.wait_for(last)
                if jpeg is None:
                    continue
                self.wfile.write(f"--{BOUNDARY}\r\n".encode())
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except OSError as exc:  # drop, reset, write timeout -- all normal
            log.debug("viewer disconnected: %s", exc)
        finally:
            buffer.add_viewer(-1)


class WebServer:
    def __init__(self, cfg: dict, stream: StreamBuffer, stats_provider,
                 on_command=None):
        self.host = cfg.get("host", "0.0.0.0")
        self.port = int(cfg.get("port", 8080))
        self.httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.httpd.daemon_threads = True
        self.httpd.stream = stream
        self.httpd.stats_provider = stats_provider
        self.httpd.command_handler = on_command
        self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self.httpd.serve_forever,
                                        name="web", daemon=True)
        self._thread.start()
        log.info("web interface: http://%s:%d/", self.host, self.port)

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
