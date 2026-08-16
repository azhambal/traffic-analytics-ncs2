"""Vehicle detection and classification on the NCS2.

Async mode is mandatory: run synchronously, vehicle-detection-0201 gives
8.5 FPS; asynchronously with two streams it gives 17.7. The price is that
results arrive out of order, hence the reordering buffer on the output --
the tracker must receive frames in strict chronological order.
"""
from __future__ import annotations
import logging
import threading
from dataclasses import dataclass

import cv2
import numpy as np
from openvino.runtime import AsyncInferQueue, Core

from .source import Frame

log = logging.getLogger(__name__)


def to_blob(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Frame -> NCHW float32 tensor in a single OpenCV call.

    cv2.resize + numpy .transpose() + .astype(float32) looks equivalent but
    costs several times more: numpy does the axis permutation and the type
    conversion as separate passes over memory, and on a Cortex-A53 that is a
    noticeable NEON load -- the very load that drops the voltage on a Pi 3.
    blobFromImage does all of it in one optimised pass.

    Routing preprocessing through PrePostProcessor with a u8 NHWC input was
    tried: the MYRIAD plugin degrades to ~1 frame per second on such an input,
    so float32 NCHW stays.
    """
    return cv2.dnn.blobFromImage(image, scalefactor=1.0, size=(width, height),
                                 swapRB=False, crop=False)


VEHICLE_TYPES = ("car", "van", "truck", "bus")
VEHICLE_COLORS = ("white", "gray", "yellow", "red", "green", "blue", "black")


@dataclass
class Detection:
    """A box in pixels of the source frame."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def ground_point(self) -> tuple[float, float]:
        """Centre of the bottom edge -- where the vehicle touches the road."""
        return ((self.x1 + self.x2) / 2, float(self.y2))


class Detector:
    """Asynchronous detector that restores frame order."""

    def __init__(self, cfg: dict, frame_w: int, frame_h: int):
        self.threshold = float(cfg.get("threshold", 0.45))
        self.frame_w, self.frame_h = frame_w, frame_h

        self.core = Core()
        model = self.core.read_model(cfg["model"])
        device = cfg.get("device", "MYRIAD")
        options = ({"MYRIAD_THROUGHPUT_STREAMS": str(cfg.get("streams", 2))}
                   if device == "MYRIAD" else {})
        self.compiled = self.core.compile_model(model, device, options)
        self.nreq = self.compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
        self.net_h = self.compiled.inputs[0].shape[2]
        self.net_w = self.compiled.inputs[0].shape[3]
        log.info("detector %s: input %dx%d, requests %d",
                 device, self.net_w, self.net_h, self.nreq)

        self.queue = AsyncInferQueue(self.compiled, self.nreq)
        self.queue.set_callback(self._on_done)

        # reordering
        self._lock = threading.Condition()
        self._pending: dict[int, tuple[Frame, int, list[Detection]]] = {}
        self._next_seq: int | None = None
        self._closed = False
        self.dropped_out_of_order = 0
        self.dropped_backpressure = 0
        # The buffer cap is mandatory. The stick returns results at its own
        # pace, unrelated to how fast we consume them: an infer request is
        # freed as soon as its callback fires. If consumption falls even
        # slightly behind, frames pile up here, and each frame is
        # 512*288*3 = 442 KB. On a board with 909 MB and no swap, half a
        # minute of lag eats all the memory.
        self.max_pending = int(cfg.get("max_pending", self.nreq * 3))

    def _on_done(self, request, userdata):
        frame, band, roi = userdata
        try:
            # An SSD output is always 200 rows, of which a handful matter.
            # Walking them in Python every frame is expensive: 3000 iterations
            # per second touching numpy scalars. Cut by threshold vectorised
            # and parse only what survives.
            raw = request.get_output_tensor(0).data[0][0]
            rows = raw[raw[:, 2] >= self.threshold]
            # The network returns fractions of its own input, and that input
            # is an ROI crop. So the boxes have to be scaled back up to the
            # crop size and shifted by its origin: further down the pipeline
            # everything lives in full-frame coordinates, and neither the
            # tracker nor the lines need to know an ROI ever existed.
            rx1, ry1, rx2, ry2 = roi
            scale = np.array([rx2 - rx1, ry2 - ry1, rx2 - rx1, ry2 - ry1])
            offset = np.array([rx1, ry1, rx1, ry1])
            boxes = (rows[:, 3:7] * scale + offset).astype(np.int32)
            np.clip(boxes, [0, 0, 0, 0],
                    [self.frame_w, self.frame_h, self.frame_w, self.frame_h],
                    out=boxes)
            dets = [
                Detection(int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(c))
                for b, c in zip(boxes, rows[:, 2])
            ]
        except Exception:  # noqa: BLE001
            log.exception("failed to parse inference result")
            dets = []

        with self._lock:
            self._pending[frame.seq] = (frame, band, dets)
            self._lock.notify_all()

    def submit(self, frame: Frame, band: int = 0,
               roi: tuple[int, int, int, int] | None = None):
        """Hand a frame to the stick. roi=None means the whole frame.

        The crop has to be contiguous in memory: a numpy slice is not, and
        blobFromImage on a non-contiguous array either copies it itself or
        crashes -- depending on the OpenCV build. A copy of the crop costs
        tens of kilobytes, which is cheaper than either outcome.
        """
        if roi is None:
            roi = (0, 0, self.frame_w, self.frame_h)
        x1, y1, x2, y2 = roi
        image = frame.image
        if (x1, y1, x2, y2) != (0, 0, self.frame_w, self.frame_h):
            image = np.ascontiguousarray(image[y1:y2, x1:x2])
        blob = to_blob(image, self.net_w, self.net_h)
        if self._next_seq is None:
            self._next_seq = frame.seq
        self.queue.start_async({0: blob}, userdata=(frame, band, roi))

    def _drop_stale(self):
        """Throw away the backlog, keeping only the freshest frames.

        Catching up on a backlog is pointless: what has to be shown and
        counted is the present moment, not what happened half a second ago.
        A gap in the tracks beats running the whole board out of memory.
        """
        keep_from = max(self._pending) - self.nreq
        stale = [seq for seq in self._pending if seq < keep_from]
        for seq in stale:
            del self._pending[seq]
        self.dropped_backpressure += len(stale)
        self._next_seq = min(self._pending)

    def results(self):
        """Yields (frame, band, detections) in strictly increasing frame order."""
        while True:
            with self._lock:
                while not self._closed:
                    # Overflow has to be checked BEFORE the expected-sequence
                    # check, otherwise it never fires: while frames arrive in
                    # order the expected number is always present, we break out
                    # every time and the growing buffer goes unnoticed. That is
                    # precisely what took the board down.
                    if len(self._pending) > self.max_pending:
                        self._drop_stale()
                        break
                    if self._next_seq is not None and self._next_seq in self._pending:
                        break
                    # if more has piled up than there are requests in flight,
                    # the frame is gone for good -- skip over the hole
                    if len(self._pending) > self.nreq:
                        oldest = min(self._pending)
                        self.dropped_out_of_order += oldest - (self._next_seq or oldest)
                        self._next_seq = oldest
                        break
                    self._lock.wait(0.5)
                if self._closed and not self._pending:
                    return
                if self._next_seq not in self._pending:
                    continue
                item = self._pending.pop(self._next_seq)
                self._next_seq += 1
            yield item

    @property
    def pending(self) -> int:
        """Ready frames awaiting consumption. Growing means we cannot keep up."""
        return len(self._pending)

    def close(self):
        with self._lock:
            self._closed = True
            self._lock.notify_all()

    def release(self):
        """Release the stick in the right order.

        Without this the process dies with SIGABRT on shutdown:

            libusb/os/threads_posix.h:58: usbi_mutex_destroy:
            Assertion `pthread_mutex_destroy(mutex) == 0' failed

        On exit the interpreter unloads libusb while the MYRIAD plugin still
        holds its mutexes. By itself that happens on the way out anyway, but
        the stick is not reset cleanly and the next start gets the device in a
        half-initialised state. The order matters: first wait for outstanding
        requests, then the queue, then the compiled models, and only then Core.
        """
        try:
            self.queue.wait_all()
        except Exception:  # noqa: BLE001
            pass
        for attr in ("queue", "compiled"):
            if hasattr(self, attr):
                delattr(self, attr)


class AttributeClassifier:
    """Vehicle type and colour from a crop of the frame.

    Synchronous call: 5.9 ms per inference, and it runs a few times per track
    rather than every frame, so it does not affect the budget.
    """

    def __init__(self, cfg: dict, core: Core):
        self.min_box = int(cfg.get("min_box_px", 40))
        model = core.read_model(cfg["model"])
        self.compiled = core.compile_model(model, cfg.get("device", "MYRIAD"))
        self.net_h = self.compiled.inputs[0].shape[2]
        self.net_w = self.compiled.inputs[0].shape[3]
        self.request = self.compiled.create_infer_request()

        # outputs are told apart by width: 4 is the type, 7 is the colour
        self._type_port = self._color_port = None
        for port in self.compiled.outputs:
            if port.shape[1] == len(VEHICLE_TYPES):
                self._type_port = port
            elif port.shape[1] == len(VEHICLE_COLORS):
                self._color_port = port
        log.info("attribute classifier: input %dx%d", self.net_w, self.net_h)

    def classify(self, image: np.ndarray, det: Detection) -> tuple[str, str] | None:
        if det.width < self.min_box:
            return None
        crop = image[det.y1:det.y2, det.x1:det.x2]
        if crop.size == 0:
            return None
        self.request.infer({0: to_blob(crop, self.net_w, self.net_h)})
        vtype = VEHICLE_TYPES[int(np.argmax(
            self.request.get_tensor(self._type_port).data))]
        color = VEHICLE_COLORS[int(np.argmax(
            self.request.get_tensor(self._color_port).data))]
        return vtype, color
