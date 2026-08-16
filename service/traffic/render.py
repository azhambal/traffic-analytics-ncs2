"""Drawing results on top of the frame.

Labels are rasterised through PIL and cached as bitmaps. PIL was originally
required because cv2.putText's Hershey fonts cannot render Cyrillic; it stays
because a cached bitmap is far cheaper than re-rasterising text on every
frame, and because it produces better small text than Hershey does.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .tracker import Track

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
)

COLOR_BOX = (80, 220, 80)
COLOR_BOX_NEW = (120, 190, 255)
COLOR_LINE = (60, 90, 255)
COLOR_ROI = (170, 170, 90)
COLOR_HUD_BG = (28, 28, 30)


class TextCache:
    """Rasterises a string into a bitmap once and reuses it.

    The cache has to be bounded, and originally it was not. The reasoning was
    that the set of strings is small -- 4 types by 7 colours. In practice
    almost every label is unique: it contains the track number, the current
    per-line count, and the HUD string carries the frame rate, so it changes
    literally every frame. The cache grew by 36 MB per minute and ate all
    909 MB of the board in about a quarter of an hour -- along with the swap,
    which does not exist. That is where "the picture freezes" came from: memory
    ran out, the kernel started paging code to the SD card, and everything
    stopped at once.

    Only the mask is stored: the colour is mixed in by broadcasting at draw
    time, so there is no reason to keep a separate three-channel array for it.
    """

    MAX_ENTRIES = 256

    def __init__(self, size: int = 12):
        path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
        self.font = ImageFont.truetype(path, size) if path else ImageFont.load_default()
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def mask_for(self, text: str) -> np.ndarray:
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached

        left, _top, right, bottom = self.font.getbbox(text)
        w, h = max(right - left, 1), max(bottom, 1) + 2
        img = Image.new("L", (w, h), 0)
        ImageDraw.Draw(img).text((-left, 0), text, fill=255, font=self.font)
        mask = (np.array(img, dtype=np.float32) / 255.0)[..., None]

        self._cache[text] = mask
        if len(self._cache) > self.MAX_ENTRIES:
            self._cache.popitem(last=False)
        return mask

    def draw(self, image: np.ndarray, text: str, x: int, y: int,
             color=(255, 255, 255)):
        """Draws text with its top-left corner at (x, y)."""
        mask = self.mask_for(text)
        h, w = mask.shape[:2]
        x, y = max(0, x), max(0, y)
        if y + h > image.shape[0] or x + w > image.shape[1]:
            return
        region = image[y:y + h, x:x + w].astype(np.float32)
        tint = np.asarray(color, dtype=np.float32)
        image[y:y + h, x:x + w] = (region * (1 - mask) + tint * mask).astype(np.uint8)


@dataclass(frozen=True)
class Overlay:
    """Everything to draw on top of a frame, captured at a single instant.

    Drawing happens in a separate thread, and by then the tracker is already
    processing the next frame and rewriting its Track objects in place.
    Reading them from another thread means drawing a mixture of two frames,
    so plain immutable values go in here instead.
    """
    boxes: tuple          # (x1, y1, x2, y2, label or None)
    lines: tuple          # (x1, y1, x2, y2, label)
    rois: tuple           # (x1, y1, x2, y2, band name)
    hud: str


class Renderer:
    def __init__(self, counter, source_name: str):
        self.counter = counter
        self.source_name = source_name
        self.text = TextCache(12)
        self.text_small = TextCache(11)

    def snapshot(self, tracks: list[Track], stats: dict,
                 rois: tuple = ()) -> Overlay:
        """A cheap snapshot. Called on the pipeline thread."""
        boxes = tuple(
            (t.det.x1, t.det.y1, t.det.x2, t.det.y2,
             f"#{t.id} {t.label}" if t.confirmed else None)
            for t in tracks
        )
        lines = tuple(
            (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]),
             f"{line.name}: {sum(self.counter.totals.get(line.name, {}).values())}")
            for line, (p1, p2) in ((ln, self.counter.pixel_line(ln))
                                   for ln in self.counter.lines)
        )
        state = stats.get("state", "")
        hud = (f"{stats['fps']:.1f} FPS   "
               f"tracks: {stats['active_tracks']}   "
               f"counted: {stats['total']}   "
               f"stick: {stats['stick_temp']:.0f}C"
               + (f"   [{state}]" if state and state != "counting" else ""))
        return Overlay(boxes=boxes, lines=lines, rois=tuple(rois), hud=hud)

    def draw(self, image: np.ndarray, overlay: Overlay) -> np.ndarray:
        canvas = image.copy()
        self._draw_rois(canvas, overlay.rois)
        self._draw_lines(canvas, overlay.lines)
        self._draw_tracks(canvas, overlay.boxes)
        self._draw_hud(canvas, overlay.hud)
        return canvas

    def _draw_rois(self, canvas, rois):
        """The detection zone. Seeing it matters more than it sounds: almost
        everything that looks like "the detector cannot see that vehicle" in
        fact means the vehicle is outside the crop."""
        for x1, y1, x2, y2, name in rois:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_ROI, 1)
            self.text_small.draw(canvas, name, x1 + 3, y1 + 2, COLOR_ROI)

    def _draw_lines(self, canvas, lines):
        for x1, y1, x2, y2, label in lines:
            cv2.line(canvas, (x1, y1), (x2, y2), COLOR_LINE, 2, cv2.LINE_AA)
            self.text_small.draw(canvas, label, x1 + 4, y1 - 14, (150, 180, 255))

    def _draw_tracks(self, canvas, boxes):
        for x1, y1, x2, y2, label in boxes:
            color = COLOR_BOX if label else COLOR_BOX_NEW
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            if label:
                self.text.draw(canvas, label, x1, max(y1 - 14, 0), color)

    def _draw_hud(self, canvas, hud: str):
        # Darken only the strip itself. This used to copy the whole frame and
        # let addWeighted blend all 147 thousand pixels for the sake of the
        # bottom 22 rows -- thirteen times more work than needed on every
        # delivered frame.
        h, w = canvas.shape[:2]
        strip = canvas[h - 22:h]
        tint = np.empty_like(strip)
        tint[:, :] = COLOR_HUD_BG
        cv2.addWeighted(tint, 0.65, strip, 0.35, 0, dst=strip)
        # the source name is not repeated: the camera burns its own caption
        # into the top-left corner, and the web UI names the source in the header
        self.text_small.draw(canvas, hud, 6, h - 17, (235, 235, 240))
