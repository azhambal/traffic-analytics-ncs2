"""Frames for the tests: pulled from the live source and cached.

All three tests need recorded frames, and those weigh hundreds of megabytes,
so they are not in the repository -- they are fetched from the camera on the
first run and stored in a cache outside the project tree.

The OpenCV shipped with OpenVINO is built with ffmpeg, so HLS opens directly,
without a separate ffmpeg process.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SERVICE = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("TRAFFIC_TEST_CACHE", "/tmp/traffic-test-frames"))


def source_url() -> str:
    cfg = json.loads((SERVICE / "config.json").read_text(encoding="utf-8"))
    return cfg["source"]["url"]


def _grab(seconds: float):
    url = source_url()
    print(f"taking {seconds:.0f} s from {url}", file=sys.stderr)
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        raise RuntimeError(f"source did not open: {url}")
    colour, grays = None, []
    started = time.time()
    while time.time() - started < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        if colour is None:
            colour = frame.copy()
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(grays) < 100:
        raise RuntimeError(f"source delivered only {len(grays)} frames")
    return np.array(grays), colour


def gray_frames(seconds: float = 80.0):
    """Grey frames plus the first colour one. Taken from cache the second time."""
    CACHE.mkdir(parents=True, exist_ok=True)
    gray_path, colour_path = CACHE / "gray.npy", CACHE / "colour.npy"
    if gray_path.exists() and colour_path.exists():
        return np.load(gray_path), np.load(colour_path)
    grays, colour = _grab(seconds)
    np.save(gray_path, grays)
    np.save(colour_path, colour)
    print(f"cached in {CACHE}: {len(grays)} frames", file=sys.stderr)
    return grays, colour


def colour_frames(seconds: float = 70.0):
    """Colour frames for running the whole pipeline."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "colour_seq.npy"
    if path.exists():
        return np.load(path)
    url = source_url()
    print(f"taking {seconds:.0f} s of colour from {url}", file=sys.stderr)
    cap = cv2.VideoCapture(url)
    frames = []
    started = time.time()
    while time.time() - started < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) < 100:
        raise RuntimeError(f"source delivered only {len(frames)} frames")
    arr = np.array(frames)
    np.save(path, arr)
    print(f"cached in {path}: {arr.shape}", file=sys.stderr)
    return arr


def stub_openvino():
    """Stub for a machine with no stick: traffic.detector imports openvino."""
    import types
    if "openvino" in sys.modules:
        return
    ov = types.ModuleType("openvino")
    rt = types.ModuleType("openvino.runtime")
    rt.Core = rt.AsyncInferQueue = object
    ov.runtime = rt
    sys.modules["openvino"] = ov
    sys.modules["openvino.runtime"] = rt


def add_service_to_path():
    if str(SERVICE) not in sys.path:
        sys.path.insert(0, str(SERVICE))
