#!/usr/bin/env python3
"""NCS2 smoke test: compile a model on MYRIAD and measure inference.

The key check is the USB PID transition 2485 -> f63b, which proves that the
usb-ma2x8x.mvcmd firmware actually got loaded into the Myriad X.

Usage:
    source /opt/intel/openvino_2022/setupvars.sh
    python3 smoke_test.py <model.xml> [--iterations N]
"""
import argparse
import subprocess
import sys
import time

import numpy as np
from openvino.runtime import Core

PID_UNBOOTED = "03e7:2485"
PID_BOOTED = "03e7:f63b"


def usb_state():
    """Determine the stick's state from its USB identifier."""
    out = subprocess.run(["lsusb"], capture_output=True, text=True).stdout
    if PID_BOOTED in out:
        return "booted", PID_BOOTED
    if PID_UNBOOTED in out:
        return "unbooted", PID_UNBOOTED
    return "absent", "-"


def bench(compiled, iterations):
    """Run inference and return (average_ms, list_of_ms)."""
    port = compiled.inputs[0]
    shape = [d if d > 0 else 1 for d in port.partial_shape.get_min_shape()]
    data = np.random.rand(*shape).astype(np.float32)
    request = compiled.create_infer_request()

    request.infer({0: data})  # warm-up, not counted

    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        request.infer({0: data})
        times.append((time.perf_counter() - start) * 1000)
    return sum(times) / len(times), times


def run_device(core, model, device, iterations):
    print(f"--- {device}")
    start = time.perf_counter()
    compiled = core.compile_model(model, device)
    compile_s = time.perf_counter() - start
    print(f"    compilation: {compile_s:.1f} s")

    if device == "MYRIAD":
        state, pid = usb_state()
        marker = "OK" if state == "booted" else "WARNING"
        print(f"    USB after compilation: {pid} ({state}) [{marker}]")

    avg, times = bench(compiled, iterations)
    print(f"    latency: mean {avg:.1f} ms | "
          f"min {min(times):.1f} | max {max(times):.1f} | {1000 / avg:.1f} FPS")
    return avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--devices", default="MYRIAD,CPU")
    args = parser.parse_args()

    state, pid = usb_state()
    print(f"USB before start: {pid} ({state})")
    if state == "absent":
        print("Stick not found on the USB bus.")
        return 1
    print()

    core = Core()
    model = core.read_model(args.model)
    print(f"model:  {args.model}")
    print(f"input:  {model.inputs[0].partial_shape}")
    print(f"output: {model.outputs[0].partial_shape}")
    print()

    results = {}
    for device in args.devices.split(","):
        try:
            results[device] = run_device(core, model, device, args.iterations)
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR: {exc}")
        print()

    if "MYRIAD" in results and "CPU" in results:
        print(f"RESULT: MYRIAD is "
              f"{results['CPU'] / results['MYRIAD']:.1f}x faster than CPU")
    return 0


if __name__ == "__main__":
    sys.exit(main())
