#!/usr/bin/env python3
"""NCS2 performance budget across Open Model Zoo models.

For every model we measure:
  * compilation time (translation for the Myriad X at startup);
  * synchronous latency -- the delay of a single frame;
  * asynchronous throughput at 1/2/4 parallel requests -- shows whether
    overlapping USB transfer with computation actually pays off.

    python3 bench_models.py models/vehicle-detection-0200/FP16/*.xml ...
"""
import argparse
import sys
import time

import numpy as np
from openvino.runtime import AsyncInferQueue, Core


def make_input(compiled):
    shape = [d if d > 0 else 1 for d in compiled.inputs[0].shape]
    return np.random.rand(*shape).astype(np.float32)


def sync_latency(compiled, iterations):
    data = make_input(compiled)
    request = compiled.create_infer_request()
    request.infer({0: data})  # warm-up
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        request.infer({0: data})
        times.append((time.perf_counter() - start) * 1000)
    return sum(times) / len(times)


def async_throughput(core, model, device, nreq, iterations):
    """FPS with nreq requests in flight. Needs its own compilation: the number
    of streams is set as a property at compile_model time."""
    compiled = core.compile_model(model, device, {"MYRIAD_THROUGHPUT_STREAMS": str(nreq)}
                                  if device == "MYRIAD" else {})
    data = make_input(compiled)
    queue = AsyncInferQueue(compiled, nreq)
    for _ in range(nreq):  # warm-up
        queue.start_async({0: data})
    queue.wait_all()

    start = time.perf_counter()
    for _ in range(iterations):
        queue.start_async({0: data})
    queue.wait_all()
    return iterations / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("-d", "--device", default="MYRIAD")
    parser.add_argument("-n", "--iterations", type=int, default=20)
    parser.add_argument("--streams", default="1,2,4")
    args = parser.parse_args()

    core = Core()
    streams = [int(s) for s in args.streams.split(",")]

    header = f"{'model':44s} {'input':>13s} {'compile':>11s} {'latency':>12s}"
    header += "".join(f"{f'{n} strm':>10s}" for n in streams)
    print(header)
    print("-" * len(header))

    for path in args.models:
        name = path.split("/")[-1].replace(".xml", "")
        try:
            model = core.read_model(path)
            start = time.perf_counter()
            compiled = core.compile_model(model, args.device)
            compile_s = time.perf_counter() - start
            shape = "x".join(str(d) for d in compiled.inputs[0].shape)
            latency = sync_latency(compiled, args.iterations)
            del compiled

            fps = []
            for n in streams:
                try:
                    fps.append(f"{async_throughput(core, model, args.device, n, args.iterations):>9.1f}")
                except Exception:  # noqa: BLE001
                    fps.append(f"{'-':>10s}")

            print(f"{name:44s} {shape:>13s} {compile_s:>10.1f}s "
                  f"{latency:>10.1f}ms" + "".join(fps))
        except Exception as exc:  # noqa: BLE001
            print(f"{name:44s} ERROR: {exc}")

    print("\ntrailing columns are FPS with N requests in flight")
    return 0


if __name__ == "__main__":
    sys.exit(main())
