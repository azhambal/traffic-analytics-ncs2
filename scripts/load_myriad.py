#!/usr/bin/env python3
"""Run continuous inference on a given device for N seconds.

Used for load tests: it puts a steady load on the MYRIAD while barely
touching the CPU (the infer call blocks waiting on USB).

    python3 load_myriad.py <model.xml> --seconds 90 --device MYRIAD
"""
import argparse
import sys
import time

import numpy as np
from openvino.runtime import Core


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--device", default="MYRIAD")
    args = parser.parse_args()

    core = Core()
    compiled = core.compile_model(core.read_model(args.model), args.device)
    shape = [d if d > 0 else 1 for d in compiled.inputs[0].shape]
    data = np.random.rand(*shape).astype(np.float32)
    request = compiled.create_infer_request()

    print(f"[load] {args.device}: load for {args.seconds:.0f} s", flush=True)
    deadline = time.time() + args.seconds
    count = 0
    while time.time() < deadline:
        request.infer({0: data})
        count += 1

    print(f"[load] {args.device}: {count} inferences", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
