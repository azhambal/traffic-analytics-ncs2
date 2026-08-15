#!/usr/bin/env python3
"""Face detection on the NCS2 through OpenVINO.

Model: face-detection-0200 (SSD MobileNetV2, input 256x256 BGR, FP16).
Output: [1, 1, 200, 7], where a row is
[image_id, label, conf, xmin, ymin, xmax, ymax] in normalised coordinates.

    source /opt/intel/openvino_2022/setupvars.sh
    python3 detect_faces.py image.jpg -o out.jpg
"""
import argparse
import sys
import time

import cv2
import numpy as np
from openvino.runtime import Core


def preprocess(image, height, width):
    """BGR image -> NCHW tensor of the required size."""
    resized = cv2.resize(image, (width, height))
    return np.expand_dims(resized.transpose(2, 0, 1), 0).astype(np.float32)


def parse_detections(output, threshold):
    """Filter detections by confidence threshold."""
    return [
        (float(conf), (xmin, ymin, xmax, ymax))
        for _, _, conf, xmin, ymin, xmax, ymax in output[0][0]
        if conf >= threshold
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("-m", "--model",
                        default="models/face-detection-0200/FP16/face-detection-0200.xml")
    parser.add_argument("-d", "--device", default="MYRIAD")
    parser.add_argument("-t", "--threshold", type=float, default=0.5)
    parser.add_argument("-o", "--output", default="detected.jpg")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"could not read {args.image}")
        return 1
    img_h, img_w = image.shape[:2]
    print(f"image: {args.image} ({img_w}x{img_h})")

    core = Core()
    model = core.read_model(args.model)
    # Shape in 2022.3 does not support slicing -- take dimensions by index
    input_shape = model.inputs[0].shape
    net_h, net_w = input_shape[2], input_shape[3]

    start = time.perf_counter()
    compiled = core.compile_model(model, args.device)
    print(f"compilation on {args.device}: {time.perf_counter() - start:.1f} s")

    tensor = preprocess(image, net_h, net_w)
    start = time.perf_counter()
    output = compiled([tensor])[compiled.outputs[0]]
    infer_ms = (time.perf_counter() - start) * 1000
    print(f"inference: {infer_ms:.1f} ms")

    detections = parse_detections(output, args.threshold)
    print(f"\nfaces found (threshold {args.threshold}): {len(detections)}")

    for i, (conf, (xmin, ymin, xmax, ymax)) in enumerate(detections, 1):
        x1, y1 = int(xmin * img_w), int(ymin * img_h)
        x2, y2 = int(xmax * img_w), int(ymax * img_h)
        print(f"  #{i}  confidence {conf:.3f}  bbox=({x1},{y1})-({x2},{y2})")
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{conf:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(args.output, image)
    print(f"\nresult saved: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
