#!/usr/bin/env python3
"""Run a video clip through the detector on the NCS2 -- video source appraisal.

Measures end-to-end throughput (decoding + preprocessing + inference) and
detection quality: how many objects per frame, at what confidence, at what
size. Box size matters separately: objects that are too small start getting
lost by the model.

    python3 analyze_clip.py clip.mp4 -m models/vehicle-detection-0201/FP16/*.xml
"""
import argparse
import statistics
import sys
import time

import cv2
import numpy as np
from openvino.runtime import AsyncInferQueue, Core


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("-t", "--threshold", type=float, default=0.5)
    parser.add_argument("-d", "--device", default="MYRIAD")
    parser.add_argument("--streams", type=int, default=2)
    parser.add_argument("--save-frame", type=int, default=-1,
                        help="index of the frame to save with the overlay")
    parser.add_argument("-o", "--output", default="frame_annotated.jpg")
    args = parser.parse_args()

    core = Core()
    model = core.read_model(args.model)
    cfg = {"MYRIAD_THROUGHPUT_STREAMS": str(args.streams)} if args.device == "MYRIAD" else {}
    compiled = core.compile_model(model, args.device, cfg)
    nreq = compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
    net_h, net_w = compiled.inputs[0].shape[2], compiled.inputs[0].shape[3]
    out_port = compiled.outputs[0]
    print(f"model {args.model.split('/')[-1]}  input {net_w}x{net_h}  "
          f"streams {args.streams}  requests {nreq}")

    cap = cv2.VideoCapture(args.video)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"source {src_w}x{src_h} @ {src_fps:.1f} fps")

    per_frame_counts = []
    confidences = []
    box_widths = []
    saved = {}

    def on_done(request, userdata):
        idx, frame = userdata
        out = request.get_output_tensor(0).data
        n = 0
        for det in out[0][0]:
            conf = float(det[2])
            if conf < args.threshold:
                continue
            n += 1
            confidences.append(conf)
            box_widths.append(float(det[5] - det[3]) * src_w)
            if idx == args.save_frame:
                x1, y1 = int(det[3] * src_w), int(det[4] * src_h)
                x2, y2 = int(det[5] * src_w), int(det[6] * src_h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{conf:.2f}", (x1, max(y1 - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        per_frame_counts.append(n)
        if idx == args.save_frame:
            saved["frame"] = frame

    queue = AsyncInferQueue(compiled, nreq)
    queue.set_callback(on_done)

    idx = 0
    start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        blob = np.expand_dims(cv2.resize(frame, (net_w, net_h)).transpose(2, 0, 1), 0)
        queue.start_async({0: blob.astype(np.float32)},
                          userdata=(idx, frame if idx == args.save_frame else None))
        idx += 1
    queue.wait_all()
    elapsed = time.perf_counter() - start
    cap.release()

    print(f"\nframes processed: {idx} in {elapsed:.1f} s "
          f"-> {idx / elapsed:.1f} FPS end-to-end")
    print(f"clip wall-clock length: {idx / src_fps:.1f} s "
          f"-> {'keeping up in real time' if idx / elapsed >= src_fps else 'NOT keeping up'}")

    if per_frame_counts:
        print(f"\ndetections per frame: mean {statistics.mean(per_frame_counts):.1f}, "
              f"median {statistics.median(per_frame_counts)}, "
              f"max {max(per_frame_counts)}")
    if confidences:
        print(f"confidence: median {statistics.median(confidences):.2f}, "
              f"min {min(confidences):.2f}")
        print(f"box width, px: median {statistics.median(box_widths):.0f}, "
              f"min {min(box_widths):.0f}, max {max(box_widths):.0f}")
        print(f"total detections: {len(confidences)}")

    if "frame" in saved:
        cv2.imwrite(args.output, saved["frame"])
        print(f"\nannotated frame: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
