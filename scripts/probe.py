#!/usr/bin/env python3
"""The pulse of a running service: buffer, frames, memory -- every few seconds.

Needed when the complaint is "it got slower": one fps number is not enough,
because it is averaged, whereas what is actually visible is the reordering
buffer swinging. While it holds 0-1 frames the picture arrives with no lag;
when it climbs to 13 that is almost a second of delay at 15 fps.

A growing `dropped` means the buffer hit its ceiling and frames were lost;
a growing `render` means JPEG encoding cannot keep up, and that is about
viewers rather than about the pipeline.

    python3 scripts/probe.py            # 10 samples every 3 s
    python3 scripts/probe.py 60 1       # 60 samples every second
"""
import json
import sys
import time
import urllib.request

URL = "http://localhost:8080/api/stats"
ROW = ("fps {fps:5.1f}  tracks {active_tracks:2d}  buffered {pending:3d}  "
       "dropped {dropped_backpressure:5d}  render {render_dropped:5d}  "
       "counted {total:5d}  RSS {rss_mb:3d}  {state}")


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    delay = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    for _ in range(count):
        try:
            with urllib.request.urlopen(URL, timeout=5) as response:
                data = json.load(response)
            data["state"] = data.get("calibration", {}).get("state", "")
            print(ROW.format(**data))
        except Exception as exc:  # noqa: BLE001
            print("no response:", exc)
        sys.stdout.flush()
        time.sleep(delay)
    return 0


if __name__ == "__main__":
    sys.exit(main())
