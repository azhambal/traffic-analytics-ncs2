# Choosing the video source

Survey from 2026-08-14. Every figure below was measured, not taken from a
description: streams were pulled with ffmpeg **from the board itself**, and
detection was run on the NCS2.

## The chosen source

**NYSDOT / NYS Thruway, camera `TA_112` — I-90 WB, mile 421, east of
interchange 51 (Buffalo / airport).**

```
https://s53.nysdot.skyvdn.com:443/rtplive/TA_112/playlist.m3u8
```

| Property | Value | How measured |
|---|---|---|
| Resolution | 512×288 | `ffprobe` from the board |
| Frame rate | **exactly 15.00 fps** | 2702 frames over 180.2 s |
| Interval spread | median 67 ms, σ = 2.6 ms | from PTS timestamps |
| Gaps >200 ms | **0 in 3 minutes** | from PTS timestamps |
| Codec, bitrate | H.264, ~340 kbit/s | `ffprobe` |
| Camera movement | **static**, drift −0.03 px over 35 min | phase correlation |
| Detections per frame | mean 5.9, median 6, max 12 | vehicle-detection-0201, threshold 0.4 |
| End-to-end rate | 16.9 FPS including decoding | on the board, whole pipeline |

The framing: a high vantage point looking along a multi-lane highway, both
carriageways in frame with the median barrier between them. The dashed lane
markings are visible throughout — **a ready-made reference for homography
calibration**. Traffic is dense but free-flowing: vehicles are moving, so there
is a speed to measure.

**Backup:** `TA_111` (I-90 WB, mile 420.5, interchange 50A / I-290) — 15 fps, 5.7
detections per frame. Same stretch, slightly worse framing: roadworks with cones
and a bend in the road complicate the lane geometry.

> Note: the camera turned out to be less static than this survey suggested. On
> 15 August 2026 the operators re-aimed it and the frame shifted by about 0.27 of
> its height, which silently invalidated the line calibration. See the "the camera
> moved" post-mortem in [../service/README.md](../service/README.md). "Static" for
> a public PTZ camera means "not moving right now", not "will never move".

## How the choice was made

Out of 1864 cameras on 511NY, 400 had working video; 178 of those were on
interstates; 30 snapshots were reviewed by eye; six had their streams measured;
four had detection run on the stick.

Criteria in order of importance: **camera immobility** (PTZ breaks calibration),
**frame rate** (below 8 fps there is nothing to measure speed with), **framing**
(objects must not be too small), **stream stability**, resolution.

Finalists compared by detection — one model, one threshold, 20-second clips:

| Camera | Location | FPS | Detections per frame | Verdict |
|---|---|---|---|---|
| **TA_112** | I-90 WB @ Exit 51 | 15.0 | **5.9** | chosen |
| TA_111 | I-90 WB @ Exit 50A | 15.0 | 5.7 | backup |
| TA_058 | I-95 SB @ Exit 21 | 4.9 | 3.0 | fps too low |
| TA_059 | I-95 NB @ I-287 | 12.5 | 1.0 | framing too distant |
| TA_051 | I-95 SB @ Exit 14 | 15.0 | 0.8 | framing too distant |
| TA_025 | I-87 SB @ Interchange 9 | 3.1 | 0.6 | fps too low |

A sevenfold spread in detection count with an identical model is entirely down to
framing. A distant wide shot yields vehicles of 16–35 px, and the model loses them.

## What this changes in the design

**Frame rate is not constant, between cameras or over time.** TA_025 delivered
6.25 fps on the first measurement and 3.1 on the second. This directly confirms the
decision in §4 of the design: the frame timestamp has to be carried through the
pipeline and speed computed from it, not from a nominal FPS. The assumption that
frames arrive evenly is false here.

**We do not control the sender.** Question 1 in §11 of the design is closed:
resolution and frame rate are not ours to choose, the stream arrives as it is. On
the other hand 512×288 at 340 kbit/s is such a negligible load that concerns about
the shared USB bus disappear entirely.

**Frame dropping is not needed.** The board handles 16.9 FPS against a 15 fps
source — real time with about 12% headroom. The `fps` filter in ffmpeg stays in the
pipeline as a fuse but does not fire in normal operation. The overwriting slot from
§4 stays as well: it exists precisely for when the headroom runs out.

**Some cameras drop out.** Of the 30 sampled, two served a "No live camera feed at
this time" placeholder, one a corrupted frame with artefacts, and one showed the
on-screen PTZ configuration menu. This is not an exception but the norm for a
municipal network. The source handler has to distinguish "the stream is running"
from "the stream is running, but it contains a placeholder".

## Model choice — re-measured on the real source

Same TA_112 clip, threshold 0.4:

| Model | Input | End-to-end FPS | Detections per frame |
|---|---|---|---|
| vehicle-detection-0200 | 256×256 | **36.7** | 5.2 |
| **vehicle-detection-0201** | 384×384 | **16.9** | **5.9** |
| vehicle-detection-0202 | 512×512 | 10.0 | 5.7 |
| vehicle-detection-adas-0002 | 672×384 | 10.3 | 1.0 |

Two non-obvious results.

**Raising the input above the source resolution buys nothing.** The 512×512 model
finds no more than the 384×384 one and is twice as slow. The source contains only
512×288 real pixels — upscaling does not create detail that is not in the frame. It
only makes sense to raise the network input together with the source resolution.

**Matching the frame aspect ratio does not help.** `adas-0002` has a 672×384 input —
almost exactly the 16:9 of the source, so no distortion when scaling. And it fails
anyway: 1.0 detections instead of 5.9. The model was trained on a view from inside a
car, not from a mast above the road. **The training domain matters more than the
frame geometry.**

The working point is **vehicle-detection-0201**, exactly as the design assumed, but
now confirmed on a live source. `0200` remains an option if headroom is needed for
tracking and a second stage: it loses 12% of detections but runs twice as fast.

## Considered and rejected

**TfL JamCams (London), 882 cameras.** Open licence, excellent framing on the
A406/A2/A12. Rejected: 352×288 and, more importantly, not a continuous stream but
11-second MP4 clips — tracking breaks between clips. On top of that, operators take
the cameras over: one in the sample served a "Camera in use keeping London moving"
placeholder. They remain useful as **a set of short clips for regression tests**.

**Aggregators (opencctv.org, trafficvision.live).** They index other people's
cameras without the owners' explicit consent. Not used: official open sources exist,
so there is no reason to venture into a grey area.

**YouTube intersection live streams.** Sometimes 1080p, but they require `yt-dlp`,
break when the format changes, and run into the platform's terms of use. Unreliable
as a source for a service.

## Legal side

NYSDOT and NYS Thruway cameras are published as information for drivers and are
accessible without authorisation or keys. For a research and learning project that
is sufficient.

If the project goes beyond a draft, the 511NY terms of use are worth re-reading:
public availability of a stream is not the same as permission for any use, especially
commercial use or re-publication of the video. We only expose aggregates (counts,
classes, speeds) rather than the video stream itself, which markedly reduces the
concerns but does not remove the need to check.

## Reproducing

```bash
# record a clip for testing
ffmpeg -y -i "https://s53.nysdot.skyvdn.com:443/rtplive/TA_112/playlist.m3u8" \
       -t 180 -c copy clip.mp4

# run it through the detector and get metrics
source /opt/intel/openvino_2022/setupvars.sh
python3 scripts/analyze_clip.py clip.mp4 \
        -m models/vehicle-detection-0201/FP16/vehicle-detection-0201.xml \
        -t 0.4 --save-frame 150 -o annotated.jpg

# refresh the 511NY camera list
curl -X POST "https://511ny.org/List/GetData/Cameras" \
     -H "Content-Type: application/x-www-form-urlencoded" \
     -H "X-Requested-With: XMLHttpRequest" \
     --data "draw=1&start=0&length=100"
```

The 511NY server returns at most 100 records per request — the full list is collected
by paging through `start`.
