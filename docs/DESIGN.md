# Traffic analytics on an NCS2 — system design

A draft for discussion. Version 0.1, 2026-08-14.

The service takes a video stream, detects vehicles on a Neural Compute Stick 2 and
exposes: how many vehicles passed, of what class, at what average speed.

The project is a draft, but the engineering bar is production. In practice that
means: a single process rather than a scatter of microservices, but with the full
set of disciplines — configuration, metrics, backpressure, degradation, tests,
systemd, reproducible deployment.

---

## 1. Scope

**In scope:** one camera, fixed viewpoint; vehicle detection; tracking; counting by
direction; vehicle type classification; average speed estimation; export of metrics
and events.

**Out of scope (deliberately):** microservices, message queues, Kubernetes, cloud,
licence plate recognition, cross-camera re-identification, several cameras per board.

The last one is not a matter of taste but a consequence of the budget in §2: one
camera already consumes the whole board.

---

## 2. Platform limits — measured, not assumed

Everything below was measured on this specific board, not taken from datasheets.

### NCS2 throughput

| Model | Input | Synchronous | 2 streams / 4 requests | Purpose |
|---|---|---|---|---|
| vehicle-detection-0200 | 256×256 | 55.6 ms | **36.7 FPS** | small, loses distant objects |
| vehicle-detection-0201 | 384×384 | 117.3 ms | **17.7 FPS** | the working point |
| vehicle-detection-0202 | 512×512 | 206.0 ms | **10.1 FPS** | if the far zone is needed |
| vehicle-detection-adas-0002 | 384×672 | 173.6 ms | ~10 FPS | wide road framing |
| vehicle-attributes-0039 | 72×72 | 5.9 ms | **169 FPS** | vehicle type and colour, practically free |

Two conclusions that determine the architecture:

**Async mode is mandatory.** It doubles throughput: 55.6 ms of synchronous latency
becomes 27.3 ms per frame. The optimum is `MYRIAD_THROUGHPUT_STREAMS=2` with 4
requests in flight (`OPTIMAL_NUMBER_OF_INFER_REQUESTS` returns exactly 4). Three
streams gain nothing; four do not compile at all — the plugin returns `GENERAL_ERROR`.

**Vehicle type classification is free.** 5.9 ms against the detector's 117 ms. A
two-stage "detector → attribute classifier" scheme costs practically nothing from the
budget, as long as each track is classified once rather than each frame.

### The board

| Property | Value | Design consequence |
|---|---|---|
| CPU | 4× Cortex-A53 @ 1.2 GHz | CPU inference ruled out: 982 ms/frame |
| RAM | 909 MB, ~630 MB free | every queue is length-bounded, no full frame reaches Python |
| USB | 2.0, shared bus with Ethernet | ~40 Mbit/s of total traffic out of 480 — **not the bottleneck** |
| Hardware H.264 | `/dev/video10`, ffmpeg `h264_v4l2m2m` | decoding costs no CPU |
| Hardware scaler | `/dev/video12` (ISP) | held in reserve if swscale proves expensive |
| GPU memory | 76 MB | raise to 128 MB for 1080p decoding |
| GStreamer | not installed | ~100 MB if we decide to switch |

### Power — a measured boundary

Voltage dips are caused by **NEON load on the cores**, not by the stick (verified,
`scripts/power_test.sh`). The NCS2 alone: 90 s of continuous inference, zero events,
58 °C. OpenVINO inference on the CPU with the stick completely unused: the dip
reproduces reliably.

This directly forbids one popular architectural move — **falling back to the CPU when
the stick fails**. Such a fallback would give 1 FPS instead of 18 and destabilise the
power supply on top of that. The correct reaction to a stick failure is degrading to
"unhealthy" and attempting recovery, not silently switching to the CPU. See §8.

---

## 3. Frame budget

Starting from `vehicle-detection-0201` (384×384) as the working point: a ceiling of
17.7 FPS.

The target analysis rate is **12 FPS**, leaving ~30% headroom for load spikes. That
gives an 83 ms budget per frame:

| Stage | Budget | Where it runs |
|---|---|---|
| Ingest and H.264 decoding | 0 ms CPU | the board's hardware block |
| Scaling to 384×384 | ~8 ms | swscale (NEON), a candidate for the ISP |
| Detector inference | 56 ms | NCS2, overlapped asynchronously |
| Tracking + analytics | <10 ms | CPU, pure Python |
| Attribute classification | 6 ms × new tracks | NCS2, amortised |
| Export | <1 ms | in-memory buffers |

That leaves about 10 ms of headroom per frame. The bottleneck is the detector, and it
is the right bottleneck: it is on the stick, not on the cores.

**What 12 FPS means for speed.** A vehicle at 60 km/h covers 1.39 m per frame. A 25 m
control zone gives about 18 samples per track — enough for a stable regression. At
90 km/h that becomes 12 samples, still acceptable. Below 8 FPS speed estimation starts
falling apart — that is the lower bound for degradation.

---

## 4. Architecture

One process, a pipeline of stages, bounded buffers between them. No brokers and no
network between stages.

```mermaid
flowchart TB
    subgraph ext["Outside world"]
        SRC["Video source<br/>RTSP / SRT / UDP-TS"]
    end

    subgraph hw["Board hardware blocks"]
        DEC["ffmpeg: h264_v4l2m2m<br/>decode + fps + scale"]
    end

    subgraph proc["Service process"]
        READ["Frame reader<br/>thread"]
        SLOT[["Latest-frame slot<br/>capacity 1, overwriting"]]
        SUB["Submit loop"]
        QUEUE[["AsyncInferQueue<br/>2 streams / 4 requests"]]
        TRACK["Tracker<br/>IOU + Kalman"]
        ANA["Analytics<br/>lines, classes, speed"]
        SINK["Export"]
    end

    subgraph out["Outward"]
        PROM["Prometheus /metrics"]
        JSONL["JSONL events"]
        DB[("SQLite<br/>aggregates")]
    end

    SRC -->|"network"| DEC
    DEC -->|"raw BGR 384×384<br/>over a pipe"| READ
    READ --> SLOT
    SLOT -->|"freshest frame"| SUB
    SUB --> QUEUE
    QUEUE -->|"callback"| TRACK
    TRACK --> ANA
    ANA --> SINK
    ANA -.->|"crop of a new track"| QUEUE
    SINK --> PROM
    SINK --> JSONL
    SINK --> DB
```

### The key decision: drop frames, do not accumulate them

Between the reader and inference sits a **single-frame overwriting slot**, not a queue.
If inference cannot keep up, a new frame overwrites the old one.

The rationale: a queue in a real-time system is a deferred catastrophe. It masks a
shortfall in throughput as growing latency until it hits the memory wall. A slot turns
the shortfall into an honest frame loss, immediately visible in the `frames_dropped_total`
metric and in a dropped `fps_analyzed`. The system degrades predictably: fewer frames,
but always fresh ones.

The one thing that must be exact under this scheme is the **frame timestamp**. It is
taken the moment the frame is read from the pipe and travels through the whole pipeline
as the inference request's `userdata`. Speed is computed from it, not from the arrival
time of the result: with 4 requests in flight the result lags the frame by ~110 ms, and
without an explicit timestamp the speed would drift.

### Threads

| Thread | What it does | Blocks on |
|---|---|---|
| reader | reads fixed-size frames from the ffmpeg pipe | I/O, GIL released |
| submitter | takes a frame from the slot, sends it to `AsyncInferQueue` | waiting for a free request |
| callbacks | receive results, put them on the analytics queue | the OpenVINO plugin, GIL released |
| analytics | tracking, counting, speed, export | pure Python |
| HTTP | `/metrics`, `/healthz` | socket |

The GIL is not a problem: decoding happens in a subprocess and inference in a C++
plugin, so the heavy stages do not hold it. Only the tracker runs under the GIL — and it
has to fit in 10 ms, which is verified by a test.

---

## 5. Video ingest

The source sends a stream to the board. Three options, in decreasing order of preference:

**1. The sender delivers the required resolution and frame rate already.** If we control
the sender, this is the best option: 720p@12 instead of 1080p@30 removes both the scaling
and the frame dropping. The board stops spending CPU on video entirely.

**2. ffmpeg with the hardware decoder and an `fps` filter before scaling.** The universal
option, works with any source:

```
ffmpeg -c:v h264_v4l2m2m -i <input> \
       -vf fps=12,scale=384:384 \
       -f rawvideo -pix_fmt bgr24 -
```

Filter order matters: `fps` comes **before** `scale`, otherwise we scale 30 frames per
second instead of 12 and pay three times over for it.

**3. GStreamer with `v4l2convert`.** Gives true hardware scaling through the ISP and
precise pipeline control. Costs ~100 MB of packages and noticeably more complexity. A
fallback — if measurements show swscale is CPU-bound.

**Recommendation:** start with the second, measure the real cost of swscale, and move to
the third only if the evidence calls for it.

The protocol is a separate question for discussion (§11). RTSP-pull is easiest to debug;
SRT handles network loss better; raw UDP-TS has the least overhead but no delivery control.

---

## 6. Analytics

### Tracking

IOU association plus a Kalman filter on state `[x, y, vx, vy]` in road coordinates (not
pixels). A track is given a stable identifier and survives N frames after disappearing, so
it can ride out a brief occlusion.

We deliberately do **not** use deep-SORT or other appearance-based re-identification
trackers: that is another network on the stick, and the budget is already spent. For a
fixed camera on a road with separated lanes, IOU tracking is enough.

### Counting

A virtual line (or several — one per lane) with a defined direction. An event is recorded
when:

- the track has lived at least `min_track_frames` frames (filtering out junk detections);
- the centre of the box's bottom edge has crossed the line;
- the crossing direction agrees with the sign of the velocity projected onto the line normal.

Hysteresis around the line prevents jitter from inflating the count.

### Vehicle class

`vehicle-attributes-recognition-barrier-0039` on a crop: type from `{car, van, truck, bus}`
plus colour.

We classify **the track, not every frame**: up to three times, at moments when the box is
largest (the object is closest, so the crop is sharpest), then majority vote and the class
is fixed on the track. At 10 vehicles per minute that is ~30 inferences of 6 ms per minute —
0.3% of the budget.

### Speed

The most fragile part, and the only one requiring calibration for the specific camera.

```mermaid
flowchart LR
    A["Detection box"] --> B["Contact point<br/>bottom centre"]
    B --> C["Homography H<br/>pixels → metres"]
    C --> D["Trajectory<br/>x,y,t in metres"]
    D --> E["Theil-Sen regression<br/>robust to outliers"]
    E --> F["Speed<br/>+ confidence interval"]
    F --> G{"Quality filter"}
    G -->|"too few points<br/>poor fit"| H["Discard"]
    G -->|"ok"| I["Event"]
```

**Calibration.** Four points on the road plane with known distances between them →
`cv2.getPerspectiveTransform` → the homography matrix. Stored in a separate per-camera file,
outside the main config: this is mounting geometry, not a service setting. Road markings (a
dashed line has a standard length) usually provide a ready-made reference.

**Contact point.** The centre of the box's bottom edge as a proxy for where the vehicle
touches the road. This assumption breaks under heavy occlusion and on tall trucks — hence
the quality filter.

**Estimation.** Theil-Sen regression over all track points inside the calibrated zone,
rather than the difference between first and last point: a median slope estimate is robust
to outliers from box jitter. We report both the point estimate and the spread.

**Honestly about accuracy.** Realistically expect ±10–15% with careful calibration. That is
good enough for traffic flow statistics and **not** good enough for enforcement. Error
sources: box jitter, homography error, network jitter in timestamps, occlusions. A track
without enough samples or with a poor fit produces no speed event at all — better a gap than
an invented number.

An alternative for later: two virtual gates a known distance apart, timing the transit.
Simpler and needs no full homography, but only gives an average over the section and is
sensitive to the precision of the crossing frame.

---

## 7. What we expose

Three channels, each for its own job.

**Prometheus, `:9108/metrics`** — operational monitoring:

```
traffic_vehicles_total{class="car",direction="north"}   counter
traffic_speed_kmh{class="truck",direction="north"}      histogram
traffic_active_tracks                                    gauge
pipeline_fps{stage="ingest|analyzed"}                    gauge
pipeline_frames_dropped_total                            counter
pipeline_inference_seconds                               histogram
device_myriad_temp_celsius                               gauge
device_undervoltage_events_total                         counter
device_throttled_flags                                   gauge
```

The last two follow directly from §2: power and stick temperature enter monitoring as
first-class metrics, because we already know they are a real failure mode. The plugin
reports the stick temperature itself through the `DEVICE_THERMAL` property (verified —
it returns 52.9 °C).

**JSONL, one event per line** — raw material for analysis:

```json
{"ts":"2026-08-14T10:23:45.123Z","event":"crossing","track_id":4821,
 "class":"truck","color":"white","direction":"north","lane":2,
 "speed_kmh":63.4,"speed_ci":[59.1,67.8],"samples":17,"det_conf":0.93}
```

**SQLite** — per-minute and per-hour aggregates for reports, so that JSONL does not have to
be parsed every time.

All of this is local. Pushing it outward (MQTT, HTTP push) is a separate question in §11.

---

## 8. Failures and recovery

| Failure | Detection | Reaction |
|---|---|---|
| Stream lost | no frames for `stream_timeout` seconds | reconnect with exponential backoff |
| ffmpeg died | subprocess exited | restart, count it in a metric |
| Stick dropped out (`NC_ERROR`) | exception from the plugin | recreate `Core`, recompile, **do not fall back to CPU** |
| Voltage dip | new lines in `dmesg` | metric counter, log entry, keep working |
| Inference slower than expected | `fps_analyzed` below threshold | `/readyz` goes degraded, frames drop as designed |
| Memory leak | RSS growing | `MemoryMax` in systemd, watchdog restart |

**Recovering the stick costs 7–11 seconds** — that is how long recompiling the model for the
Myriad X takes. That is noticeable downtime, so: track state is frozen rather than reset
during recovery; counters are not zeroed; the duration and number of recoveries go into a
metric.

`compile_tool` from the OpenVINO distribution allows precompiling a model into a blob and
loading that instead of translating — this would shorten both cold start and recovery. A
candidate optimisation, needs measurement.

Probe separation: `/healthz` — the process is alive; `/readyz` — the pipeline is producing
frames within normal limits. Systemd restarts on the first; a load balancer (if one ever
appears) watches the second.

---

## 9. Configuration and deployment

Configuration in YAML, three files with different lifecycles:

- `service.yaml` — source, model, thresholds, zones, exporters. Changes during tuning.
- `calibration.yaml` — homography, lines, lanes. Changes when the camera is remounted.
- `.env` — source secrets (RTSP password). Not in git.

Deployment: a systemd unit, a dedicated user in the `users` group (stick access comes from
udev rules), `Restart=always`, `MemoryMax=400M`, `WatchdogSec`, `ProtectSystem=strict` with
an explicit list of writable paths. No root anywhere: the stick is reachable through udev,
the hardware decoder through membership in `video`.

Models are not fetched from the internet at runtime — they are placed at deploy time and
versioned alongside the config.

---

## 10. Testing

The layering is designed specifically so that **the core logic is verifiable without
hardware**:

| Level | What it checks | Board needed |
|---|---|---|
| unit | tracker, counter, speed maths — on synthetic tracks | no |
| unit | calibration: known homography → known metres | no |
| contract | event schema, metrics format | no |
| integration | reference clip → expected counters (± tolerance) | no, inference is stubbed |
| hardware | smoke test: stick visible, PID changed, FPS normal | yes |
| soak | 30 minutes of stream, RSS flat, no voltage dips | yes |

Synthetic tracks are the key technique: "a vehicle travels at 60 km/h in a straight line" is
specified analytically, and the speed maths is checked against the exact answer. Without
this, speed estimation stays unverifiable by eye.

A reference clip with pinned expected counters catches regressions when the model or the
thresholds change.

---

## 11. Open questions

These need decisions — several forks in the design depend on them.

**1. ~~How exactly does the video arrive?~~ Closed — see [SOURCES.md](SOURCES.md).** The
source is chosen: NYSDOT `TA_112`, HLS 512×288 @ 15.00 fps, camera static, stream without
gaps. We do not control the sender, but the load is negligible (340 kbit/s), and the board
handles 16.9 FPS against a 15 fps source — real time with headroom. The
`vehicle-detection-0201` working point is confirmed on the live source.

**2. Is speed genuinely needed, or are counts and classes enough?** Speed drags in camera
calibration with on-site measurements. If the viewpoint is not yet fixed, I suggest a first
version without speed, adding the homography once the camera is in its final position.

**3. Where do the results go?** My default choice is Prometheus + Grafana, because it is the
standard and because the hardware metrics fit there naturally. Alternatives: MQTT (if there
is a home-automation or SCADA bus), HTTP push to your backend, or local SQLite only.

**4. Is an annotated video output needed?** Frames with boxes help enormously with debugging
and demonstration, but require encoding. There is a hardware encoder (`/dev/video11`), so it
will not eat the CPU. My suggestion: per-event snapshots (a JPEG crop of the vehicle) rather
than a continuous stream — cheaper and more useful for analysis.

**5. How many lanes and directions?** This determines whether one virtual line is enough or
per-lane markup is needed.

**6. Round-the-clock operation?** Night changes everything: OMZ models are trained
predominantly on daytime scenes. If night is required, quality has to be measured separately
and the model possibly changed.

---

## 12. Stages

The order is what it is because each step relies on measurements from the previous one.

**Stage 1 — pipeline skeleton.** Ingest, decoding, detection, metrics, systemd. Exposes only
FPS and detection count. Goal: confirm that 12 FPS holds steadily on a real stream for an hour.

**Stage 2 — counting.** Tracker, virtual lines, events. Verified on a reference clip with a
manual recount.

**Stage 3 — classes.** Second stage on attributes, per-track voting.

**Stage 4 — speed.** Calibration, homography, regression, quality filter. Validated against a
vehicle passing at a known speed.

**Stage 5 — operations.** Dashboard, alerts, log rotation, a multi-day survival test.

---

## Appendix: what is deliberately absent from this design

- **Microservices.** The board has 909 MB; every extra process is memory lost and a failure
  point gained. Stages are separated by modules and queues inside one process — the same
  isolation without the overhead.
- **Docker.** On a Pi 3 the overhead is noticeable, and reaching the stick and the hardware
  decoder from a container requires device passthrough and cgroup rules. The gain does not
  justify the complexity. Reproducibility is covered by systemd plus version pinning.
- **A CPU fallback.** Justified in §2 — measured, not assumed.
- **Re-identification and deep tracking.** Does not fit in the stick's budget.
- **Message queues between stages.** Backpressure is solved by the overwriting slot; a broker
  would add latency and one more daemon.
