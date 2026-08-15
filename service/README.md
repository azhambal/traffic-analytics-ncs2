# Traffic analytics service

Takes a video stream, detects and classifies vehicles on the NCS2, counts
virtual line crossings and shows all of it in a browser.

Stages 1–3 of [docs/DESIGN.md](../docs/DESIGN.md) are implemented: ingest,
detection, tracking, counting, classes. Speed (stage 4) and external export are
not built yet.

## Where to look

```
http://<pi-address>:8080/
```

The page shows video with boxes and labels, counters by direction and type, a
list of objects in the frame and a feed of recent crossings. It refreshes once a
second.

| Route | What it serves |
|---|---|
| `/` | the page with video and statistics |
| `/stream.mjpg` | MJPEG stream of the annotated video |
| `/api/stats` | JSON: counters, objects, pipeline state |
| `/healthz` | liveness check |

## Installing

```bash
# on the Pi
sudo cp traffic-analytics.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now traffic-analytics
```

The unit expects the service at `/home/me/ncs2/service` and the models at
`/home/me/ncs2/models` — adjust the paths in `traffic-analytics.service` and
`config.json` to match your layout.

## Operating

```bash
systemctl status traffic-analytics
sudo systemctl restart traffic-analytics
journalctl -u traffic-analytics -f

sudo systemctl stop traffic-analytics       # stop
sudo systemctl disable traffic-analytics    # remove from startup
```

The service starts at boot, restarts on failure, and is capped at 400 MB of
memory.

## What the numbers say

Measured on a live stream, 512×288 @ 15 fps:

| Metric | Value |
|---|---|
| End-to-end rate | 15 frames/s — everything that arrives is processed |
| Counted | ~100 vehicles/min across both carriageways at a daytime peak |
| Direction accuracy | 40 of 41 correct on the near carriageway |
| Memory | ~205 MB process + 66 MB ffmpeg, flat with a tab open |
| CPU | ~120% (of 400% across four cores) |
| Stick temperature | 60–64 °C |
| Frame loss | ~3% in buffer-overload bursts |

## How it is built

```
ffmpeg (hardware H.264) -> NCS2 (async, 2 streams) -> reordering buffer
                                                              |
                                      tracker -> counting -> classes
                                                              |
                                      single-frame slot -> rendering -> MJPEG
```

Two places deliberately break the flow instead of letting it accumulate: the
reordering buffer with a ceiling, and the single-frame slot in front of the
renderer. Both sit between a producer that cannot slow down and a consumer that
may fall behind. A queue in either of them means exhausting the board's memory —
this has already been demonstrated in practice.

| File | Responsible for |
|---|---|
| `traffic/source.py` | ingest through ffmpeg, reconnect with backoff |
| `traffic/detector.py` | detection and classification, frame order recovery |
| `traffic/tracker.py` | associating detections between frames |
| `traffic/counter.py` | line crossings with direction |
| `traffic/render.py` | boxes, labels, HUD |
| `traffic/web.py` | HTTP, MJPEG, JSON |
| `traffic/app.py` | pipeline assembly, main loop |

## Configuration

Everything lives in `config.json`. The knobs touched most often:

- `counting.lines` — line positions as fractions of the frame (0..1). **Each line
  must lie entirely inside one carriageway.** The concrete barrier at this camera
  runs roughly through (0.08, 0.92) → (0.55, 0.56), and a line crossing it starts
  counting the opposing flow as its own direction. There is a second requirement
  that is easy to miss: put the line where the detector actually sees vehicles.
  On the far carriageway, tracks thin out fourfold further down the road
  (310 tracks on x 0.16–0.28 against 72 on x 0.34–0.46), so a line placed too
  deep counts almost nothing.
- `detector.threshold` — confidence threshold. 0.3 yields more detections on small
  distant objects at the cost of false positives.
- `classifier.min_box_px` — the box size below which type recognition is not
  attempted. At 24 px most near-lane vehicles get classified, but quality on small
  crops drops.
- `web.stream_fps` — delivery rate to the browser. Frames are JPEG-encoded only
  while at least one tab is open. In practice about 6 frames/s go out: that is what
  the renderer manages, and it does not hold up the pipeline, which runs at its own
  15.
- `detector.max_pending` — ceiling of the reordering buffer in frames. Each frame is
  442 KB, so 24 caps it at about 10 MB. Higher means fewer losses during bursts but
  more picture latency; lower is the reverse. Zero loss is unreachable here and not
  the goal — this is a fuse.
- `source.read_timeout_s` / `source.frame_timeout_s` — the per-chunk and per-frame
  read deadlines. See the "trickling source" post-mortem below for why both exist.
- `memory_limit_mb` — the process size at which we declare a leak and exit. The
  normal size is about 205 MB.

After editing: `sudo systemctl restart traffic-analytics`.

## What is known about quality

**The far carriageway counts worse than the near one.** Vehicles there are 16–25 px,
the detector loses them, and 13 out of 18 end up with no determined type. The near
lane gives boxes up to 140 px and nearly complete classification. This is a limit of
the 512×288 source, not of the algorithm.

**The classifier errs on small crops.** A minivan gets confidently called a bus.
`vehicle-attributes-recognition-barrier-0039` is designed for barrier-camera frames
where the vehicle fills half the image. Raising `min_box_px` gives fewer errors but
also fewer classified vehicles.

**False crossings in daylight run at about 2%.** Out of 41 events one went to
"wrong way". The cause is box jitter right at the line.

**The service does not work at night.** This was tested, not assumed: at 03:47 local
time the frame is a solid glare of headlights, vehicles are distinguishable only as
blobs of light, and the detector finds nothing. Over 8 minutes it accumulated 27
"crossings", of which 12 out of 20 on the near line went to "wrong way" — night
figures are pure noise. Open Model Zoo models are trained on daytime scenes, and the
limit is the camera itself: 512×288 does not have the dynamic range to see a body
behind the headlights.

The practical conclusion: either count only in daylight (the simplest form being a
gate on time of day or on mean frame brightness), or find a camera with proper night
lighting. For now, night data should simply be discarded.

## Three instructive results

**Motion prediction in the tracker is mandatory.** Plain IOU shattered one vehicle's
track into dozens: at 15 fps a box moves about its own width per frame and no overlap
is left. With velocity prediction plus a distance-based second pass, tracks survive
from one edge of the frame to the other.

**One line across two carriageways does not work.** The idea looked elegant — the sign
of the crossing would separate the directions by itself. In practice the line covered
the far road only partially and it undercounted by half. Two lines, each inside its own
carriageway, gave a clean separation.

**Moving preprocessing onto the stick via PrePostProcessor (u8 NHWC input) is a trap.**
CPU drops from 120% to 16%, but not from efficiency: the MYRIAD plugin degrades to ~1
frame per second on such an input, the pipeline stalls, and the low CPU merely reflects
idleness. Ordinary float32 NCHW was kept.

## Post-mortem: "the picture freezes"

The complaint sounded like a web interface problem: the video works, works, and stops.
In reality the web interface was the only place the symptom was visible, while the cause
was in the pipeline — and, more importantly, **the service broke precisely because
someone was looking at it**.

Guessing would have dragged the diagnosis out; a measurement from a workstation showed
the failure minute by minute.

```
16:50:20  fps 9.2 -> 4.9 -> 3.2, picture stopped
16:50:42  /api/stats not answering ... 105 seconds straight
16:52:27  ConnectionRefused — the process died
16:53:05  came back up
```

`top` taken in the middle of that window: RES 601 MB, 39 MB free out of 909, load
average 14.2, process in state `D`, iowait 24%. There is no swap — we removed it
ourselves to spare the SD card. All the kernel can do is evict executable code pages and
read them back from the card, and the entire board stops, sshd included.

### The leak: an unbounded label cache

`TextCache` caches a rendered string as a bitmap. Its own docstring carried the
justification: the set of strings is small, 4 types by 7 colours. The justification was
wrong. Almost all real labels are unique:

| What is drawn | How unique |
|---|---|
| HUD string | contains FPS to one decimal — **new almost every frame** |
| track label | contains the track number, which grows without end |
| line label | contains the current count |

Each entry is two `float32` arrays the size of the text itself; for the wide HUD string
that is about 100 KB. At six delivered frames per second the cache grew by **36 MB per
minute** and ate the board's memory in roughly a quarter of an hour.

Fixed: the cache is capped at 256 entries with least-recently-used eviction, and only the
mask is stored — the colour is mixed in by broadcasting, so no separate three-channel
array is needed. Verified: 5000 unique HUD strings produce 256 entries and 3.6 MB instead
of roughly 500 MB.

### Why it specifically hit viewers

Rendering ran only while at least one tab was open — by design, so as not to waste cycles.
The side effect: the leak and all the heavy work switched on together with the browser.
Hence the feeling of "works, works, then freezes" — the service was fine until someone
looked at it.

### The reordering buffer had no feedback

A second, independent defect. The stick returns results at its own pace: the callback
fires, the request is free, the next frame can go. That is unrelated to the pace of
consumption. If consumption falls behind, frames pile up in the reordering buffer, and a
frame weighs 442 KB.

There was a limit in the code, but an unreachable one:

```python
if self._next_seq in self._pending:      # while frames arrive in order --
    break                                # we always leave here
if len(self._pending) > self.nreq:       # and never reach this check
```

While frames arrive in order — the normal case — the expected sequence number is always
present, and the size check never runs. Now the ceiling is checked first, the backlog is
discarded on overflow, and `max_pending` was lifted into the configuration.

Catching up on a backlog is pointless: what has to be shown and counted is the present
moment. A gap in the tracks beats exhausting the memory of the whole board.

### Rendering was moved out of the main loop

A frame copy, darkening a strip, labels and JPEG encoding all ran between two result
parses and held them up. That is a separate thread now, and between it and the pipeline
there is room for exactly one frame: a new one evicts the old. A queue here would have
repeated the same mistake.

While at it, `_draw_hud` was blending **the whole frame** for the sake of a 22-pixel strip
at the bottom — 147 thousand pixels instead of 11 thousand, thirteen times more work on
every delivered frame. Only the strip is blended now.

### The page did not reconnect

A separate defect that made the freeze look permanent. `<img src="/stream.mjpg">` dies
silently: when the connection drops, the browser leaves the last frame on screen and does
not reconnect — the `src` attribute did not change, so as far as it is concerned there is
nothing to do. The statistics panel meanwhile kept updating over its own `fetch`, and the
page looked entirely alive.

So even after the service came back within a minute, the picture stayed frozen until the
tab was reloaded by hand.

The page now parses the stream itself: `fetch` gives the body as a `ReadableStream`, frames
are cut on multipart boundaries and fed into the `<img>`. The arrival of every frame is
observable, so a freeze is distinguishable from normal operation, is shown on the video
itself, and is cured by reconnecting with a growing backoff.

### `MemoryMax` in the unit was not limiting anything

The fuse that was supposed to kill the process instead of the board turned out to be a prop:

```
$ cat /sys/fs/cgroup/cgroup.controllers
cpuset cpu io pids          # no memory controller
```

On Raspberry Pi OS the cgroup memory controller is off by default, and `MemoryMax=400M`
silently does nothing. It is enabled with the `cgroup_enable=memory` kernel parameter in
`/boot/cmdline.txt` — which requires a reboot and costs a little memory for accounting.
**Not enabled yet.**

Instead the watchdog gained a third failure type: memory growth. The `memory_limit_mb`
threshold (420 MB) is checked against `/proc/self/statm`, and the process exits on its own.
Losing the process is incomparably cheaper than losing the board.

### Result

The same scenario — a tab open, measured every 15 seconds:

| | before | after |
|---|---|---|
| Memory | 197 → 398 MB in 6 min, +31 MB/min | 192 → 204 MB and flat |
| Ingest from source | fell to 3.2 frames/s | 15 frames/s |
| Buffer | grew without bound | 0–4 against a ceiling of 24 |
| Delivery to browser | stopped completely | 6.3 frames/s |

The page footer now shows process memory, buffer depth and drop counters. Previously this
had to be caught with `top` at the moment of failure.

## Post-mortem: the 14 August outage

The service ran for about an hour and stopped responding: SSH would not send its banner,
port 8080 hung in a timeout rather than refusing. The board still answered ping and
completed TCP handshakes — the kernel was alive, userspace was not. A power cycle was
required.

The persistent journal preserved the sequence:

```
03:42:55  last service event -- silence after this
03:43:22  kernel: Possible SYN flooding on port 8080. Sending cookies.
04:00:17  kernel: usb 1-1.2: USB disconnect, device number 69
04:09:36  kernel: usb 1-1.2: new high-speed USB device number 70
          52 voltage dips during boot
```

No OOM, no SD card errors, no memory shortage — the first hypothesis about swap thrashing
was not confirmed. The failure had three causes, two of them code defects.

**1. Touching the device inside an HTTP request handler.** The stick temperature was read
through `get_property("MYRIAD", "DEVICE_THERMAL")` directly in `stats()`, that is, on the
HTTP thread. That is a USB access. When the stick hung, every `/api/stats` request hung
with it, the browser polled once a second, threads piled up, the accept queue overflowed —
hence `SYN flooding` in the kernel log and the inability to log in over SSH. Fixed: the
temperature is polled by the pipeline thread and a cached value is served.

**2. There was no stall detection.** Error handling caught exceptions, but a hung stick does
not raise any — the thread simply blocks inside the plugin forever. A watchdog on lack of
progress was added: the process exits with code 1 and systemd brings it back.

The first version of the watchdog was too crude and became a source of restarts itself,
roughly once an hour. It treated any absence of frames as a stall, without distinguishing
two entirely different failures:

| Failure | Sign | Correct cure | Cost |
|---|---|---|---|
| Stick hung | frames go into `start_async`, results never return | restart the process | 14 s to recompile |
| Source lost | nothing goes anywhere, ffmpeg is reconnecting | nothing, the source has its own logic | ~2 s |

Recovering the source takes 15 s of read timeout plus the backoff plus HLS spin-up — almost
exactly the watchdog's 30 s threshold. They raced each other, and the watchdog killed the
process in the middle of a perfectly normal reconnect.

The watchdog now looks at **two counters separately**: `frames_in` (submitted to the stick)
and `frames_out` (results received). The alarm is raised only if submission is happening and
results are not — which unambiguously means the stick. A separate `dead_timeout_s` backstop
(10 minutes) catches the case where reconnecting the source does not help either.

Verified both ways: freezing ffmpeg with SIGSTOP leads to a reconnect **without** restarting
the process; a full pipeline stall leads to a restart within 5 seconds.

**3. Aborting on shutdown.** Every `systemctl restart` dropped the process into SIGABRT:

```
libusb/os/threads_posix.h:58: usbi_mutex_destroy:
Assertion `pthread_mutex_destroy(mutex) == 0' failed
```

The interpreter was unloading libusb while the MYRIAD plugin still held its mutexes. The
process was terminating anyway, but the stick was not reset cleanly and the next start got
the device in a half-initialised state. More than a dozen such restarts accumulated
overnight. Fixed with `Detector.release()`: wait for outstanding requests, then free the
queue and models in the right order.

Plus a safeguard in the unit: `CPUQuota=250%` leaves one and a half cores to the system so
that sshd answers even when the service is in trouble.

The root cause remains power — 52 dips in an hour have not gone anywhere.

## Post-mortem: a trickling source and two restarts

Two emergency restarts overnight on 15 August, both logged as
`pipeline stalled for 600 s, reconnecting did not help`. Notably the same lines reported
**`source reconnects 0`** — the source had not merely failed, it had failed without ever
trying to reconnect.

The cause was in `_read_exact`. The read deadline was extended **on every chunk received**:

```python
deadline = time.monotonic() + self.read_timeout   # at the end of the loop, per chunk
```

A frame is 442 KB, assembled from about seven pipe reads, so per-chunk extension looks
harmless. It is not. If ffmpeg does not die but trickles a few bytes at a time — a wedged
TLS read to the source, where it keeps emitting whatever it has already parsed — the
deadline keeps moving forward forever: the frame is never completed, `_read_exact` never
returns `None`, and no reconnect happens.

From there `frames_in` freezes, which makes the watchdog's `submitting` flag false, which
skips the 30 s stall check, so only the 600 s `dead_timeout` fires and kills the process.

Three changes:

- **An overall frame deadline that is never extended** (`frame_timeout_s`, defaulting to
  `read_timeout_s × 2`). The per-chunk timeout stays.
- **`-rw_timeout` on ffmpeg** so it fails on a wedged read instead of dribbling into the pipe.
- **ffmpeg stderr is no longer sent to `/dev/null`** — it is drained into the log. It also
  removes the risk of ffmpeg blocking on a full stderr pipe.

A trickle test (8 bytes every 0.3 s against `read_timeout=1.0`) hangs forever on the old
code and gives up exactly on the frame deadline on the new one. A wedge like this now heals
by reconnecting ffmpeg in about 30 s instead of killing the process after 600 s.

## Post-mortem: the camera moved

A public NYSDOT PTZ camera is re-aimed by its operators, and the counting lines are
calibrated against a fixed frame. Overnight on 15 August the frame shifted down by about
0.27 of its height and the calibration silently went wrong in two different ways:

- the far line ended up above the roadway, in the trees — its counter froze permanently;
- the near line ended up straddling the median barrier, with 61% of its length over the
  far carriageway. Oncoming traffic crossed it in the opposite direction and was recorded
  as "wrong way": **72% of that line's counts were fabricated.**

The diagnosis that worked was not looking at the picture but sampling `/api/stats` for a
few minutes, building the ground points of every track and colouring them by direction of
travel. The two carriageways separate cleanly, the barrier shows up as the empty band
between them, and where each line should go becomes a measurement rather than a guess.

Two lessons went into the configuration:

- a counting line must clear the barrier **and** sit where detections are dense; the second
  half is easy to forget, and a correctly-sided line placed too deep counts almost nothing;
- the `p1`→`p2` orientation sets the sign in `counter._side`, so recalibration must preserve
  it or the direction labels swap.

An obvious follow-up, not yet implemented: have the watchdog notice that one line keeps
counting while another has been silent for many minutes. That is exactly the signature of
this failure, and it had to be spotted by hand.

## On power

Profiling showed the CPU burns **inside the MYRIAD plugin** on the `start_async` call — that
is the FP32→FP16 conversion and the USB transfer, code that is not ours. There is nothing to
optimise in Python; vectorising the output parsing and using `cv2.dnn.blobFromImage` gave
nothing further.

Under this load the Pi 3 periodically dips in voltage (a handful of events over several
minutes, `dmesg | grep -i voltage`). The system recovers on its own, no frames are lost and
the counters do not drift. There is one radical fix — **a 5.1 V / 2.5 A power supply**.
Reducing the model input to 256×256 brings CPU down to 71%, but affects the dips
unpredictably and worsens detection, so the 384×384 model was kept.
