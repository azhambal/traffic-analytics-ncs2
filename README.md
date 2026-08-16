# Traffic analytics on an Intel NCS2 + Raspberry Pi 3

A working install of the Intel Neural Compute Stick 2 with OpenVINO 2022.3.1 LTS
on a Raspberry Pi 3 (Debian 11 bullseye, aarch64), and a traffic analytics
service running on top of it: live video with detection overlays in the browser,
vehicle counts by direction and class.

Status: **running.** The service pulls a public NYSDOT highway camera, detects
and classifies vehicles on the stick, tracks them between frames and counts
virtual line crossings. The camera is a PTZ that its operators re-aim without
warning, so the service works the road geometry out from the picture itself,
notices when the camera moves, and rebuilds the markup afterwards — none of the
counting lines are placed by hand.

- Architecture and the reasoning behind it: [docs/DESIGN.md](docs/DESIGN.md)
- How the video source was chosen and measured: [docs/SOURCES.md](docs/SOURCES.md)
- Service operation, tuning and failure post-mortems: [service/README.md](service/README.md)

## Benchmark results

`face-detection-0200` (SSD MobileNetV2, 256×256 input, FP16), 20 iterations:

| Device | Latency | FPS |
|---|---|---|
| **MYRIAD (NCS2)** | **55.6 ms** | **18.0** |
| CPU (4× Cortex-A53) | 982.5 ms | 1.0 |

A **17.7×** speedup. Compiling a model for the MYRIAD takes 8–12 s (the model is
translated for the Myriad X on every start; precompiling to a blob with
`compile_tool` removes this).

Live service, 512×288 @ 15 fps source:

| Metric | Value |
|---|---|
| End-to-end rate | 15 frames/s — everything that arrives is processed |
| Counted | ~100 vehicles/min across both carriageways at a daytime peak |
| Memory | ~205 MB process + 66 MB ffmpeg, flat with a tab open |
| CPU | ~120% (of 400% across four cores) |
| Stick temperature | 60–64 °C |

## What gets installed on the Pi

| What | Where |
|---|---|
| OpenVINO 2022.3.1 (runtime, MYRIAD + ARM CPU plugins, stick firmware) | `/opt/intel/openvino_2022.3.1`, symlink `/opt/intel/openvino_2022` |
| udev rules for stick access | `/etc/udev/rules.d/97-myriad-usbboot.rules` |
| `python3-opencv` 4.5.1 | system package |
| Scripts and models | `~/ncs2/` |

## Quick start

```bash
cd ~/ncs2
source /opt/intel/openvino_2022/setupvars.sh

# 1. Is the stick visible?
python3 scripts/check_device.py

# 2. Benchmark MYRIAD against CPU
python3 scripts/smoke_test.py models/face-detection-0200/FP16/face-detection-0200.xml

# 3. Face detection on an image
python3 scripts/detect_faces.py test.jpg -o detected.jpg
```

To run the analytics service, see [service/README.md](service/README.md).

## Scripts

| File | Purpose |
|---|---|
| `scripts/env.sh` | activate the OpenVINO environment |
| `scripts/check_device.py` | verify OpenVINO can see the MYRIAD |
| `scripts/detect_faces.py` | face detection with box overlay |
| `scripts/smoke_test.py` | smoke test plus MYRIAD vs CPU benchmark |
| `scripts/bench_models.py` | latency and async throughput across models |
| `scripts/analyze_clip.py` | run a clip through the detector, appraise a video source |
| `scripts/load_myriad.py` | steady inference load for power tests |
| `scripts/power_test.sh` | isolate the source of voltage drops |
| `scripts/calibrate_preview.py` | show what auto-calibration makes of the current picture |
| `scripts/tune_roi.py` | measure detector and tracker thresholds for ROI operation |
| `scripts/probe.py` | pulse of the running service: buffer, frames, memory |

Models are not stored in this repository. Prebuilt FP16 Open Model Zoo models are
downloaded directly:

```
https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.3/models_bin/1/<model>/FP16/
```

## Telling whether the stick is really working

The stick changes its USB identifier at the moment firmware is loaded into it:

```
before the first compile_model:    03e7:2485   (Intel Movidius MyriadX)
after:                             03e7:f63b   (booted, firmware running)
```

`lsusb | grep 03e7` is the fastest check. If the PID is still `2485`, no model has
ever been compiled for the MYRIAD.

## Being kind to the SD card

The system lives on an SD card, and a card wears out from the **number of write
operations**, not their volume. An audit showed almost all of it was wasted.

The main culprit was **rsyslog duplicating journald**. The stock rules:

```
*.*;auth,authpriv.none  -> /var/log/syslog       <- everything lands here
daemon.*                -> /var/log/daemon.log   <- and here, services are daemon
*.=info;*.=notice;...   -> /var/log/messages     <- and here
```

One log line from a systemd service hit the card **four times**: the journal plus
three text files. Then logrotate read them back and compressed them — another write.

| Change | Why | How to revert |
|---|---|---|
| `systemctl disable --now rsyslog` | removes the fourfold duplication | `systemctl enable --now rsyslog` |
| `/tmp` on tmpfs, 64 MB | temporary files no longer touch the card | `systemctl disable tmp.mount` |
| swap off, `/var/swap` deleted | swap on SD is pure wear; it was never used | `systemctl enable --now dphys-swapfile` |
| `vm.dirty_writeback_centisecs=6000` | flush once a minute instead of every five seconds: rarer, larger | delete `/etc/sysctl.d/90-sdcard-wear.conf` |
| journald: `SystemMaxFileSize=8M`, `RateLimitBurst=500` | a runaway process cannot burn the card with a flood of writes | delete `/etc/systemd/journald.conf.d/00-sdcard.conf` |
| the service logs a summary every 5 minutes instead of a line per vehicle | it used to be ~100 writes per minute at peak | `log_level: DEBUG` in `config.json` |

Result: **0.00 MB over 5 minutes** with the service running, against 134 MB over
49 minutes before the changes. Verified across a reboot — the settings persist and
the service comes back up on its own.

The root stays `rw,noatime` (it already was) — file access times are not updated.

The drop-in files are in [`config/`](config/):

| File | Install to |
|---|---|
| `journald-00-sdcard.conf` | `/etc/systemd/journald.conf.d/00-sdcard.conf` |
| `sysctl-90-sdcard-wear.conf` | `/etc/sysctl.d/90-sdcard-wear.conf` |
| `tmp.mount.d-size.conf` | `/etc/systemd/system/tmp.mount.d/size.conf` |

### What was deliberately NOT done

**The journal was left persistent.** Switching journald to `Storage=volatile` would
have removed the writes entirely, but it was the persistent journal that made the
14 August outage diagnosable — without it the evidence would have been wiped on
reboot. The trade of "a little writing in exchange for being able to investigate"
was made knowingly.

**`/var/log` was not moved to tmpfs** for the same reason.

**`commit=600` for ext4 was not set.** It would reduce metadata writes, but on a
board with power dips it increases the amount of unflushed data at the moment of a
possible power cut — and a corrupted filesystem costs more than the saved cycles.

## Known quirks

**`XLink_sem_wait ... XLinkResetRemote` on exit.** Appears when the process
terminates and the runtime resets the stick. It does not affect results — all
inferences have already completed by then. Cosmetic.

**FP16 models only.** The Myriad X cannot do FP32. When converting, use
`mo --compress_to_fp16`.

**Model conversion is not done on the Pi.** Model Optimizer pulls in
TensorFlow/PyTorch, which have no business on 909 MB of RAM. The workflow is:
convert on an x86 machine (`pip install openvino-dev==2022.3.1`), then `scp` the
finished `.xml`/`.bin` to the Pi.

## ⚠️ Constraints worth remembering

**The OpenVINO version is pinned to 2022.3.1 forever.** Starting with 2023.0 the
MYRIAD plugin was cut from the OpenVINO codebase — the device is end-of-life.
OpenVINO must not be upgraded.

**Upgrading the OS to bookworm will break the Python API.** In the OpenVINO 2022.3.1
archive the bindings are built for Python 3.7 and 3.9 only; bullseye has 3.9.2,
bookworm has 3.11. There is nothing to rebuild the bindings with. As long as this
project lives, the system stays on bullseye.

**USB 2.0 sharing a bus with Ethernet.** On a Pi 3 the network chip hangs off the
same `dwc_otg` controller as the USB ports. The stick is designed for USB 3.0. This
does not affect computation inside the Myriad, but it does affect model loading and
frame throughput.

**Power: the dips are caused by the CPU, not the stick.** This was established
experimentally — see `scripts/power_test.sh`. Loads were isolated, 90 s per
scenario, counting new `Undervoltage detected` events in `dmesg`:

| Scenario | NCS2 | CPU | Voltage drop | Peak temp |
|---|---|---|---|---|
| A — NCS2 only, 1572 inferences | working | idle | **no** | 58 °C |
| B — `sha1sum` ×4 cores | idle | 100%, no SIMD | **no** | 83.8 °C |
| C — A and B together | working | 100%, no SIMD | **no** | 74 °C |
| D — OpenVINO inference on CPU | **not booted** | 100%, NEON/SIMD | **YES** | 68.8 °C |

Scenario D is decisive: the stick stayed in state `2485` the whole time, meaning no
firmware was loaded into it and it was not used at all. The voltage dropped anyway.
The original event during the benchmark reproduces reliably (repeated twice), and
the culprit is the CPU inference phase, not the MYRIAD.

The subtlety: a synthetic `sha1sum` load on all four cores does **not** cause a dip,
even though it runs hotter (83.8 °C against 68.8 °C). It is not core utilisation as
such but the instruction mix — the ArmCompute NEON kernels in the OpenVINO CPU
plugin draw noticeably more current than memory-bound `sha1sum`. High temperature
and voltage drop are two independent phenomena here.

**Practical conclusion: a powered USB hub is not needed for the NCS2.** The stick
sustained 1572 back-to-back inferences (17.5 FPS with no degradation) at 58 °C and
zero events. Dips are a question of power supply quality under heavy core
computation — which is exactly what we avoid by moving inference onto the stick. If
you plan to load the cores in parallel, a 5.1 V / 2.5 A supply is worth having.

Checks:
```bash
vcgencmd get_throttled           # high bits: 16 - a dip occurred, 17 - frequency capped, 18 - throttling
sudo dmesg -T | grep -i voltage  # timestamped events
bash scripts/power_test.sh       # full load isolation, ~6 minutes
```

## Repository layout

```
config/         systemd and sysctl drop-ins for SD-card wear
docs/           design document and video source appraisal
scripts/        device checks, benchmarks, power tests, calibration tools
service/        the traffic analytics service itself
service/tests/  scene analysis, PTZ and whole-pipeline tests (no stick needed)
```

## Licence

Not chosen yet. Until one is added, the usual default applies: all rights reserved.
