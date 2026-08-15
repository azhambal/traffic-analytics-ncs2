#!/usr/bin/env python3
"""Check that OpenVINO can see the Neural Compute Stick 2.

Run after `source /opt/intel/openvino_2022/setupvars.sh`.
"""
import subprocess
import sys

from openvino.runtime import Core, get_version


def lsusb_myriad():
    """Return the lsusb lines that belong to Movidius (VID 03e7)."""
    out = subprocess.run(["lsusb"], capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines() if "03e7:" in ln]


def main():
    core = Core()
    print("OpenVINO:", get_version())
    print("available_devices:", core.available_devices)
    print()

    for dev in core.available_devices:
        try:
            name = core.get_property(dev, "FULL_DEVICE_NAME")
        except Exception as exc:  # noqa: BLE001
            name = f"(unavailable: {exc})"
        print(f"  {dev:10s} -> {name}")

    print()
    print("USB (VID 03e7):")
    for line in lsusb_myriad() or ["  no Movidius devices found"]:
        print(" ", line)

    has_myriad = any(d.startswith("MYRIAD") for d in core.available_devices)
    print()
    print("RESULT:", "MYRIAD available" if has_myriad else "MYRIAD MISSING")
    return 0 if has_myriad else 1


if __name__ == "__main__":
    sys.exit(main())
