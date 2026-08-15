#!/bin/bash
# Isolating the source of voltage drops on a Pi 3.
#
# Three isolated scenarios, 90 s each. After each one we count NEW
# "Undervoltage detected" events in dmesg (vcgencmd flags are sticky until
# reboot, whereas dmesg gives one line per event).
#
#   A) NCS2 only  -- the stick crunches inference, the cores idle
#   B) CPU only   -- 4 cores under load, the stick unused
#   C) both       -- reproduces the original benchmark conditions

set -u
MODEL=~/ncs2/models/face-detection-0200/FP16/face-detection-0200.xml
DURATION=${DURATION:-90}

count_uv() { sudo -n dmesg | grep -c "Undervoltage detected"; }

report() {
    local phase="$1" before="$2"
    local after; after=$(count_uv)
    local new=$(( after - before ))
    printf "  undervoltage events: %d   temp=%s   throttled=%s\n" \
        "$new" "$(vcgencmd measure_temp | cut -d= -f2)" \
        "$(vcgencmd get_throttled | cut -d= -f2)"
    if [ "$new" -gt 0 ]; then
        echo "  >>> $phase DOES cause voltage drops"
    else
        echo "  >>> $phase does not cause voltage drops"
    fi
    echo
}

cpu_burn() {
    # Wait only for our own processes: a bare `wait` would also reap the
    # background MYRIAD load from scenario C.
    local secs="$1" pids=()
    for _ in 1 2 3 4; do
        timeout "$secs" sha1sum /dev/zero &
        pids+=($!)
    done
    wait "${pids[@]}"
}

echo "=== Load isolation, $DURATION s per scenario ==="
echo "start: throttled=$(vcgencmd get_throttled | cut -d= -f2), temp=$(vcgencmd measure_temp | cut -d= -f2)"
echo "undervoltage events since boot: $(count_uv)"
echo

echo "--- A) NCS2 only (cores idle) ---"
b=$(count_uv)
python3 ~/ncs2/scripts/load_myriad.py "$MODEL" --seconds "$DURATION" --device MYRIAD
report "NCS2 alone" "$b"
sleep 20

echo "--- B) CPU only (4 cores, stick unused) ---"
b=$(count_uv)
cpu_burn "$DURATION"
echo "[load] CPU: load finished"
report "CPU alone" "$b"
sleep 20

echo "--- C) NCS2 + CPU at the same time ---"
b=$(count_uv)
python3 ~/ncs2/scripts/load_myriad.py "$MODEL" --seconds "$DURATION" --device MYRIAD &
ov_pid=$!
cpu_burn "$DURATION"
wait $ov_pid
report "NCS2 + CPU together" "$b"

echo "=== full undervoltage log ==="
sudo -n dmesg -T | grep -iE "Undervoltage|Voltage normalised" | tail -20
