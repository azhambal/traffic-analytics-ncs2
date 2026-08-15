#!/bin/bash
# Activate the OpenVINO 2022.3.1 environment for working with the NCS2.
# Usage:  source scripts/env.sh
#
# Deliberately not put into ~/.bashrc: the environment is picked up only where
# it is needed and does not affect other sessions.

OPENVINO_DIR=/opt/intel/openvino_2022

if [ ! -f "$OPENVINO_DIR/setupvars.sh" ]; then
    echo "OpenVINO not found in $OPENVINO_DIR" >&2
    return 1 2>/dev/null || exit 1
fi

# shellcheck source=/dev/null
source "$OPENVINO_DIR/setupvars.sh"

echo "OpenVINO 2022.3.1 activated (MYRIAD + ARM CPU)"
