#!/usr/bin/env python3
"""Entry point of the traffic analytics service.

    source /opt/intel/openvino_2022/setupvars.sh
    python3 run.py --config config.json
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traffic import config as config_module  # noqa: E402
from traffic.app import Application  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config",
                        default=str(Path(__file__).parent / "config.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    # Logging is configured before the application is built: compiling the
    # models takes seconds, and that needs to be visible as it happens rather
    # than after the fact.
    cfg = config_module.load(args.config)
    level = args.log_level or cfg.raw.get("log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)-18s %(message)s",
        datefmt="%H:%M:%S",
    )

    Application(args.config).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
