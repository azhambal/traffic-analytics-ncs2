"""Configuration loading.

JSON rather than YAML: there is no pyyaml on the board, and pulling in a
dependency for three dozen parameters is not worth it -- json is in the
standard library.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LineConfig:
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    positive_direction: str
    negative_direction: str


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    lines: list[LineConfig] = field(default_factory=list)

    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})

    @property
    def source(self) -> dict[str, Any]:
        return self.section("source")

    @property
    def detector(self) -> dict[str, Any]:
        return self.section("detector")

    @property
    def classifier(self) -> dict[str, Any]:
        return self.section("classifier")

    @property
    def tracker(self) -> dict[str, Any]:
        return self.section("tracker")

    @property
    def web(self) -> dict[str, Any]:
        return self.section("web")

    @property
    def calibration(self) -> dict[str, Any]:
        return self.section("calibration")

    @property
    def ptz(self) -> dict[str, Any]:
        return self.section("ptz")


def load(path: str | Path) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    lines = [
        LineConfig(
            name=item["name"],
            p1=tuple(item["p1"]),
            p2=tuple(item["p2"]),
            positive_direction=item.get("positive_direction", "+"),
            negative_direction=item.get("negative_direction", "-"),
        )
        for item in raw.get("counting", {}).get("lines", [])
    ]
    return Config(raw=raw, lines=lines)
