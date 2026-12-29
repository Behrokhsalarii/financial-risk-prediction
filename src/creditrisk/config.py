"""Typed access to YAML configuration files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(name: str) -> dict[str, Any]:
    path = ROOT / "configs" / name
    with path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    return data


def load_base() -> dict[str, Any]:
    return load_yaml("base.yaml")


def load_policy() -> dict[str, Any]:
    return load_yaml("policy.yaml")
