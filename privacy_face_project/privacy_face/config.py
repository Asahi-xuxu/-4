from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "config.json"


def _load() -> dict[str, Any]:
    if not CONFIG_FILE.exists():
        return {"paths": {}}
    with CONFIG_FILE.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("config.json must contain a JSON object")
    return data


def path(key: str, default: str) -> Path:
    value = _load().get("paths", {}).get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"Configured path {key!r} must be a string")
    configured = Path(value).expanduser()
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


def section(name: str) -> dict[str, Any]:
    value = _load().get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"config.json section {name!r} must be an object")
    return value
