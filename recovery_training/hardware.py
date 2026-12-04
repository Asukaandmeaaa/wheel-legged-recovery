"""Locate the hardware description supplied by the operator."""
import json
import os
from pathlib import Path


ASSET_DIR = Path(os.environ.get("ROBOT_ASSET_DIR", Path(__file__).resolve().parents[1] / "resources/robot")).expanduser()
try:
    with (ASSET_DIR / "hardware.json").open(encoding="utf-8") as stream:
        HARDWARE = json.load(stream)
except FileNotFoundError as exc:
    raise FileNotFoundError(
        "Set ROBOT_ASSET_DIR to your local robot asset directory containing hardware.json."
    ) from exc
