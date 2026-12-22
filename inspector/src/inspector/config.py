"""Paths and fixed settings shared by every step."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "VisA"
CACHE_DIR = ROOT / "data" / "cache"
MODELS_DIR = ROOT / "models"
INSPECTOR_DIR = ROOT / "inspector"
SPLITS_DIR = INSPECTOR_DIR / "splits"
CROPS_FILE = INSPECTOR_DIR / "crops.json"
RESULTS_DIR = ROOT / "docs" / "stage1"

SEED = 0
INPUT_SIZE = 224
TARGET_FALSE_ALARM_RATE = 0.05

# Shares of the normal images. Defective images are split half and half into dev and test.
NORMAL_SHARES = {"train": 0.60, "validation": 0.12, "dev": 0.14, "test": 0.14}


def categories() -> list[str]:
    text = (INSPECTOR_DIR / "categories.json").read_text(encoding="utf-8")
    return list(json.loads(text)["categories"])
