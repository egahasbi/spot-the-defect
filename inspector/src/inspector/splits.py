"""Fixed, saved train / validation / dev / test splits."""

import csv
import random
from itertools import groupby
from pathlib import Path

from inspector.config import NORMAL_SHARES, SEED
from inspector.data import Item

SPLITS = ("train", "validation", "dev", "test")


def make_splits(items: list[Item], category: str, seed: int = SEED) -> dict[str, str]:
    """Map each image to a split. Train and validation get normal images only."""
    rng = random.Random(f"{seed}-{category}")
    ordered = sorted(items, key=lambda item: item.image)

    normal = [item.image for item in ordered if not item.is_defective]
    rng.shuffle(normal)
    result: dict[str, str] = {}
    start = 0
    total_share = 0.0
    for split in SPLITS:
        total_share += NORMAL_SHARES[split]
        end = len(normal) if split == SPLITS[-1] else round(total_share * len(normal))
        result.update(dict.fromkeys(normal[start:end], split))
        start = end

    # Defects: shuffle within each defect type, then deal them alternately to dev and test.
    defective = sorted((i for i in ordered if i.is_defective), key=lambda i: (i.label, i.image))
    dealt: list[str] = []
    for _, group in groupby(defective, key=lambda item: item.label):
        images = [item.image for item in group]
        rng.shuffle(images)
        dealt.extend(images)
    for position, image in enumerate(dealt):
        result[image] = "dev" if position % 2 == 0 else "test"
    return result


def save_splits(path: Path, items: list[Item], splits: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["image", "split", "label"])
        for item in sorted(items, key=lambda item: item.image):
            writer.writerow([item.image, splits[item.image], item.label])


def load_splits(path: Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["image"]: row["split"] for row in csv.DictReader(handle)}
