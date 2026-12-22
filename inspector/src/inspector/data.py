"""Read VisA annotations, images and masks."""

import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Item:
    """One photo. Paths are relative to the dataset folder."""

    image: str
    label: str
    mask: str | None

    @property
    def is_defective(self) -> bool:
        return self.label != "normal"


def read_annotations(data_dir: Path, category: str) -> list[Item]:
    with open(data_dir / category / "image_anno.csv", newline="", encoding="utf-8") as handle:
        items = [
            Item(row["image"], row["label"], row["mask"] or None) for row in csv.DictReader(handle)
        ]
    return sorted(items, key=lambda item: item.image)


def load_image(data_dir: Path, item: Item) -> Image.Image:
    return Image.open(data_dir / item.image).convert("RGB")


def load_mask(path: Path) -> Image.Image:
    """VisA masks store a defect class index per pixel; anything above 0 is defective."""
    return Image.open(path).convert("L").point(lambda value: 255 if value else 0)
