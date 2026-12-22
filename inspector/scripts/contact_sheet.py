"""Stage 0: check the VisA download and show defects at phone size.

Outputs (local only, except the statistics):
  data/contact_sheets/<category>.jpg   random good and defective items, 360 px wide
  data/contact_sheets/index.html       the same images, sharp on high-density screens
  docs/stage0/dataset.json             image counts and defect sizes
"""

import csv
import json
import math
import random
import statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "VisA"
OUT = ROOT / "data" / "contact_sheets"
STATS = ROOT / "docs" / "stage0" / "dataset.json"

SEED = 0
PER_CLASS = 6
PHONE_WIDTH = 360  # CSS pixels across a typical phone screen
MODEL_SIZE = 224  # input side of the benchmarked model
TINY_PX = 5  # equivalent diameter below this is treated as very small

# Image counts from https://github.com/amazon-science/spot-diff (normal, anomaly)
EXPECTED = {
    "candle": (1000, 100),
    "capsules": (602, 100),
    "cashew": (500, 100),
    "chewinggum": (503, 100),
    "fryum": (500, 100),
    "macaroni1": (1000, 100),
    "macaroni2": (1000, 100),
    "pcb1": (1004, 100),
    "pcb2": (1001, 100),
    "pcb3": (1006, 100),
    "pcb4": (1005, 100),
    "pipe_fryum": (500, 100),
}


def read_annotations(category: str) -> tuple[list[Path], list[tuple[Path, Path]]]:
    normal: list[Path] = []
    anomaly: list[tuple[Path, Path]] = []
    with open(DATA / category / "image_anno.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["label"] == "normal":
                normal.append(DATA / row["image"])
            else:
                anomaly.append((DATA / row["image"], DATA / row["mask"]))
    return sorted(normal), sorted(anomaly)


def load_mask(path: Path) -> Image.Image:
    """VisA masks store a defect class index per pixel; anything above 0 is defective."""
    return Image.open(path).convert("L").point(lambda value: 255 if value else 0)


def defect_diameters(mask: Image.Image) -> tuple[float, float]:
    """Diameter of a circle with the total defect area, at phone and model resolution."""
    area = mask.histogram()[255]
    width, height = mask.size
    phone_area = area * (PHONE_WIDTH / width) ** 2
    model_area = area * (MODEL_SIZE / width) * (MODEL_SIZE / height)
    return 2 * math.sqrt(phone_area / math.pi), 2 * math.sqrt(model_area / math.pi)


def resized(image: Image.Image, width: int) -> Image.Image:
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def zoom_on_defect(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Crop around the defect with margin, keeping the aspect ratio, and outline it."""
    left, top, right, bottom = mask.getbbox()
    width = min(image.width, max((right - left) * 2, image.width // 4))
    width = max(width, min(image.width, (bottom - top) * 2 * image.width // image.height))
    height = width * image.height // image.width
    x = min(max((left + right - width) // 2, 0), image.width - width)
    y = min(max((top + bottom - height) // 2, 0), image.height - height)
    crop = image.crop((x, y, x + width, y + height))
    draw = ImageDraw.Draw(crop)
    box = (left - x, top - y, right - x, bottom - y)
    draw.rectangle(box, outline=(255, 0, 255), width=max(2, width // 200))
    return crop


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tiles").mkdir(exist_ok=True)
    STATS.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    html = [
        "<!doctype html><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>VisA contact sheets</title>",
        "<style>body{font-family:sans-serif;margin:0;padding:8px}img{width:360px;max-width:100%}"
        "div{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0}</style>",
    ]
    stats: dict[str, dict[str, float]] = {}

    for category, expected in EXPECTED.items():
        normal, anomaly = read_annotations(category)
        found = (len(normal), len(anomaly))
        if found != expected:
            raise SystemExit(f"{category}: expected {expected} images, found {found}")

        sizes = [defect_diameters(load_mask(mask)) for _, mask in anomaly]
        phone = [size[0] for size in sizes]
        model = [size[1] for size in sizes]
        stats[category] = {
            "normal": found[0],
            "anomaly": found[1],
            "median_diameter_phone_px": round(statistics.median(phone), 1),
            "tiny_share_phone": round(sum(d < TINY_PX for d in phone) / len(phone), 2),
            "median_diameter_model_px": round(statistics.median(model), 1),
            "tiny_share_model": round(sum(d < TINY_PX for d in model) / len(model), 2),
        }

        rng = random.Random(f"{SEED}-{category}")
        good = rng.sample(normal, PER_CLASS)
        bad = rng.sample(anomaly, PER_CLASS)
        rows: list[list[tuple[str, Image.Image]]] = []
        for good_path, (bad_path, mask_path) in zip(good, bad, strict=True):
            bad_image = Image.open(bad_path).convert("RGB")
            rows.append(
                [
                    (f"GOOD {good_path.stem}", Image.open(good_path).convert("RGB")),
                    (f"DEFECT {bad_path.stem}", bad_image),
                    ("zoom on defect", zoom_on_defect(bad_image, load_mask(mask_path))),
                ]
            )

        tile_height = max(resized(image, PHONE_WIDTH).height for row in rows for _, image in row)
        label_height = 26
        gap = 10
        sheet = Image.new(
            "RGB",
            (3 * PHONE_WIDTH + 2 * gap, PER_CLASS * (tile_height + label_height)),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        html.append(f"<h2>{category}</h2>")
        for r, row in enumerate(rows):
            html.append("<div>")
            for c, (label, image) in enumerate(row):
                x = c * (PHONE_WIDTH + gap)
                y = r * (tile_height + label_height)
                draw.text((x + 4, y + 3), label, fill="black", font=font)
                sheet.paste(resized(image, PHONE_WIDTH), (x, y + label_height))
                name = f"{category}_{r}_{c}.jpg"
                resized(image, 2 * PHONE_WIDTH).save(OUT / "tiles" / name, quality=90)
                html.append(f"<figure><img src='tiles/{name}'><br>{label}</figure>")
            html.append("</div>")
        sheet.save(OUT / f"{category}.jpg", quality=92)
        print(category, stats[category])

    (OUT / "index.html").write_text("\n".join(html), encoding="utf-8")
    STATS.write_text(
        json.dumps(
            {
                "seed": SEED,
                "phone_width_px": PHONE_WIDTH,
                "model_size_px": MODEL_SIZE,
                "tiny_below_px": TINY_PX,
                "categories": stats,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
