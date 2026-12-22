"""Make the splits, the crop box and the cached model inputs for each category.

Usage: python -m inspector.prepare
"""

import json

import numpy as np
from PIL import Image, ImageDraw

from inspector.config import CACHE_DIR, CROPS_FILE, DATA_DIR, SPLITS_DIR, categories
from inspector.data import load_image, load_mask, read_annotations
from inspector.duplicates import closest_pairs, thumbnail
from inspector.preprocessing import cut_off, fitting_box, prepare_image, prepare_mask, product_box
from inspector.splits import make_splits, save_splits

PAIRS_SHOWN = 6


def main() -> None:
    crops: dict[str, dict[str, object]] = {}
    for category in categories():
        items = read_annotations(DATA_DIR, category)
        splits = make_splits(items, category)
        save_splits(SPLITS_DIR / f"{category}.csv", items, splits)

        boxes = []
        thumbs = []
        size = load_image(DATA_DIR, items[0]).size
        for item in items:
            image = load_image(DATA_DIR, item)
            if image.size != size:
                raise SystemExit(f"{item.image}: size {image.size} differs from {size}")
            box = product_box(image)
            boxes.append(box)
            thumbs.append(thumbnail(image.crop(box)))
        train = [b for b, item in zip(boxes, items, strict=True) if splits[item.image] == "train"]
        box, margin = fitting_box(train, boxes, size)

        out = CACHE_DIR / category
        out.mkdir(parents=True, exist_ok=True)
        images = np.stack([prepare_image(load_image(DATA_DIR, item), box) for item in items])
        masks = np.zeros(images.shape[:3], dtype=bool)
        mask_pixels = mask_pixels_outside = 0
        for index, item in enumerate(items):
            if item.mask is None:
                continue
            mask = load_mask(DATA_DIR / item.mask)
            total = mask.histogram()[255]
            mask_pixels += total
            mask_pixels_outside += total - mask.crop(box).histogram()[255]
            masks[index] = prepare_mask(mask, box)
        np.savez(out / "inputs.npz", images=images, masks=masks)

        excess = [cut_off(b, box) for b in boxes]
        crops[category] = {
            "photo_size": list(size),
            "box": list(box),
            "margin": margin,
            "photos_with_product_cut_over_2pct": int(sum(e > 0.02 for e in excess)),
            "worst_cut_share": round(max(excess), 3),
            "defect_pixels_outside_share": round(mask_pixels_outside / mask_pixels, 4),
        }

        pairs = closest_pairs(np.stack(thumbs), PAIRS_SHOWN)
        sheet = Image.new("RGB", (640, 320 * PAIRS_SHOWN), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (a, b, similarity) in enumerate(pairs):
            for column, index in enumerate((a, b)):
                tile = load_image(DATA_DIR, items[index]).crop(boxes[index])
                tile.thumbnail((320, 300))
                sheet.paste(tile, (320 * column, 320 * row + 18))
                label = f"{items[index].image.split('/', 2)[-1]} {splits[items[index].image]}"
                draw.text((320 * column + 4, 320 * row + 3), f"{label} {similarity:.3f}", "black")
        sheet.save(out / "closest_pairs.jpg", quality=90)

        print(category, crops[category], "closest", [round(p[2], 3) for p in pairs])

    CROPS_FILE.write_text(json.dumps(crops, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
