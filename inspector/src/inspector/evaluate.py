"""Fit, set the threshold and score.

Usage:
  python -m inspector.evaluate dev  [--models ...] [--categories ...]
  python -m inspector.evaluate test
The test run uses only the baseline and the model named in docs/stage1/chosen.json.
Finished results are skipped, so an interrupted run can simply be restarted.
"""

import argparse
import json
import time
from typing import Any

import numpy as np
from PIL import Image

from inspector import models
from inspector.config import (
    CACHE_DIR,
    DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    TARGET_FALSE_ALARM_RATE,
    categories,
)
from inspector.data import Item, read_annotations
from inspector.metrics import aupro, auroc, threshold_for_false_alarms, wilson_interval
from inspector.splits import load_splits


def load_category(category: str) -> tuple[list[Item], np.ndarray, np.ndarray, np.ndarray]:
    items = read_annotations(DATA_DIR, category)
    saved = load_splits(SPLITS_DIR / f"{category}.csv")
    splits = np.array([saved[item.image] for item in items])
    with np.load(CACHE_DIR / category / "inputs.npz") as cache:
        return items, splits, cache["images"], cache["masks"]


def report(
    items: list[Item], maps: np.ndarray, scores: np.ndarray, masks: np.ndarray, threshold: float
) -> dict[str, Any]:
    defective = np.array([item.is_defective for item in items])
    flagged = scores > threshold
    caught = int(flagged[defective].sum())
    alarms = int(flagged[~defective].sum())
    image_auroc, image_ci = auroc(scores, defective)
    region_score, region_ci = aupro(maps, masks)
    return {
        "defective": int(defective.sum()),
        "good": int((~defective).sum()),
        "auroc": image_auroc,
        "auroc_ci": image_ci,
        "aupro": region_score,
        "aupro_ci": region_ci,
        "caught": caught,
        "caught_ci": wilson_interval(caught, int(defective.sum())),
        "false_alarms": alarms,
        "false_alarm_ci": wilson_interval(alarms, int((~defective).sum())),
        "scores": [
            {"image": item.image, "label": item.label, "score": float(score)}
            for item, score in zip(items, scores, strict=True)
        ],
    }


def save_heatmaps(
    folder: str, items: list[Item], images: np.ndarray, maps: np.ndarray, masks: np.ndarray
) -> None:
    """For looking at, not for measuring: photo with the true defect outlined, then heatmap."""
    target = CACHE_DIR.parent / "heatmaps" / folder
    target.mkdir(parents=True, exist_ok=True)
    low, high = np.percentile(maps, [50, 99.9])
    for item, image, score_map, mask in zip(items, images, maps, masks, strict=True):
        if not item.is_defective:
            continue
        outline = image.copy()
        inner = mask & np.roll(mask, 3, 0) & np.roll(mask, -3, 0)
        inner &= np.roll(mask, 3, 1) & np.roll(mask, -3, 1)
        outline[mask & ~inner] = (255, 0, 255)
        heat = np.clip((score_map - low) / max(high - low, 1e-9), 0, 1)[..., None]
        overlay = image * (1 - 0.7 * heat) + np.array([255, 0, 0]) * 0.7 * heat
        pair = np.concatenate([outline, overlay.astype(np.uint8)], axis=1)
        Image.fromarray(pair).save(target / f"{item.image.rsplit('/', 1)[-1]}.png")


def run(category: str, name: str, split: str) -> None:
    out = RESULTS_DIR / split / category / f"{name}.json"
    if out.exists():
        print(f"{split} {category} {name}: already done")
        return
    items, splits, images, masks = load_category(category)
    model = models.create(name)
    saved = MODELS_DIR / category / f"{name}.pt"
    started = time.perf_counter()
    if split == "dev":
        model.fit(images[splits == "train"])
        saved.parent.mkdir(parents=True, exist_ok=True)
        model.save(saved)
        _, validation = model.predict(images[splits == "validation"])
        threshold = threshold_for_false_alarms(validation, TARGET_FALSE_ALARM_RATE)
    else:
        # The test run reuses the fitted model and threshold from the dev run.
        model.load(saved)
        dev = RESULTS_DIR / "dev" / category / f"{name}.json"
        threshold = json.loads(dev.read_text(encoding="utf-8"))["threshold"]

    chosen = splits == split
    selected = [item for item, keep in zip(items, chosen, strict=True) if keep]
    maps, scores = model.predict(images[chosen])
    result = {
        "category": category,
        "model": name,
        "split": split,
        "threshold": threshold,
        "train_images": int((splits == "train").sum()),
        "validation_images": int((splits == "validation").sum()),
        "data_bytes": model.data_bytes(),
        **report(selected, maps, scores, masks[chosen], threshold),
    }
    save_heatmaps(f"{split}/{category}/{name}", selected, images[chosen], maps, masks[chosen])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(
        f"{split} {category} {name}: AUROC {result['auroc']:.3f}, AUPRO {result['aupro']:.3f}, "
        f"caught {result['caught']}/{result['defective']}, "
        f"false alarms {result['false_alarms']}/{result['good']}, "
        f"{(time.perf_counter() - started) / 60:.1f} min",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--models", nargs="+", choices=models.MODELS)
    parser.add_argument("--categories", nargs="+")
    args = parser.parse_args()
    if args.split == "test":
        if args.models:
            parser.error("the test run always uses the baseline and the chosen model")
        choice = json.loads((RESULTS_DIR / "chosen.json").read_text(encoding="utf-8"))
        names = ["baseline", choice["model"]]
    else:
        names = args.models or list(models.MODELS)
    for category in args.categories or categories():
        for name in names:
            run(category, name, args.split)


if __name__ == "__main__":
    main()
