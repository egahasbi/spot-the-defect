from pathlib import Path

import numpy as np
import pytest
from inspector.config import SPLITS_DIR, categories
from inspector.data import Item, read_annotations
from inspector.metrics import aupro, threshold_for_false_alarms, wilson_interval
from inspector.models import MeanImage
from inspector.preprocessing import category_box, cut_off, prepare_mask, product_box
from PIL import Image

from inspector.splits import load_splits, make_splits


def fake_items(normal: int = 100, defective: int = 20) -> list[Item]:
    good = [Item(f"x/Normal/{i:03}.jpg", "normal", None) for i in range(normal)]
    bad = [
        Item(f"x/Anomaly/{i:03}.jpg", "dent" if i % 3 else "burn", f"x/Masks/{i:03}.png")
        for i in range(defective)
    ]
    return good + bad


def test_every_image_is_in_exactly_one_split_and_train_is_clean() -> None:
    items = fake_items()
    splits = make_splits(items, "x")
    assert set(splits) == {item.image for item in items}
    for item in items:
        if item.is_defective:
            assert splits[item.image] in {"dev", "test"}
    assert sum(splits[i.image] == "dev" for i in items if i.is_defective) == 10
    assert sum(value == "train" for value in splits.values()) == 60


def test_splits_depend_only_on_the_seed() -> None:
    items = fake_items()
    assert make_splits(items, "x") == make_splits(list(reversed(items)), "x")
    assert make_splits(items, "x") != make_splits(items, "x", seed=1)


@pytest.mark.parametrize("category", categories())
def test_saved_splits_are_clean(category: str) -> None:
    path = SPLITS_DIR / f"{category}.csv"
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    splits = load_splits(path)
    assert len(rows) == len(splits)  # no image is listed twice
    for row in rows:
        _, split, label = row.split(",", 2)
        if split in {"train", "validation"}:
            assert label == "normal"


def test_read_annotations(tmp_path: Path) -> None:
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "image_anno.csv").write_text(
        "image,label,mask\nx/b.jpg,dent,x/b.png\nx/a.jpg,normal,\n", encoding="utf-8"
    )
    first, second = read_annotations(tmp_path, "x")
    assert (first.image, first.is_defective, first.mask) == ("x/a.jpg", False, None)
    assert second.is_defective


def test_threshold_keeps_false_alarms_at_or_below_the_target() -> None:
    scores = np.arange(100, dtype=float)
    threshold = threshold_for_false_alarms(scores, 0.05)
    assert (scores > threshold).sum() == 5


def test_wilson_interval_contains_the_share() -> None:
    low, high = wilson_interval(0, 50)
    assert low == 0.0
    assert 0 < high < 0.1


def test_aupro_is_high_for_a_perfect_map_and_low_for_an_inverted_one() -> None:
    masks = np.zeros((4, 32, 32), dtype=bool)
    masks[0, 4:8, 4:8] = masks[1, 20:30, 20:30] = True
    noise = np.random.default_rng(0).random(masks.shape) * 0.1
    assert aupro(masks + noise, masks)[0] > 0.98
    assert aupro(noise - masks, masks)[0] < 0.02


def test_crop_box_finds_the_product() -> None:
    photo = np.full((300, 400, 3), 30, dtype=np.uint8)
    photo[100:200, 150:300] = 220
    box = product_box(Image.fromarray(photo))
    assert cut_off((150, 100, 300, 200), box) < 0.02
    square = category_box([box], (400, 300))
    assert cut_off((150, 100, 300, 200), square) == 0
    assert square[2] - square[0] == square[3] - square[1]


def test_tiny_defect_survives_resizing() -> None:
    mask = np.zeros((1000, 1000), dtype=np.uint8)
    mask[500, 500] = 255
    assert prepare_mask(Image.fromarray(mask), (0, 0, 1000, 1000)).sum() >= 1


def test_baseline_gives_the_same_result_twice_and_finds_a_patch() -> None:
    rng = np.random.default_rng(0)
    normal = rng.integers(100, 110, (8, 64, 64, 3), dtype=np.uint8)
    odd = normal[:1].copy()
    odd[0, 20:30, 20:30] = 255
    first, second = MeanImage(), MeanImage()
    first.fit(normal)
    second.fit(normal)
    assert np.array_equal(first.predict(odd)[1], second.predict(odd)[1])
    assert first.predict(odd)[1][0] > first.predict(normal)[1].max()
