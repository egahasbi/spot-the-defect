"""Cut every photo of a category with one fixed box, then resize to the model input.

One box per category (not one per photo) so that the browser can repeat it exactly.
The box comes from the training images only.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

from inspector.config import INPUT_SIZE

Box = tuple[int, int, int, int]  # left, top, right, bottom
WORK_WIDTH = 256
MIN_COLOR_DISTANCE = 30.0
MARGIN = 0.04
MAX_CUT = 0.02  # share of the box side that a product may stick out


def _otsu(values: np.ndarray) -> float:
    counts, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(counts)
    mass = np.cumsum(counts * centers)
    other = weight[-1] - weight
    valid = (weight > 0) & (other > 0)
    between = np.zeros_like(centers)
    between[valid] = (
        weight[valid]
        * other[valid]
        * (mass[valid] / weight[valid] - (mass[-1] - mass[valid]) / other[valid]) ** 2
    )
    return float(centers[int(np.argmax(between))])


def product_box(image: Image.Image) -> Box:
    """Bounding box of whatever differs from the background colour at the photo's edge."""
    scale = image.width / WORK_WIDTH
    small = image.resize((WORK_WIDTH, round(image.height / scale)), Image.Resampling.BILINEAR)
    pixels = ndimage.gaussian_filter(np.asarray(small, dtype=np.float32), sigma=(1.5, 1.5, 0))
    edge = 6
    border = np.concatenate(
        [
            pixels[:edge].reshape(-1, 3),
            pixels[-edge:].reshape(-1, 3),
            pixels[:, :edge].reshape(-1, 3),
            pixels[:, -edge:].reshape(-1, 3),
        ]
    )
    distance = np.linalg.norm(pixels - np.median(border, axis=0), axis=2)
    foreground = distance > max(_otsu(distance), MIN_COLOR_DISTANCE)
    foreground = ndimage.binary_opening(foreground, iterations=1)
    labels, count = ndimage.label(foreground)
    if count == 0:
        return (0, 0, image.width, image.height)
    areas = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(areas >= 0.05 * areas.max()) + 1
    rows, columns = np.nonzero(np.isin(labels, keep))
    return (
        int(columns.min() * scale),
        int(rows.min() * scale),
        min(image.width, int((columns.max() + 1) * scale)),
        min(image.height, int((rows.max() + 1) * scale)),
    )


def category_box(boxes: list[Box], size: tuple[int, int], margin: float = MARGIN) -> Box:
    """A box, square where the photo allows, that holds the product in nearly all photos."""
    array = np.asarray(boxes)
    left, top = np.percentile(array[:, :2], 0.5, axis=0)
    right, bottom = np.percentile(array[:, 2:], 99.5, axis=0)
    pad = margin * max(right - left, bottom - top)
    side = max(right - left, bottom - top) + 2 * pad
    width, height = min(round(side), size[0]), min(round(side), size[1])
    x = min(max(round((left + right - width) / 2), 0), size[0] - width)
    y = min(max(round((top + bottom - height) / 2), 0), size[1] - height)
    return (x, y, x + width, y + height)


def fitting_box(train: list[Box], every: list[Box], size: tuple[int, int]) -> tuple[Box, float]:
    """Box from the training photos, widened until no photo's product is cut noticeably.

    Widening looks only at product outlines, never at labels or scores.
    """
    for step in range(20):
        margin = round(MARGIN + 0.02 * step, 2)
        box = category_box(train, size, margin)
        if all(cut_off(other, box) <= MAX_CUT for other in every):
            break
    return box, margin


def cut_off(inner: Box, outer: Box) -> float:
    """How far `inner` sticks out of `outer`, as a share of the outer box's longer side."""
    excess = max(
        outer[0] - inner[0], outer[1] - inner[1], inner[2] - outer[2], inner[3] - outer[3], 0
    )
    return excess / max(outer[2] - outer[0], outer[3] - outer[1])


def prepare_image(image: Image.Image, box: Box, size: int = INPUT_SIZE) -> np.ndarray:
    resized = image.crop(box).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def prepare_mask(mask: Image.Image, box: Box, size: int = INPUT_SIZE) -> np.ndarray:
    """A pixel counts as defective if any defect falls inside it, so tiny defects survive."""
    resized = mask.crop(box).convert("F").resize((size, size), Image.Resampling.BOX)
    return np.asarray(resized) > 0
