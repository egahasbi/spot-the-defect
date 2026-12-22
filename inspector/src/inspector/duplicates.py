"""Find photos that look almost the same, to check that none cross two splits."""

import numpy as np
from PIL import Image

THUMB = 96


def thumbnail(image: Image.Image) -> np.ndarray:
    """Grey, contrast-normalised thumbnail of a photo already cut to the product."""
    small = image.convert("L").resize((THUMB, THUMB), Image.Resampling.BOX)
    values = np.asarray(small, dtype=np.float32).ravel()
    return (values - values.mean()) / max(float(values.std()), 1e-6)


def closest_pairs(thumbnails: np.ndarray, count: int) -> list[tuple[int, int, float]]:
    """The most similar pairs by correlation (1.0 means identical)."""
    similarity = thumbnails @ thumbnails.T / thumbnails.shape[1]
    upper = np.triu_indices(len(thumbnails), k=1)
    values = similarity[upper]
    best = np.argsort(values)[::-1][:count]
    return [(int(upper[0][i]), int(upper[1][i]), float(values[i])) for i in best]
