"""Image-level and localisation metrics with 95% confidence intervals."""

import math

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

AUPRO_MAX_FPR = 0.3
BOOTSTRAPS = 500
BINS = 4000


def threshold_for_false_alarms(normal_scores: np.ndarray, rate: float) -> float:
    """Lowest observed score such that at most `rate` of these normal scores lie above it."""
    ordered = np.sort(normal_scores)
    allowed = math.floor(rate * len(ordered))
    return float(ordered[len(ordered) - 1 - allowed])


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    share = successes / total
    spread = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    denominator = 1 + z**2 / total
    centre = share + z**2 / (2 * total)
    return (
        max(0.0, (centre - spread) / denominator),
        min(1.0, (centre + spread) / denominator),
    )


def _resamples(defective: np.ndarray, seed: int) -> list[np.ndarray]:
    """Bootstrap image indices, keeping the number of good and defective photos fixed."""
    rng = np.random.default_rng(seed)
    good, bad = np.flatnonzero(~defective), np.flatnonzero(defective)
    return [
        np.concatenate([rng.choice(good, len(good)), rng.choice(bad, len(bad))])
        for _ in range(BOOTSTRAPS)
    ]


def auroc(scores: np.ndarray, defective: np.ndarray, seed: int = 0) -> tuple[float, list[float]]:
    values = [roc_auc_score(defective[i], scores[i]) for i in _resamples(defective, seed)]
    interval = np.percentile(values, [2.5, 97.5])
    return float(roc_auc_score(defective, scores)), [float(v) for v in interval]


def aupro(maps: np.ndarray, masks: np.ndarray, seed: int = 0) -> tuple[float, list[float]]:
    """Area under the per-region overlap curve up to a 30% pixel false-positive rate.

    Every connected defect region counts equally, however small. Scores are put into
    bins (dense in the upper tail) so that bootstrapping whole photos stays fast.
    """
    background = maps[~masks]
    edges = np.unique(
        np.concatenate(
            [
                np.quantile(background, 1 - np.linspace(0, 0.5, BINS)),
                np.linspace(float(maps.min()), float(maps.max()), BINS),
            ]
        )
    )
    defective = masks.any(axis=(1, 2))
    false_counts = np.zeros((len(maps), len(edges) + 1))
    overlaps = np.zeros((len(maps), len(edges) + 1))  # summed region overlap per photo
    regions = np.zeros(len(maps))
    pixels = np.zeros(len(maps))
    for index, (score_map, mask) in enumerate(zip(maps, masks, strict=True)):
        bins = np.searchsorted(edges, score_map, side="left")
        false_counts[index] = np.bincount(bins[~mask], minlength=len(edges) + 1)
        pixels[index] = (~mask).sum()
        labels, count = ndimage.label(mask)
        regions[index] = count
        for region in range(1, count + 1):
            inside = bins[labels == region]
            overlaps[index] += np.bincount(inside, minlength=len(edges) + 1) / len(inside)

    def area(chosen: np.ndarray) -> float:
        weights = np.bincount(chosen, minlength=len(maps)).astype(float)
        # Cumulate from the highest score down: share above each threshold.
        fpr = np.cumsum((weights @ false_counts)[::-1]) / (weights @ pixels)
        pro = np.cumsum((weights @ overlaps)[::-1]) / (weights @ regions)
        fpr, pro = np.concatenate([[0.0], fpr]), np.concatenate([[0.0], pro])
        keep = fpr <= AUPRO_MAX_FPR
        x = np.append(fpr[keep], AUPRO_MAX_FPR)
        y = np.append(pro[keep], np.interp(AUPRO_MAX_FPR, fpr, pro))
        return float(np.trapezoid(y, x) / AUPRO_MAX_FPR)

    values = [area(i) for i in _resamples(defective, seed)]
    interval = np.percentile(values, [2.5, 97.5])
    return area(np.arange(len(maps))), [float(v) for v in interval]
