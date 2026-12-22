"""The baseline and the Anomalib models behind one small interface.

Every model learns from normal photos only, then returns one anomaly map and one score per photo.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from anomalib.models.image.padim.torch_model import PadimModel
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from scipy import ndimage

from inspector.config import SEED

BACKBONE = "resnet18.tv_in1k"  # torchvision's ImageNet weights, as benchmarked in Stage 0
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BATCH = 16


class Inspector(Protocol):
    def fit(self, images: np.ndarray) -> None: ...
    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
    def data_bytes(self) -> int: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...


def batches(images: np.ndarray, size: int = BATCH) -> Iterator[torch.Tensor]:
    """uint8 photos (N, H, W, 3) to normalised float batches (B, 3, H, W)."""
    for start in range(0, len(images), size):
        chunk = torch.from_numpy(images[start : start + size].copy()).permute(0, 3, 1, 2)
        yield (chunk.float() / 255 - MEAN) / STD


class MeanImage:
    """Baseline: how far is each pixel from the average normal photo?"""

    def __init__(self) -> None:
        self.mean = np.empty(0, dtype=np.float32)

    def fit(self, images: np.ndarray) -> None:
        self.mean = images.mean(axis=0, dtype=np.float64).astype(np.float32)

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        maps = np.stack(
            [
                ndimage.gaussian_filter(np.abs(image - self.mean).mean(axis=2) / 255, sigma=4)
                for image in images.astype(np.float32)
            ]
        ).astype(np.float32)
        return maps, maps.max(axis=(1, 2))

    def data_bytes(self) -> int:
        return int(self.mean.size)  # could be stored as one uint8 image

    def save(self, path: Path) -> None:
        torch.save({"mean": torch.from_numpy(self.mean)}, path)

    def load(self, path: Path) -> None:
        self.mean = torch.load(path, weights_only=True)["mean"].numpy()


class _Anomalib:
    model: Any  # Anomalib's torch modules are untyped

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        maps, scores = [], []
        with torch.no_grad():
            for batch in batches(images):
                output = self.model(batch)
                maps.append(output.anomaly_map[:, 0].numpy())
                scores.append(output.pred_score.reshape(-1).numpy())
        return np.concatenate(maps), np.concatenate(scores)

    def _collect(self, images: np.ndarray) -> None:
        self.model.train()
        with torch.no_grad():
            for batch in batches(images):
                self.model(batch)

    def save(self, path: Path) -> None:
        torch.save(self.model.state_dict(), path)

    def load(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path, weights_only=True))


class Padim(_Anomalib):
    def __init__(self, layers: list[str], n_features: int) -> None:
        torch.manual_seed(SEED)  # fixes which features are kept
        self.model = PadimModel(backbone=BACKBONE, layers=layers, n_features=n_features)

    def fit(self, images: np.ndarray) -> None:
        self._collect(images)
        self.model.fit()

    def data_bytes(self) -> int:
        gaussian = self.model.gaussian
        return 4 * (gaussian.mean.numel() + gaussian.inv_covariance.numel())


class PatchCore(_Anomalib):
    def __init__(self, coreset_ratio: float) -> None:
        self.ratio = coreset_ratio
        # num_neighbors=1: the score is simply the largest patch distance, easy to repeat in ONNX.
        self.model = PatchcoreModel(layers=["layer2", "layer3"], backbone=BACKBONE, num_neighbors=1)

    def fit(self, images: np.ndarray) -> None:
        torch.manual_seed(SEED)  # fixes the coreset's starting point and projection
        np.random.seed(SEED)
        self._collect(images)
        self.model.subsample_embedding(self.ratio)

    def data_bytes(self) -> int:
        return 4 * self.model.memory_bank.numel()


MODELS = ("baseline", "padim-small", "patchcore-1pct", "padim-full")


def create(name: str) -> Inspector:
    if name == "baseline":
        return MeanImage()
    if name == "padim-small":
        return Padim(["layer2", "layer3"], 50)
    if name == "padim-full":
        return Padim(["layer1", "layer2", "layer3"], 100)
    if name == "patchcore-1pct":
        return PatchCore(0.01)
    raise ValueError(f"unknown model: {name}")
