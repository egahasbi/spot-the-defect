"""Stage 0: export models that have the size and compute cost of the real inspector.

The backbone is a pretrained ResNet-18. The "normal product" statistics (PaDiM) and
memory bank (PatchCore) are RANDOM, so these files are only valid for measuring size
and speed. They say nothing about accuracy.

Output: web/public/models/*.onnx and web/public/models/manifest.json (not committed).
"""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "public" / "models"
INPUT_SIZE = 224
TRAIN_IMAGES = 800  # assumed normal training images per category
PATCHES_PER_IMAGE = 28 * 28
SEED = 0


class Backbone(torch.nn.Module):
    """ResNet-18 up to layer3, returning the three feature maps."""

    def __init__(self) -> None:
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        first = self.layer1(self.stem(x))
        second = self.layer2(first)
        return first, second, self.layer3(second)


def to_map(distances: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    anomaly_map = F.interpolate(
        distances.reshape(1, 1, side, side), size=INPUT_SIZE, mode="bilinear", align_corners=False
    )
    return anomaly_map, distances.max().reshape(1)


class Padim(torch.nn.Module):
    """Mahalanobis distance from a per-position Gaussian of normal features."""

    def __init__(self, backbone: Backbone, side: int, dims: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.side = side
        rng = torch.Generator().manual_seed(SEED)
        self.register_buffer("index", torch.randperm(64 + 128 + 256, generator=rng)[:dims])
        root = torch.randn(side * side, dims, dims, generator=rng) / dims**0.5
        self.register_buffer("mean", torch.randn(side * side, dims, generator=rng))
        self.register_buffer("inv_cov", root @ root.transpose(1, 2) + torch.eye(dims))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = [
            F.interpolate(f, size=self.side, mode="bilinear", align_corners=False)
            for f in self.backbone(x)
        ]
        embedding = torch.cat(features, dim=1)[0].index_select(0, self.index)
        delta = embedding.flatten(1).transpose(0, 1) - self.mean
        squared = (delta.unsqueeze(1) @ self.inv_cov @ delta.unsqueeze(2)).reshape(-1)
        return to_map(squared.clamp_min(0).sqrt(), self.side)


class PatchCore(torch.nn.Module):
    """Distance from each patch to its nearest neighbour in a memory of normal patches."""

    def __init__(self, backbone: Backbone, memory_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        rng = torch.Generator().manual_seed(SEED)
        memory = torch.rand(memory_size, 128 + 256, generator=rng)
        self.register_buffer("memory", memory)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, second, third = self.backbone(x)
        second, third = (F.avg_pool2d(f, 3, 1, 1) for f in (second, third))
        third = F.interpolate(third, size=28, mode="bilinear", align_corners=False)
        patches = torch.cat([second, third], dim=1)[0].flatten(1).transpose(0, 1)
        squared = (
            patches.pow(2).sum(1, keepdim=True)
            + self.memory.pow(2).sum(1)
            - 2 * patches @ self.memory.transpose(0, 1)
        )
        return to_map(squared.min(dim=1).values.clamp_min(0).sqrt(), 28)


def store_as_fp16(source: Path, target: Path, min_elements: int = 100_000) -> None:
    """Keep large data tensors as fp16 on disk and cast them back to fp32 when run."""
    model = onnx.load(source)
    weights = {name for name, _ in Backbone().named_parameters()}
    casts = []
    for tensor in model.graph.initializer:
        is_backbone = any(tensor.name.endswith(name) for name in weights)
        if tensor.data_type != TensorProto.FLOAT or is_backbone:
            continue
        array = numpy_helper.to_array(tensor)
        if array.size < min_elements:
            continue
        name = tensor.name
        tensor.CopyFrom(numpy_helper.from_array(array.astype(np.float16), name + "_fp16"))
        casts.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT))
    if not casts:
        raise SystemExit(f"no data tensor found to convert in {source.name}")
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, target)


def run_onnx(path: Path, image: torch.Tensor) -> list[np.ndarray]:
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, {"image": image.numpy()})


def check_parity(path: Path, expected: list[np.ndarray], image: torch.Tensor, rtol: float) -> float:
    worst = 0.0
    for got, want in zip(run_onnx(path, image), expected, strict=True):
        error = float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-12))
        worst = max(worst, error)
    if not worst <= rtol:
        raise SystemExit(f"{path.name}: relative error {worst:.2e} exceeds {rtol:.0e}")
    return worst


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    backbone = Backbone().eval()
    image = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    bank = TRAIN_IMAGES * PATCHES_PER_IMAGE
    variants: dict[str, tuple[torch.nn.Module, list[str], bool]] = {
        "backbone": (backbone, ["layer1", "layer2", "layer3"], False),
        "padim-full": (Padim(backbone, 56, 100), ["map", "score"], False),
        "padim-small": (Padim(backbone, 28, 50), ["map", "score"], True),
        "patchcore-10pct": (PatchCore(backbone, bank // 10), ["map", "score"], False),
        "patchcore-1pct": (PatchCore(backbone, bank // 100), ["map", "score"], True),
    }
    manifest = []
    for name, (module, outputs, also_fp16) in variants.items():
        module.eval()
        path = OUT / f"{name}.onnx"
        torch.onnx.export(
            module,
            (image,),
            str(path),
            input_names=["image"],
            output_names=outputs,
            dynamo=True,
            external_data=False,
        )
        with torch.no_grad():
            expected = [tensor.numpy() for tensor in module(image)]
        files = [(name, path, check_parity(path, expected, image, 1e-3))]
        if also_fp16:
            half = OUT / f"{name}-fp16.onnx"
            store_as_fp16(path, half)
            files.append((f"{name}-fp16", half, check_parity(half, expected, image, 1e-2)))
        for variant, file, error in files:
            entry = {
                "name": variant,
                "file": file.name,
                "bytes": file.stat().st_size,
                "parity_relative_error": float(f"{error:.2e}"),
            }
            manifest.append(entry)
            print(entry)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
