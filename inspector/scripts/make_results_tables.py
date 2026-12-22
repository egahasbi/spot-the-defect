"""Write the measured tables into docs/RESULTS.md from the JSON files in docs/stage0 and stage1.

Each table replaces the text between <!-- name:start --> and <!-- name:end -->.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "RESULTS.md"
STAGE0 = ROOT / "docs" / "stage0"
STAGE1 = ROOT / "docs" / "stage1"
CROPS = ROOT / "inspector" / "crops.json"
MB = 1_000_000
BUDGET_MB = 30
BUDGET_MS = 1000


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def defect_table() -> str:
    data = json.loads((STAGE0 / "dataset.json").read_text(encoding="utf-8"))
    rows = [
        [
            name,
            str(s["normal"]),
            str(s["anomaly"]),
            f"{s['median_diameter_phone_px']:.1f}",
            f"{s['tiny_share_phone']:.0%}",
            f"{s['median_diameter_model_px']:.1f}",
            f"{s['tiny_share_model']:.0%}",
        ]
        for name, s in data["categories"].items()
    ]
    tiny = data["tiny_below_px"]
    return table(
        [
            "Category",
            "Good",
            "Defective",
            f"Median defect size, {data['phone_width_px']} px wide (px)",
            f"Under {tiny} px on phone",
            f"Median defect size, {data['model_size_px']} px input (px)",
            f"Under {tiny} px in model",
        ],
        rows,
    )


def load_runs() -> dict[str, dict]:
    return {
        path.stem.removeprefix("bench-"): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(STAGE0.glob("bench-*.json"))
    }


def runtime_bytes(report: dict) -> tuple[int, int]:
    return (
        sum(f["bytes"] for f in report["runtime"]),
        sum(f["gzipBytes"] for f in report["runtime"]),
    )


def speed_table(runs: dict[str, dict]) -> str:
    first = next(iter(runs.values()))
    runtime_raw, runtime_gzip = runtime_bytes(first)
    rows = []
    for name, model in first["models"].items():
        medians = [run["models"][name]["runMsMedian"] for run in runs.values()]
        p95s = [run["models"][name]["runMsP95"] for run in runs.values()]
        creates = [run["models"][name]["createMsMedian"] for run in runs.values()]
        # GitHub Pages gzips .wasm and .js; do not assume it does the same for .onnx.
        download = (model["bytes"] + runtime_gzip) / MB
        ok = download <= BUDGET_MB and max(p95s) <= BUDGET_MS
        rows.append(
            [
                name,
                f"{model['bytes'] / MB:.1f}",
                f"{download:.1f}",
                f"{(model['bytes'] + runtime_raw) / MB:.1f}",
                " / ".join(f"{v:.0f}" for v in creates),
                " / ".join(f"{v:.0f}" for v in medians),
                " / ".join(f"{v:.0f}" for v in p95s),
                "yes" if ok else "no",
            ]
        )
    labels = " / ".join(runs)
    return table(
        [
            "Model",
            "Model file (MB)",
            "Download on GitHub Pages (MB)",
            "All uncompressed (MB)",
            f"Session create, ms ({labels})",
            "Inference median, ms",
            "Inference p95, ms",
            "Within budget",
        ],
        rows,
    )


def environment_list(runs: dict[str, dict]) -> str:
    first = next(iter(runs.values()))
    runtime_raw, runtime_gzip = runtime_bytes(first)
    items = {**first["machine"], **first["settings"]}
    items["runtime (JS and WASM)"] = f"{runtime_raw / MB:.1f} MB, {runtime_gzip / MB:.1f} MB gzip"
    return "\n".join(f"- {key}: {value}" for key, value in items.items())


def accuracy_table(split: str) -> str:
    order = ["baseline", "padim-small", "padim-full", "patchcore-1pct"]
    results = [
        json.loads(path.read_text(encoding="utf-8")) for path in (STAGE1 / split).glob("*/*.json")
    ]
    results.sort(key=lambda r: (r["category"] != "pcb1", r["category"], order.index(r["model"])))

    def interval(r: dict, key: str) -> str:
        low, high = r[key]
        return f"{low:.2f}-{high:.2f}"

    def share(r: dict, count: str, total: str, key: str) -> str:
        return f"{r[count]}/{r[total]} ({interval(r, key)})"

    rows = [
        [
            r["category"],
            r["model"],
            f"{r['auroc']:.3f} ({interval(r, 'auroc_ci')})",
            f"{r['aupro']:.3f} ({interval(r, 'aupro_ci')})",
            share(r, "caught", "defective", "caught_ci"),
            share(r, "false_alarms", "good", "false_alarm_ci"),
            f"{r['data_bytes'] / MB:.1f}",
        ]
        for r in results
    ]
    return table(
        [
            "Category",
            "Model",
            "Image AUROC",
            "AUPRO",
            "Defects caught",
            "False alarms",
            "Model data (MB)",
        ],
        rows,
    )


def split_table() -> str:
    crops = json.loads(CROPS.read_text(encoding="utf-8"))
    rows = []
    for category, crop in crops.items():
        path = ROOT / "inspector" / "splits" / f"{category}.csv"
        lines = [line.split(",", 2) for line in path.read_text(encoding="utf-8").splitlines()[1:]]
        counts = []
        for split in ("train", "validation", "dev", "test"):
            labels = [label for _, name, label in lines if name == split]
            good = labels.count("normal")
            counts.append(f"{good} + {len(labels) - good}")
        left, top, right, bottom = crop["box"]
        rows.append(
            [
                category,
                *counts,
                f"{right - left} x {bottom - top} of {' x '.join(map(str, crop['photo_size']))}",
                f"{crop['worst_cut_share']:.1%}",
            ]
        )
    return table(
        [
            "Category",
            "Train",
            "Validation",
            "Development",
            "Test",
            "Crop (px)",
            "Most a product sticks out",
        ],
        rows,
    )


def main() -> None:
    runs = load_runs()
    sections = {
        "defects": defect_table(),
        "environment": environment_list(runs),
        "speed": speed_table(runs),
        "splits": split_table(),
        "dev": accuracy_table("dev"),
        "test": accuracy_table("test"),
    }
    text = RESULTS.read_text(encoding="utf-8")
    for name, body in sections.items():
        pattern = rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)"
        text, count = re.subn(
            pattern, lambda m, body=body: f"{m[1]}{body}\n{m[2]}", text, flags=re.DOTALL
        )
        if count != 1:
            raise SystemExit(f"RESULTS.md needs exactly one '{name}' marker pair, found {count}")
    RESULTS.write_text(text, encoding="utf-8", newline="\n")
    print(sections["speed"])


if __name__ == "__main__":
    main()
