from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

APP_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_app_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return APP_ROOT / candidate


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    config_path = Path(path) if path else Path(__file__).resolve().with_name("config.yaml")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config["model_path"] = str(resolve_app_path(config.get("model_path", "")))
    config.setdefault("img_size", 256)
    config.setdefault("threshold", 0.51)
    config.setdefault("min_polyp_area_ratio", 0.002)
    config.setdefault("overlay_alpha", 0.45)
    config.setdefault("encoder_name", "auto")
    config.setdefault("arduino_serial_enabled", True)
    config.setdefault("arduino_serial_port", "COM4")
    config.setdefault("serial_baudrate", 115200)
    config.setdefault("serial_timeout", 0.1)
    config.setdefault("gesture_debounce_ms", 500)
    config.setdefault("app_title", "Gesture-Controlled Polyp Detection")
    config.setdefault("default_dataset_image_dirs", ["sample_images/demo_images"])
    config.setdefault("default_dataset_mask_dirs", [])
    return config


def list_image_files(folder: str | Path) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_metrics_text() -> str:
    report_dir = APP_ROOT / "assets" / "reports"
    lines: list[str] = []

    final_report = report_dir / "final_metrics_report.json"
    if final_report.exists():
        try:
            report = read_json(final_report)
            lines.append("Saved Evaluation Metrics")
            for key in ("model_name", "best_threshold", "best_threshold_val", "weighted_test_dice"):
                if key in report:
                    lines.append(f"{key}: {report[key]}")
            for section in ("summary", "weighted_average", "overall"):
                value = report.get(section)
                if isinstance(value, dict):
                    lines.append("")
                    lines.append(section.replace("_", " ").title())
                    for metric_key, metric_value in value.items():
                        if isinstance(metric_value, (int, float, str)):
                            lines.append(f"{metric_key}: {metric_value}")
        except Exception as exc:
            lines.append(f"Could not read final metrics report: {exc}")

    summary_csv = report_dir / "evaluation_summary.csv"
    if summary_csv.exists():
        try:
            lines.append("")
            lines.append("Evaluation Summary CSV")
            with summary_csv.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    dataset = row.get("dataset") or row.get("Dataset") or "dataset"
                    pieces = [dataset]
                    for key in ("dice", "iou", "precision", "recall", "mae"):
                        if key in row:
                            pieces.append(f"{key}={row[key]}")
                    lines.append(" | ".join(pieces))
        except Exception as exc:
            lines.append(f"Could not read evaluation summary: {exc}")

    complexity = report_dir / "complexity_latency_report.json"
    if complexity.exists():
        try:
            data = read_json(complexity)
            lines.append("")
            lines.append("Complexity And Latency")
            for key, value in data.items():
                if isinstance(value, (int, float, str)):
                    lines.append(f"{key}: {value}")
        except Exception as exc:
            lines.append(f"Could not read latency report: {exc}")

    gradcam = report_dir / "gradcam_consistency_report.json"
    if gradcam.exists():
        try:
            data = read_json(gradcam)
            lines.append("")
            lines.append("Saved Grad-CAM Consistency")
            for key, value in data.items():
                if isinstance(value, (int, float, str)):
                    lines.append(f"{key}: {value}")
        except Exception as exc:
            lines.append(f"Could not read Grad-CAM report: {exc}")

    if not lines:
        lines.append("No saved evaluation reports were found.")
    lines.append("")
    lines.append("Live uploaded images do not have ground-truth masks, so Dice and IoU are not calculated during detection.")
    return "\n".join(lines)


def available_plot_paths() -> list[Path]:
    plot_dir = APP_ROOT / "assets" / "plots"
    if not plot_dir.exists():
        return []
    preferred = [
        "summary_dice_bar.png",
        "summary_iou_bar.png",
        "summary_precision_bar.png",
        "summary_recall_bar.png",
        "dice_curve.png",
        "iou_curve.png",
        "loss_curve.png",
        "uncertainty_vs_dice_scatter.png",
        "summary_uncertainty_mean_bar.png",
        "summary_boundary_unc_mean_bar.png",
    ]
    paths = [plot_dir / name for name in preferred if (plot_dir / name).exists()]
    sample_dir = plot_dir / "sample_results"
    paths.extend(sorted(sample_dir.glob("*.png"))[:6])
    return paths
