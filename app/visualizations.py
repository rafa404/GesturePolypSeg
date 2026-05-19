from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def normalize01(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)
    min_v = float(arr[finite].min())
    max_v = float(arr[finite].max())
    if max_v - min_v < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - min_v) / (max_v - min_v), 0.0, 1.0)


def red_mask_overlay(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    image = to_uint8_rgb(image_rgb)
    mask_bool = np.asarray(mask).astype(bool)
    overlay = image.copy()
    red = np.zeros_like(image)
    red[..., 0] = 255
    overlay[mask_bool] = (
        (1.0 - alpha) * image[mask_bool].astype(np.float32)
        + alpha * red[mask_bool].astype(np.float32)
    ).astype(np.uint8)
    return overlay


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    mask_uint = (np.asarray(mask).astype(np.uint8) * 255)
    rgb = np.zeros((*mask_uint.shape, 3), dtype=np.uint8)
    rgb[..., 0] = mask_uint
    rgb[..., 1] = mask_uint
    rgb[..., 2] = mask_uint
    return rgb


def heatmap_rgb(values: np.ndarray, colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    arr = (normalize01(values) * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(arr, colormap)
    return cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)


def heatmap_overlay(image_rgb: np.ndarray, values: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    image = to_uint8_rgb(image_rgb)
    heat = heatmap_rgb(values)
    if heat.shape[:2] != image.shape[:2]:
        heat = cv2.resize(heat, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(image, 1.0 - alpha, heat, alpha, 0)


def add_title(image_rgb: np.ndarray, title: str) -> np.ndarray:
    image = to_uint8_rgb(image_rgb)
    pad = 34
    canvas = np.zeros((image.shape[0] + pad, image.shape[1], 3), dtype=np.uint8)
    canvas[:pad, :, :] = (22, 28, 34)
    canvas[pad:, :, :] = image
    cv2.putText(
        canvas,
        title,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 242, 247),
        1,
        cv2.LINE_AA,
    )
    return canvas


def all_results_grid(images: dict[str, np.ndarray], cell_size: tuple[int, int] = (360, 270)) -> np.ndarray:
    order = [
        ("Original", "Original"),
        ("Prediction Mask", "Prediction Mask"),
        ("Overlay", "Overlay"),
        ("Grad-CAM", "Grad-CAM"),
        ("EDL Uncertainty", "EDL Uncertainty"),
        ("Boundary Uncertainty", "Boundary Uncertainty"),
    ]
    cell_w, cell_h = cell_size
    cells: list[np.ndarray] = []
    for key, title in order:
        img = images.get(key)
        if img is None:
            img = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        img = to_uint8_rgb(img)
        resized = cv2.resize(img, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cells.append(add_title(resized, title))
    top = np.hstack(cells[:3])
    bottom = np.hstack(cells[3:])
    return np.vstack([top, bottom])


def save_outputs(
    output_dir: str | Path,
    image_name: str,
    images: dict[str, np.ndarray],
    metrics: dict[str, Any],
) -> list[Path]:
    target_root = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(image_name).stem or "image"
    target = target_root / f"{timestamp}_{stem}"
    target.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for view_name, image in images.items():
        safe_name = view_name.lower().replace(" ", "_").replace("-", "")
        path = target / f"{safe_name}.png"
        Image.fromarray(to_uint8_rgb(image)).save(path)
        saved.append(path)

    metrics_path = target / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    saved.append(metrics_path)
    return saved
