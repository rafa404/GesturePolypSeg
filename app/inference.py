from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from scipy import ndimage

from .gradcam import predicted_mask_guided_gradcam
from .h5_loader import load_state_dict_checked, read_model_state
from .model_def import build_model, infer_encoder_name_from_state_dict
from .visualizations import all_results_grid, heatmap_overlay, mask_to_rgb, red_mask_overlay


NORMALIZE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORMALIZE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class InferenceResult:
    image_path: Path
    prediction_text: str
    detected: bool
    model_loaded: bool
    encoder_name: str
    threshold: float
    post_processing_enabled: bool
    raw_predicted_pixels: int
    final_predicted_pixels: int
    mask_area_ratio: float
    inference_time_ms: float
    model_status: str
    warning: str | None
    debug_text: str
    debug_info: dict[str, Any]
    images: dict[str, np.ndarray]
    metrics: dict[str, Any]


class ImageValidationError(Exception):
    pass


class PolypInferenceEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.img_size = int(config.get("img_size", 256))
        self.threshold = float(config.get("threshold", 0.51))
        self.min_polyp_area_ratio = float(config.get("min_polyp_area_ratio", 0.002))
        self.overlay_alpha = float(config.get("overlay_alpha", 0.45))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = Path(config["model_path"])
        state, metadata = read_model_state(self.model_path)
        requested_encoder = str(config.get("encoder_name", "swinv2_base_window16_256"))
        meta_encoder = (
            metadata.get("config", {}).get("encoder_name")
            if isinstance(metadata.get("config"), dict)
            else None
        )
        fallback_encoder = meta_encoder or requested_encoder
        inferred_encoder = infer_encoder_name_from_state_dict(state, fallback=fallback_encoder)
        self.requested_encoder_name = requested_encoder
        self.checkpoint_encoder_name = inferred_encoder
        self.encoder_warning = ""
        if requested_encoder.lower() == "auto":
            self.encoder_name = inferred_encoder
        elif inferred_encoder != requested_encoder:
            self.encoder_name = inferred_encoder
            self.encoder_warning = (
                f"Requested {requested_encoder}, but HDF5 metadata/RFB tensor shapes prove "
                f"{inferred_encoder}. Using checkpoint architecture."
            )
            print(self.encoder_warning)
        else:
            self.encoder_name = requested_encoder

        self.model = build_model(
            encoder_name=self.encoder_name,
            img_size=self.img_size,
            mid_ch=64,
            dropout_p=0.20,
        )
        try:
            self.load_report = load_state_dict_checked(self.model, state, strict=True)
        except RuntimeError as exc:
            print("Strict=True model loading failed. Retrying strict=False for debug information only.")
            try:
                load_state_dict_checked(self.model, state, strict=False)
            except Exception as debug_exc:
                print(f"Strict=False debug load also failed: {debug_exc}")
            raise exc
        self.model.to(self.device)
        self.model.eval()
        suffix = f" ({self.encoder_warning})" if self.encoder_warning else ""
        self.model_status = f"Loaded {self.encoder_name} on {self.device.type.upper()}{suffix}"
        self.model_loaded = True

    def validate_and_open_image(self, image_path: str | Path) -> Image.Image:
        path = Path(image_path)
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                if width < 128 or height < 128:
                    raise ImageValidationError("Please upload a valid colonoscopy/endoscopy image.")
                if image.mode in {"1", "L", "I", "I;16", "F"}:
                    raise ImageValidationError("Please upload a valid colonoscopy/endoscopy image.")
                if image.mode not in {"RGB", "RGBA", "CMYK", "YCbCr", "P"}:
                    raise ImageValidationError("Please upload a valid colonoscopy/endoscopy image.")
                return image.convert("RGB")
        except ImageValidationError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError("Invalid image file.") from exc

    def preprocess(self, pil_image: Image.Image) -> torch.Tensor:
        resized = pil_image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - NORMALIZE_MEAN) / NORMALIZE_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float()
        return tensor.to(self.device)

    def predict(
        self,
        image_path: str | Path,
        threshold: float | None = None,
        postprocess_enabled: bool = True,
    ) -> InferenceResult:
        if not getattr(self, "model_loaded", False):
            raise RuntimeError("MODEL NOT LOADED - DETECTION CANNOT RUN")

        threshold_value = float(self.threshold if threshold is None else threshold)
        pil_image = self.validate_and_open_image(image_path)
        original = np.asarray(pil_image, dtype=np.uint8)
        input_tensor = self.preprocess(pil_image)

        start = time.perf_counter()
        with torch.no_grad():
            main, _aux1, _aux2, bnd = self.model(input_tensor)
            alpha_model = F.softplus(main) + 1.0
            probs_model = alpha_model / alpha_model.sum(dim=1, keepdim=True)
            fg_model = probs_model[:, 1:2]
            pred_mask_for_cam = (fg_model > threshold_value).float()

            main_up = F.interpolate(main, size=original.shape[:2], mode="bilinear", align_corners=False)
            bnd_up = F.interpolate(bnd, size=original.shape[:2], mode="bilinear", align_corners=False)
            alpha = F.softplus(main_up) + 1.0
            probs = alpha / alpha.sum(dim=1, keepdim=True)
            foreground_prob = probs[:, 1:2]
            vacuity = 2.0 / alpha.sum(dim=1, keepdim=True)
            boundary_uncertainty = torch.sigmoid(bnd_up)
        inference_time_ms = (time.perf_counter() - start) * 1000.0

        probability = foreground_prob[0, 0].detach().cpu().numpy()
        vacuity_map = vacuity[0, 0].detach().cpu().numpy()
        boundary_map = boundary_uncertainty[0, 0].detach().cpu().numpy()
        raw_mask = probability > threshold_value
        raw_predicted_pixels = int(raw_mask.sum())
        if postprocess_enabled:
            mask = self.postprocess_mask(raw_mask)
        else:
            mask = raw_mask.astype(bool)
        final_predicted_pixels = int(mask.sum())
        mask_area_ratio = float(mask.mean())
        detected = final_predicted_pixels > 0

        if raw_predicted_pixels == 0:
            prediction_text = (
                f"No mask at threshold {threshold_value:.2f}. "
                "Try lower threshold or check model loading."
            )
        elif postprocess_enabled and final_predicted_pixels == 0:
            prediction_text = (
                "Raw mask detected, but post-processing removed it. "
                "Try disabling post-processing."
            )
        else:
            prediction_text = "POLYP DETECTED"

        warning = self._input_warning(original, probability, vacuity_map)
        overlay = red_mask_overlay(original, mask, alpha=self.overlay_alpha)
        edl_img = heatmap_overlay(original, vacuity_map, alpha=0.48)
        bnd_img = heatmap_overlay(original, boundary_map, alpha=0.48)

        gradcam_status = "generated"
        try:
            cam = predicted_mask_guided_gradcam(self.model, input_tensor, pred_mask_for_cam)
            cam_up = cv2.resize(cam, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)
            gradcam_img = heatmap_overlay(original, cam_up, alpha=0.46)
        except Exception as exc:
            gradcam_status = f"fallback foreground probability heatmap: {exc}"
            gradcam_img = heatmap_overlay(original, probability, alpha=0.46)

        images = {
            "Original": original,
            "Prediction Mask": mask_to_rgb(mask),
            "Overlay": overlay,
            "Grad-CAM": gradcam_img,
            "EDL Uncertainty": edl_img,
            "Boundary Uncertainty": bnd_img,
        }
        images["All Results"] = all_results_grid(images)

        metrics = {
            "image": str(image_path),
            "prediction": prediction_text,
            "detected": detected,
            "threshold": threshold_value,
            "min_polyp_area_ratio": self.min_polyp_area_ratio,
            "mask_area_ratio": mask_area_ratio,
            "inference_time_ms": inference_time_ms,
            "probability_min": float(np.min(probability)),
            "probability_max": float(np.max(probability)),
            "probability_mean": float(np.mean(probability)),
            "uncertainty_min": float(np.min(vacuity_map)),
            "uncertainty_max": float(np.max(vacuity_map)),
            "uncertainty_mean": float(np.mean(vacuity_map)),
            "boundary_uncertainty_min": float(np.min(boundary_map)),
            "boundary_uncertainty_max": float(np.max(boundary_map)),
            "boundary_uncertainty_mean": float(np.mean(boundary_map)),
            "raw_predicted_pixel_count": raw_predicted_pixels,
            "final_predicted_pixel_count": final_predicted_pixels,
            "post_processing_enabled": postprocess_enabled,
            "gradcam_status": gradcam_status,
            "warning": warning,
        }
        debug_info = {
            "model_loaded": True,
            "encoder_name": self.encoder_name,
            "requested_encoder_name": self.requested_encoder_name,
            "checkpoint_encoder_name": self.checkpoint_encoder_name,
            "device": str(self.device),
            "input_tensor_shape": list(input_tensor.shape),
            "threshold_used": threshold_value,
            "probability_min": metrics["probability_min"],
            "probability_max": metrics["probability_max"],
            "probability_mean": metrics["probability_mean"],
            "uncertainty_min": metrics["uncertainty_min"],
            "uncertainty_max": metrics["uncertainty_max"],
            "uncertainty_mean": metrics["uncertainty_mean"],
            "boundary_uncertainty_min": metrics["boundary_uncertainty_min"],
            "boundary_uncertainty_max": metrics["boundary_uncertainty_max"],
            "boundary_uncertainty_mean": metrics["boundary_uncertainty_mean"],
            "raw_predicted_pixel_count": raw_predicted_pixels,
            "final_predicted_pixel_count_after_post_processing": final_predicted_pixels,
            "mask_area_ratio": mask_area_ratio,
            "missing_keys": self.load_report.get("missing_keys", []),
            "unexpected_keys": self.load_report.get("unexpected_keys", []),
            "ignored_profile_key_count": len(self.load_report.get("ignored_profile_keys", [])),
            "encoder_warning": self.encoder_warning,
        }
        debug_text = self._format_debug(debug_info)
        print(debug_text)
        return InferenceResult(
            image_path=Path(image_path),
            prediction_text=prediction_text,
            detected=detected,
            model_loaded=True,
            encoder_name=self.encoder_name,
            threshold=threshold_value,
            post_processing_enabled=postprocess_enabled,
            raw_predicted_pixels=raw_predicted_pixels,
            final_predicted_pixels=final_predicted_pixels,
            mask_area_ratio=mask_area_ratio,
            inference_time_ms=inference_time_ms,
            model_status=self.model_status,
            warning=warning,
            debug_text=debug_text,
            debug_info=debug_info,
            images=images,
            metrics=metrics,
        )

    @staticmethod
    def postprocess_mask(mask: np.ndarray) -> np.ndarray:
        mask_bool = np.asarray(mask).astype(bool)
        if not mask_bool.any():
            return mask_bool
        filled = ndimage.binary_fill_holes(mask_bool)
        labels, count = ndimage.label(filled)
        if count <= 1:
            return filled.astype(bool)
        sizes = ndimage.sum(filled, labels, index=np.arange(1, count + 1))
        largest_label = int(np.argmax(sizes) + 1)
        return (labels == largest_label)

    @staticmethod
    def _input_warning(original: np.ndarray, probability: np.ndarray, vacuity_map: np.ndarray) -> str | None:
        rgb = original.astype(np.float32)
        color_spread = float(np.mean(np.std(rgb, axis=2)))
        image_std = float(np.std(rgb))
        max_prob = float(np.max(probability))
        mean_vacuity = float(np.mean(vacuity_map))
        if color_spread < 3.0 or image_std < 8.0:
            return (
                "Warning: This software is designed for colonoscopy/endoscopy images only. "
                "Please upload a valid colonoscopy image."
            )
        if mean_vacuity > 0.75 and max_prob < 0.60:
            return (
                "Warning: This software is designed for colonoscopy/endoscopy images only. "
                "Please upload a valid colonoscopy image."
            )
        return None

    @staticmethod
    def _format_debug(debug_info: dict[str, Any]) -> str:
        ordered_keys = [
            "model_loaded",
            "encoder_name",
            "requested_encoder_name",
            "checkpoint_encoder_name",
            "device",
            "input_tensor_shape",
            "threshold_used",
            "probability_min",
            "probability_max",
            "probability_mean",
            "uncertainty_min",
            "uncertainty_max",
            "uncertainty_mean",
            "boundary_uncertainty_min",
            "boundary_uncertainty_max",
            "boundary_uncertainty_mean",
            "raw_predicted_pixel_count",
            "final_predicted_pixel_count_after_post_processing",
            "mask_area_ratio",
            "missing_keys",
            "unexpected_keys",
            "ignored_profile_key_count",
            "encoder_warning",
        ]
        lines = ["Detection debug"]
        for key in ordered_keys:
            value = debug_info.get(key)
            if isinstance(value, float):
                lines.append(f"{key}: {value:.6f}")
            else:
                lines.append(f"{key}: {value}")
        return "\n".join(lines)
