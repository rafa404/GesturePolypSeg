from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn


IMPORTANT_PREFIXES = (
    "encoder",
    "rfb1",
    "rfb2",
    "rfb3",
    "agg",
    "low",
    "refine",
    "cbam",
    "head_main",
    "head_aux1",
    "head_aux2",
    "head_bnd",
)
PROFILE_SUFFIXES = (".total_ops", ".total_params")
PROFILE_KEYS = {"total_ops", "total_params"}


def _tensor_from_value(value: Any) -> torch.Tensor:
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    return torch.as_tensor(value)


def _normalize_key(key: str) -> str:
    normalized = key.replace("/", ".") if "/" in key else key
    if normalized.startswith("module."):
        normalized = normalized[len("module.") :]
    return normalized


def _is_profile_key(key: str) -> bool:
    return key in PROFILE_KEYS or key.endswith(PROFILE_SUFFIXES)


def _extract_state_dict_from_torch(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        for candidate in ("state_dict", "model_state_dict", "model", "net"):
            value = obj.get(candidate)
            if isinstance(value, dict):
                return value
        if obj and all(isinstance(key, str) for key in obj.keys()):
            return obj
    raise ValueError("Could not find a PyTorch state_dict in the checkpoint.")


def read_h5_state_dict(path: str | Path) -> tuple[OrderedDict[str, torch.Tensor], dict[str, Any]]:
    h5_path = Path(path)
    state: OrderedDict[str, torch.Tensor] = OrderedDict()
    metadata: dict[str, Any] = {}

    with h5py.File(h5_path, "r") as h5:
        if "meta_json" in h5.attrs:
            try:
                metadata = json.loads(h5.attrs["meta_json"])
            except Exception:
                metadata = {"meta_json": str(h5.attrs["meta_json"])}
        if "model_class" in h5.attrs:
            metadata["model_class"] = str(h5.attrs["model_class"])

        if "state_dict" not in h5:
            raise ValueError(
                "The H5 file does not contain a 'state_dict' group. "
                "This app expects a PyTorch state_dict stored inside HDF5, not a Keras model."
            )
        grp = h5["state_dict"]

        def collect(name: str, obj: h5py.Dataset) -> None:
            if isinstance(obj, h5py.Dataset):
                state[_normalize_key(name)] = _tensor_from_value(obj[()])

        grp.visititems(collect)

    if not state:
        raise ValueError(f"No tensors were found under 'state_dict' in {h5_path}")
    return state, metadata


def read_torch_state_dict(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[OrderedDict[str, torch.Tensor], dict[str, Any]]:
    raw = torch.load(Path(path), map_location=map_location)
    raw_state = _extract_state_dict_from_torch(raw)
    state: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in raw_state.items():
        if torch.is_tensor(value):
            state[_normalize_key(key)] = value.detach().cpu()
        elif isinstance(value, np.ndarray):
            state[_normalize_key(key)] = torch.from_numpy(value)
    if not state:
        raise ValueError(f"No tensors were found in checkpoint: {path}")
    return state, {}


def read_model_state(path: str | Path) -> tuple[OrderedDict[str, torch.Tensor], dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model file not found: {checkpoint_path}")
    suffix = checkpoint_path.suffix.lower()
    if suffix == ".h5":
        return read_h5_state_dict(checkpoint_path)
    if suffix in {".pth", ".pt"}:
        return read_torch_state_dict(checkpoint_path)
    raise ValueError(f"Unsupported model file type: {checkpoint_path.suffix}")


def _shape_mismatches(
    model_state: dict[str, torch.Tensor],
    checkpoint_state: dict[str, torch.Tensor],
) -> list[str]:
    mismatches: list[str] = []
    for key, tensor in checkpoint_state.items():
        expected = model_state.get(key)
        if expected is not None and tuple(expected.shape) != tuple(tensor.shape):
            mismatches.append(f"{key}: checkpoint {tuple(tensor.shape)} vs model {tuple(expected.shape)}")
    return mismatches


def _important_missing(missing_keys: list[str]) -> list[str]:
    return [
        key
        for key in missing_keys
        if any(key == prefix or key.startswith(prefix + ".") for prefix in IMPORTANT_PREFIXES)
    ]


def _prepare_state_for_model(
    state: OrderedDict[str, torch.Tensor],
    model: nn.Module,
) -> tuple[OrderedDict[str, torch.Tensor], list[str]]:
    model_keys = set(model.state_dict().keys())
    filtered: OrderedDict[str, torch.Tensor] = OrderedDict()
    ignored_profile_keys: list[str] = []
    for key, tensor in state.items():
        if key not in model_keys and _is_profile_key(key):
            ignored_profile_keys.append(key)
            continue
        filtered[key] = tensor
    return filtered, ignored_profile_keys


def _state_key_report(
    model: nn.Module,
    filtered_state: OrderedDict[str, torch.Tensor],
    ignored_profile_keys: list[str],
) -> dict[str, Any]:
    model_keys = set(model.state_dict().keys())
    state_keys = set(filtered_state.keys())
    missing = sorted(model_keys - state_keys)
    unexpected = sorted(state_keys - model_keys)
    return {
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "ignored_profile_keys": ignored_profile_keys,
        "shape_mismatches": _shape_mismatches(model.state_dict(), filtered_state),
    }


def load_state_dict_checked(
    model: nn.Module,
    state: OrderedDict[str, torch.Tensor],
    strict: bool = True,
) -> dict[str, Any]:
    filtered_state, ignored_profile_keys = _prepare_state_for_model(state, model)
    report = _state_key_report(model, filtered_state, ignored_profile_keys)

    if ignored_profile_keys:
        print(
            "Ignoring non-weight profiling buffers not present in this timm build: "
            f"{len(ignored_profile_keys)} keys"
        )

    print(f"Missing keys ({len(report['missing_keys'])}): {report['missing_keys']}")
    print(f"Unexpected keys ({len(report['unexpected_keys'])}): {report['unexpected_keys']}")
    if ignored_profile_keys:
        print(f"Ignored profiling keys ({len(ignored_profile_keys)}): {ignored_profile_keys[:20]}")

    mismatches = report["shape_mismatches"]
    if mismatches:
        preview = "\n".join(mismatches[:30])
        raise RuntimeError(f"Checkpoint tensor shape mismatches:\n{preview}")

    important = _important_missing(report["missing_keys"])
    if important:
        raise RuntimeError(
            "Important model layers are missing from the checkpoint: "
            + ", ".join(important[:30])
        )

    if strict:
        model.load_state_dict(filtered_state, strict=True)
        return report

    result = model.load_state_dict(filtered_state, strict=False)
    report["missing_keys"] = list(result.missing_keys)
    report["unexpected_keys"] = list(result.unexpected_keys)
    print(f"Strict=False missing keys ({len(result.missing_keys)}): {list(result.missing_keys)}")
    print(f"Strict=False unexpected keys ({len(result.unexpected_keys)}): {list(result.unexpected_keys)}")
    important = _important_missing(report["missing_keys"])
    if important:
        raise RuntimeError(
            "Important model layers are missing from the checkpoint: "
            + ", ".join(important[:30])
        )
    return report


def load_model_file(
    path: str | Path,
    model: nn.Module,
    device: torch.device | str,
    strict: bool = True,
) -> nn.Module:
    state, _metadata = read_model_state(path)
    try:
        load_state_dict_checked(model, state, strict=strict)
    except RuntimeError as exc:
        raise RuntimeError(
            "Failed to load the PyTorch checkpoint. Confirm model_def.py matches "
            "SwinV2EDLBoundarySeg. This loader does not use Keras/TensorFlow."
        ) from exc

    model.to(device)
    model.eval()
    return model


def load_model_h5(path: str | Path, model: nn.Module, device: torch.device | str, strict: bool = True) -> nn.Module:
    if Path(path).suffix.lower() != ".h5":
        raise ValueError("load_model_h5 only accepts .h5 files. Use load_model_file for .pt/.pth/.h5.")
    return load_model_file(path, model, device, strict=strict)
