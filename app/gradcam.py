from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .visualizations import normalize01


class _HookStore:
    def __init__(self) -> None:
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.handles: list[torch.utils.hooks.RemovableHandle] = []

    def attach(self, layer: torch.nn.Module) -> None:
        self.handles.append(layer.register_forward_hook(self._forward_hook))
        self.handles.append(layer.register_full_backward_hook(self._backward_hook))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _forward_hook(self, _module, _inputs, output) -> None:
        self.activations = output

    def _backward_hook(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0]


def predicted_mask_guided_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    predicted_mask: torch.Tensor | None,
    target_layer: torch.nn.Module | None = None,
) -> np.ndarray:
    """Generate live Grad-CAM without any ground-truth mask.

    Target rule:
    1. Re-run inference with gradients enabled.
    2. Use foreground logits weighted by the predicted mask.
    3. Fall back to mean foreground logit when the mask is empty.
    """

    model.eval()
    layer = target_layer if target_layer is not None else model.refine[1].net[0]
    hooks = _HookStore()
    hooks.attach(layer)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            main, _aux1, _aux2, _bnd = model(input_tensor)
            foreground_logits = main[:, 1:2]
            if predicted_mask is not None:
                mask = predicted_mask.to(device=foreground_logits.device, dtype=foreground_logits.dtype)
                if mask.ndim == 3:
                    mask = mask.unsqueeze(1)
                if mask.shape[-2:] != foreground_logits.shape[-2:]:
                    mask = F.interpolate(mask, size=foreground_logits.shape[-2:], mode="nearest")
                if torch.count_nonzero(mask) > 0:
                    target = (foreground_logits * mask).sum() / mask.sum().clamp_min(1.0)
                else:
                    target = foreground_logits.mean()
            else:
                target = foreground_logits.mean()
            target.backward()

        if hooks.activations is None or hooks.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")
        weights = hooks.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * hooks.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].detach().cpu().numpy()
        return normalize01(cam_np)
    finally:
        hooks.close()
