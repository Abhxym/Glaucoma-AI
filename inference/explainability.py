import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


def grad_cam(model, image_tensor: torch.Tensor, target_layer, class_idx: int = 1) -> np.ndarray:
    """Returns Grad-CAM heatmap (H×W, float32 0–1)."""
    activations, gradients = [], []

    def fwd_hook(_, __, out): activations.append(out)
    def bwd_hook(_, __, grad_out): gradients.append(grad_out[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.eval()
    out = model(image_tensor)
    score = out[:, class_idx].mean()
    model.zero_grad()
    score.backward()

    h1.remove(); h2.remove()

    acts = activations[0].detach()
    grads = gradients[0].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, image_tensor.shape[2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Overlay OD (green) and OC (red) on image."""
    overlay = image.copy()
    overlay[mask == 1] = (overlay[mask == 1] * (1 - alpha) + np.array([0, 200, 0]) * alpha).astype(np.uint8)
    overlay[mask == 2] = (overlay[mask == 2] * (1 - alpha) + np.array([200, 0, 0]) * alpha).astype(np.uint8)
    return overlay


def visualize_result(image: np.ndarray, mask: np.ndarray, cam: np.ndarray,
                     vcdr: float, label: str, save_path: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image); axes[0].set_title("Original")
    axes[1].imshow(overlay_mask(image, mask)); axes[1].set_title(f"Segmentation | VCDR={vcdr:.2f}")
    axes[2].imshow(image); axes[2].imshow(cam, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Grad-CAM | {label}")
    for ax in axes: ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
