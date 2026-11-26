import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from src.explainability.grad_cam import SpatioTemporalGradCAM, overlay_heatmap_on_frame
from src.uncertainty.mc_dropout import predict_with_uncertainty


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denormalize_frame(tensor_chw: torch.Tensor) -> np.ndarray:
    img = tensor_chw.detach().cpu().permute(1, 2, 0).numpy()
    img = (img * IMAGENET_STD) + IMAGENET_MEAN
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def generate_explanation(
    model,
    rgb_clip: torch.Tensor,
    motion_clip: torch.Tensor,
    save_path: str = "outputs/explanations/sample_explanation.png",
    mc_samples: int = 10,
    anomaly_threshold: float = 0.5,
    max_uncertainty: float = 0.15,
):
    """
    Objective 4 + Objective 5:
    Produces visual Grad-CAM overlays, temporal importance curve, and
    uncertainty-aware textual reasoning for a CCTV clip.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 1. Uncertainty-aware prediction (Objective 5)
    unc_out = predict_with_uncertainty(
        model,
        rgb_clip,
        motion_clip,
        mc_samples=mc_samples,
        anomaly_threshold=anomaly_threshold,
        max_uncertainty=max_uncertainty,
    )
    score = float(unc_out["anomaly_score"][0].item())
    uncertainty = float(unc_out["uncertainty"][0].item())
    is_anomaly = bool(unc_out["is_anomaly"][0].item())
    needs_review = bool(unc_out["needs_review"][0].item())

    # 2. Spatio-Temporal Grad-CAM (Objective 4)
    cam_engine = SpatioTemporalGradCAM(model)
    cam_out = cam_engine.generate(rgb_clip, motion_clip)

    temp_w = cam_out["temp_weights"][0, :, 0].cpu().numpy()  # [T]
    peak_idx = int(np.argmax(temp_w))

    # 3. Extract peak frame and overlays
    peak_frame = denormalize_frame(rgb_clip[0, peak_idx])
    rgb_overlay = overlay_heatmap_on_frame(peak_frame, cam_out["rgb_cam"][peak_idx])
    mot_overlay = overlay_heatmap_on_frame(peak_frame, cam_out["motion_cam"][peak_idx])

    # 4. Build human-readable security reasoning
    if is_anomaly:
        decision = "CONFIRMED ANOMALY ALERT"
    elif needs_review:
        decision = "LOW-CONFIDENCE FLAG (OPERATOR REVIEW)"
    else:
        decision = "NORMAL ACTIVITY"

    rgb_energy = float(cam_out["rgb_cam"][peak_idx].mean())
    mot_energy = float(cam_out["motion_cam"][peak_idx].mean())
    dominant_cue = "sudden motion / rapid movement" if mot_energy >= rgb_energy else "visual appearance / scene context"

    reasoning_text = (
        f"Decision: {decision} | Anomaly Score: {score:.2f} | Uncertainty (std): {uncertainty:.3f}\n"
        f"Reasoning: Peak behavioural shift detected at frame {peak_idx + 1}/{len(temp_w)} "
        f"(temporal weight: {temp_w[peak_idx]:.2f}), primarily driven by {dominant_cue}."
    )

    # 5. Save visual explanation panel
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(peak_frame)
    axes[0].set_title(f"Peak Frame (#{peak_idx + 1})")
    axes[0].axis("off")

    axes[1].imshow(rgb_overlay)
    axes[1].set_title("RGB Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(mot_overlay)
    axes[2].set_title("Motion Grad-CAM")
    axes[2].axis("off")

    axes[3].plot(range(1, len(temp_w) + 1), temp_w, marker="o", color="crimson")
    axes[3].axvline(peak_idx + 1, color="gray", linestyle="--")
    axes[3].set_title("Temporal Importance")
    axes[3].set_xlabel("Frame")
    axes[3].set_ylabel("Weight")

    fig.suptitle(reasoning_text, fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    return {
        "decision": decision,
        "score": score,
        "uncertainty": uncertainty,
        "peak_frame": peak_idx,
        "reasoning": reasoning_text,
        "saved_path": save_path,
    }