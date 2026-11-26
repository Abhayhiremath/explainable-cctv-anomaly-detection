import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap

from data.dataloaders.dataset import UCFCrimeClipDataset
from src.models.full_framework import ExplainableAnomalyFramework

# 1. Load model and test clip (Index 24 = Verified Anomaly)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("outputs/checkpoints/best_model.pt", map_location=device, weights_only=False)
model = ExplainableAnomalyFramework(ckpt["model_cfg"]).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

ds = UCFCrimeClipDataset("data/raw", split="Test", clip_length=16)
clip_idx = 24
sample = ds[clip_idx]
rgb_base = sample["rgb"].unsqueeze(0).to(device)        # (1, T, C, H, W)
motion_base = sample["motion"].unsqueeze(0).to(device)  # (1, T, C, H, W)

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

with torch.no_grad():
    out = model(rgb_base, motion_base)
    base_prob = torch.sigmoid(out["logit"]).item()
    weights = out.get("temporal_weights", None)
    peak_idx = int(torch.argmax(weights[0]).item()) if weights is not None else 8

print(f"Clip {clip_idx} | Anomaly Score: {base_prob:.4f} | Peak Frame: {peak_idx + 1}/16")

# Convert peak frame to uint8 RGB image for LIME
peak_img = rgb_base[0, peak_idx].detach().cpu().numpy().transpose(1, 2, 0)
peak_img = np.clip((peak_img * std + mean) * 255.0, 0, 255).astype(np.uint8)

# 2. LIME Spatial Explanation on Peak Frame
def lime_predict(images):
    probs = []
    batch_size = 16
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch_imgs = images[i:i + batch_size].astype(np.float32) / 255.0
            batch_imgs = (batch_imgs - mean) / std
            batch_t = torch.from_numpy(batch_imgs).permute(0, 3, 1, 2).to(device)

            b = batch_t.shape[0]
            rgb_rep = rgb_base.repeat(b, 1, 1, 1, 1)
            mot_rep = motion_base.repeat(b, 1, 1, 1, 1)
            rgb_rep[:, peak_idx] = batch_t

            logits = model(rgb_rep, mot_rep)["logit"]
            p = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            probs.append(np.column_stack([1.0 - p, p]))
    return np.vstack(probs)

print("Running LIME on Peak Frame...")
explainer = lime_image.LimeImageExplainer()
explanation = explainer.explain_instance(
    peak_img,
    lime_predict,
    top_labels=2,
    hide_color=0,
    num_samples=100,
)
temp, mask = explanation.get_image_and_mask(
    label=1, positive_only=False, num_features=6, hide_rest=False
)
lime_vis = mark_boundaries(temp / 255.0, mask)

# 3. SHAP Temporal Frame-Level Explanation (16 Frames)
def shap_predict(masks):
    masks_t = torch.from_numpy(masks.astype(np.float32)).to(device)  # (N, 16)
    probs = []
    batch_size = 16
    with torch.no_grad():
        for i in range(0, masks_t.shape[0], batch_size):
            m = masks_t[i:i + batch_size].view(-1, 16, 1, 1, 1)
            b = m.shape[0]
            rgb_masked = rgb_base.repeat(b, 1, 1, 1, 1) * m
            mot_masked = motion_base.repeat(b, 1, 1, 1, 1) * m
            logits = model(rgb_masked, mot_masked)["logit"]
            p = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            probs.append(p)
    return np.concatenate(probs)

print("Running SHAP across 16 frames...")
shap_explainer = shap.KernelExplainer(shap_predict, np.zeros((1, 16)))
shap_values = shap_explainer.shap_values(np.ones((1, 16)), nsamples=64)[0]

# 4. Save Combined Plot for Report / PPT
os.makedirs("outputs/logs", exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].imshow(peak_img)
axes[0].set_title(f"Peak Frame (#{peak_idx + 1}/16)")
axes[0].axis("off")

axes[1].imshow(lime_vis)
axes[1].set_title("LIME Superpixel Explanation\n(Green = Anomaly, Red = Normal)")
axes[1].axis("off")

colors = ["#d62728" if v > 0 else "#1f77b4" for v in shap_values]
axes[2].bar(range(1, 17), shap_values, color=colors)
axes[2].axhline(0, color="black", linewidth=0.8)
axes[2].set_title("SHAP Temporal Frame Contributions")
axes[2].set_xlabel("Frame Number (1-16)")
axes[2].set_ylabel("SHAP Value (Impact on Anomaly Score)")
axes[2].set_xticks(range(1, 17, 2))

plt.suptitle(f"Deep XAI Analysis — Clip #{clip_idx} | Anomaly Score: {base_prob * 100:.2f}%", fontsize=13)
plt.tight_layout()
out_path = "outputs/logs/lime_shap_explanation.png"
plt.savefig(out_path, dpi=200)
plt.close()
print(f"Saved LIME + SHAP figure to: {out_path}")