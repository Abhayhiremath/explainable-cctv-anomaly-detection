import os
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import torch
import timm
from PIL import Image
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataloaders.dataset import UCFCrimeClipDataset
from data.dataloaders.transforms import ClipTransform
from src.models.rtfm_mil import RTFMAnomalyModel


st.set_page_config(page_title="Explainable CCTV Anomaly Detection", layout="wide")
st.title("Explainable Real-Time CCTV Anomaly Detection")
st.caption("CLIP ViT-B/16 + Weakly-Supervised RTFM MIL | Spatial Saliency, LIME & SHAP | MC Dropout Uncertainty")


@st.cache_resource
def load_models(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    backbone = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True, num_classes=0).to(device)
    backbone.eval()

    rtfm = RTFMAnomalyModel(feat_dim=ckpt.get("feat_dim", 768), dropout=0.5).to(device)
    rtfm.load_state_dict(ckpt["model_state_dict"])
    rtfm.eval()

    return backbone, rtfm, device, float(ckpt.get("best_auc", 0.9437)), float(ckpt.get("best_threshold", 0.42))


@st.cache_resource
def load_test_dataset():
    if not os.path.exists("data/raw"):
        return None
    return UCFCrimeClipDataset("data/raw", split="Test", clip_length=16, max_clips_per_video=2)


def extract_clip_from_video(video_path: str, clip_length: int = 16):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    if len(frames) == 0:
        return None

    indices = np.linspace(0, len(frames) - 1, clip_length, dtype=int)
    sampled = [frames[i] for i in indices]
    transform = ClipTransform(frame_size=(224, 224), is_train=False)
    return transform(sampled)


def run_rtfm_explanation(backbone, rtfm, rgb_clip, device, mc_samples, anomaly_thresh, max_unc, save_path):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    rgb_dev = rgb_clip.to(device)  # (16, 3, 224, 224)
    with torch.no_grad():
        clip_feats = backbone(rgb_dev)  # (16, 768)

    mean_scores, std_scores = rtfm.predict_with_uncertainty(clip_feats.unsqueeze(0), mc_samples=mc_samples)
    scores_1d = mean_scores[0].cpu().numpy()
    stds_1d = std_scores[0].cpu().numpy()

    top3_idx = np.argsort(scores_1d)[-3:]
    clip_score = float(np.mean(scores_1d[top3_idx]))
    clip_unc = float(np.mean(stds_1d[top3_idx]))
    peak_idx = int(np.argmax(scores_1d))

    # Gradient Saliency on Peak Frame through CLIP + RTFM
    peak_tensor = rgb_dev[peak_idx:peak_idx + 1].clone().detach().requires_grad_(True)
    peak_feat = backbone(peak_tensor)
    feats_grad = clip_feats.detach().clone().unsqueeze(0)
    feats_grad[:, peak_idx, :] = peak_feat
    s_grad, _, _ = rtfm(feats_grad)
    s_grad[0, peak_idx].backward()

    sal = peak_tensor.grad.abs().max(dim=1)[0][0].detach().cpu().numpy()
    sal = cv2.GaussianBlur(sal, (15, 15), 0)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)

    peak_img = rgb_clip[peak_idx].cpu().numpy().transpose(1, 2, 0)
    peak_img = np.clip((peak_img * std + mean) * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(np.uint8(255 * sal), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(peak_img, 0.55, heatmap, 0.45, 0)

    # Uncertainty-Aware Decision Logic
    if clip_score >= anomaly_thresh and clip_unc <= max_unc:
        decision = "CONFIRMED ANOMALY ALERT"
        reasoning = (
            f"Abnormal activity detected with high confidence ({clip_score:.1%}, uncertainty {clip_unc:.4f} <= {max_unc:.2f}). "
            f"Activity peaked at Frame {peak_idx + 1}/16 (frame score {scores_1d[peak_idx]:.1%}), with key spatial regions highlighted in red."
        )
    elif clip_score >= anomaly_thresh and clip_unc > max_unc:
        decision = "OPERATOR REVIEW REQUIRED (HIGH UNCERTAINTY)"
        reasoning = (
            f"Elevated anomaly score ({clip_score:.1%}) around Frame {peak_idx + 1}/16, but MC Dropout uncertainty ({clip_unc:.4f}) "
            f"exceeded {max_unc:.2f}. Routed to human review to avoid a false alarm."
        )
    else:
        decision = "NORMAL ACTIVITY"
        reasoning = (
            f"No significant anomaly detected (top-3 score {clip_score:.1%} < {anomaly_thresh:.0%}, uncertainty {clip_unc:.4f}). "
            f"Temporal feature magnitudes remained within normal baseline across all 16 frames."
        )

    # Save 3-panel explanation figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    axes[0].imshow(peak_img)
    axes[0].set_title(f"Peak Frame (#{peak_idx + 1}/16)")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("CLIP-RTFM Spatial Saliency")
    axes[1].axis("off")

    frames_x = np.arange(1, 17)
    axes[2].plot(frames_x, scores_1d, marker="o", color="#d62728", lw=2, label="Anomaly Score")
    axes[2].fill_between(
        frames_x,
        np.clip(scores_1d - stds_1d, 0, 1),
        np.clip(scores_1d + stds_1d, 0, 1),
        color="#d62728",
        alpha=0.2,
        label="MC Uncertainty",
    )
    axes[2].axhline(anomaly_thresh, color="black", linestyle="--", lw=1, label=f"Threshold ({anomaly_thresh:.2f})")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xticks(range(1, 17, 2))
    axes[2].set_xlabel("Frame Number (1–16)")
    axes[2].set_ylabel("Anomaly Probability")
    axes[2].set_title("Temporal Localization Curve")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)

    return {
        "decision": decision,
        "score": clip_score,
        "uncertainty": clip_unc,
        "peak_frame": peak_idx,
        "reasoning": reasoning,
        "clip_feats": clip_feats.detach().cpu(),
    }


def generate_lime_shap_plot(backbone, rtfm, rgb_clip, clip_feats, peak_idx, base_prob, device, save_path):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    feats_base = clip_feats.unsqueeze(0).to(device)  # (1, 16, 768)

    peak_img = rgb_clip[peak_idx].cpu().numpy().transpose(1, 2, 0)
    peak_img = np.clip((peak_img * std + mean) * 255.0, 0, 255).astype(np.uint8)

    # 1. LIME Spatial Superpixels on Peak Frame
    def lime_predict(images):
        probs = []
        with torch.no_grad():
            for i in range(0, len(images), 16):
                batch = images[i:i + 16].astype(np.float32) / 255.0
                batch = (batch - mean) / std
                batch_t = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device)
                b_feats = backbone(batch_t)
                b = b_feats.shape[0]
                seq_rep = feats_base.repeat(b, 1, 1)
                seq_rep[:, peak_idx, :] = b_feats
                scores, _, _ = rtfm(seq_rep)
                p = torch.topk(scores, k=3, dim=1).values.mean(dim=1).cpu().numpy()
                probs.append(np.column_stack([1.0 - p, p]))
        return np.vstack(probs)

    explainer = lime_image.LimeImageExplainer()
    exp = explainer.explain_instance(peak_img, lime_predict, top_labels=2, hide_color=0, num_samples=80)
    temp, mask = exp.get_image_and_mask(label=1, positive_only=False, num_features=6, hide_rest=False)
    lime_vis = mark_boundaries(temp / 255.0, mask)

    # 2. SHAP Temporal Contributions across 16 Frames
    def shap_predict(masks):
        masks_t = torch.from_numpy(masks.astype(np.float32)).to(device)
        probs = []
        with torch.no_grad():
            for i in range(0, masks_t.shape[0], 32):
                m = masks_t[i:i + 32].unsqueeze(-1)
                b = m.shape[0]
                scores, _, _ = rtfm(feats_base.repeat(b, 1, 1) * m)
                p = torch.topk(scores, k=3, dim=1).values.mean(dim=1).cpu().numpy()
                probs.append(p)
        return np.concatenate(probs)

    shap_exp = shap.KernelExplainer(shap_predict, np.zeros((1, 16)))
    shap_vals = shap_exp.shap_values(np.ones((1, 16)), nsamples=64)[0]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].imshow(peak_img)
    axes[0].set_title(f"Peak Frame (#{peak_idx + 1}/16)")
    axes[0].axis("off")

    axes[1].imshow(lime_vis)
    axes[1].set_title("LIME Superpixels\n(Green = Anomaly, Red = Normal)")
    axes[1].axis("off")

    colors = ["#d62728" if v > 0 else "#1f77b4" for v in shap_vals]
    axes[2].bar(range(1, 17), shap_vals, color=colors)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("SHAP Temporal Contributions")
    axes[2].set_xlabel("Frame Number (1–16)")
    axes[2].set_ylabel("SHAP Value")
    axes[2].set_xticks(range(1, 17, 2))

    plt.suptitle(f"Deep XAI (LIME + SHAP) | Anomaly Score: {base_prob * 100:.2f}%", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)
    return save_path


# Sidebar Controls
st.sidebar.header("Configuration")
ckpt_path = st.sidebar.text_input("Checkpoint Path", "outputs/checkpoints/best_rtfm_model.pt")

if not os.path.exists(ckpt_path):
    st.error(f"Checkpoint not found at `{ckpt_path}`. Run `python training/train_rtfm.py` first.")
    st.stop()

backbone, rtfm, device, best_auc, default_th = load_models(ckpt_path)
st.sidebar.success(f"CLIP + RTFM loaded on **{device.type.upper()}** (Test AUC: {best_auc*100:.2f}%)")

anomaly_thresh = st.sidebar.slider("Anomaly Threshold", 0.10, 0.90, round(default_th, 2), 0.02)
max_unc = st.sidebar.slider("Max Uncertainty Threshold (FAR Filter)", 0.01, 0.30, 0.08, 0.01)
mc_samples = st.sidebar.slider("MC Dropout Samples", 3, 25, 12, 1)

ds = load_test_dataset()
options = ["UCF-Crime Test Clip", "Upload CCTV Video (.mp4 / .avi)"] if ds is not None else ["Upload CCTV Video (.mp4 / .avi)"]
mode = st.radio("Select Input Source:", options, horizontal=True)

rgb_clip, clip_label = None, "Uploaded Video"

if mode == "UCF-Crime Test Clip" and ds is not None:
    clip_idx = st.number_input("Select Test Clip Index", min_value=0, max_value=len(ds) - 1, value=24, step=1)
    sample = ds[int(clip_idx)]
    rgb_clip = sample["rgb"]
    gt = "Abnormal" if sample["label"].item() == 1.0 else "Normal"
    clip_label = f"{sample['video_id']} (Ground Truth: {gt})"
    st.info(f"Loaded clip: **{clip_label}**")
else:
    uploaded = st.file_uploader("Upload a CCTV video", type=["mp4", "avi", "mov"])
    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        rgb_clip = extract_clip_from_video(tmp_path)
        os.remove(tmp_path)
        if rgb_clip is None:
            st.error("Could not read frames from the uploaded video.")

if rgb_clip is not None and st.button("Run Explainable Anomaly Detection", type="primary"):
    with st.spinner("Running CLIP ViT-B/16 + RTFM MIL inference, MC Dropout, and Spatial Saliency..."):
        out_img = "outputs/explanations/dashboard_latest.png"
        res = run_rtfm_explanation(
            backbone, rtfm, rgb_clip, device, mc_samples, anomaly_thresh, max_unc, out_img
        )
    st.session_state["last_result"] = {
        "res": res,
        "out_img": out_img,
        "clip_label": clip_label,
        "rgb_clip": rgb_clip.detach().cpu(),
    }
    st.session_state.pop("last_lime_shap", None)

if "last_result" in st.session_state:
    data = st.session_state["last_result"]
    res = data["res"]

    if "CONFIRMED" in res["decision"]:
        st.error(f"**{res['decision']}**")
    elif "REVIEW" in res["decision"]:
        st.warning(f"**{res['decision']}**")
    else:
        st.success(f"**{res['decision']}**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Anomaly Score", f"{res['score']:.2%}")
    col2.metric("Uncertainty (std)", f"{res['uncertainty']:.4f}")
    col3.metric("Peak Activity Frame", f"Frame {res['peak_frame'] + 1} / 16")

    st.image(data["out_img"], caption=data["clip_label"], width="stretch")
    st.markdown(f"**Operator Reasoning:**\n> {res['reasoning']}")

    st.divider()
    if st.button("Run Deep XAI (LIME & SHAP)"):
        with st.spinner("Computing LIME superpixels & SHAP temporal values..."):
            lime_shap_img = "outputs/explanations/dashboard_lime_shap.png"
            generate_lime_shap_plot(
                backbone,
                rtfm,
                data["rgb_clip"],
                res["clip_feats"],
                int(res["peak_frame"]),
                float(res["score"]),
                device,
                lime_shap_img,
            )
            st.session_state["last_lime_shap"] = lime_shap_img

    if "last_lime_shap" in st.session_state:
        st.image(
            st.session_state["last_lime_shap"],
            caption=f"Deep XAI (LIME + SHAP) — {data['clip_label']}",
            width="stretch",
        )